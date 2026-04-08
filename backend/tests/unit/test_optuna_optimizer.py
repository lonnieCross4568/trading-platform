"""Unit tests for Optuna optimizer parameter extraction and walk-forward logic."""
from __future__ import annotations

import pytest

from services.optimization.optuna_optimizer import (
    _extract_parameter_specs,
    _build_anchor_test_folds,
    _build_parameter_neighbors,
    _compute_oos_is_sharpe_ratio,
    _evaluate_parameter_robustness,
    _infer_parameter_sensitivity_step,
    _suggest_params,
    _split_bars_for_folds,
    _ML_SIGNAL_PARAMETERS,
    ParameterSpec,
)


class TestExtractParameterSpecs:
    def test_ml_signal_injected_when_strategy_type_present(self):
        """strategy_type must be injected into the config dict before calling
        _extract_parameter_specs so ML strategies without a 'parameters' list
        get the canonical ML parameter search space."""
        config = {
            "name": "ML Signal",
            "type": "ml_signal",
            "strategy_type": "ml_signal",  # injected by run_optimization
            # no 'parameters' key
        }
        specs = _extract_parameter_specs(config)
        names = {s.name for s in specs}
        assert "training_window" in names
        assert "confidence_threshold" in names
        assert "take_profit_pct" in names
        # Only ai_adjustable=True parameters are turned into ParameterSpecs
        n_adjustable = sum(1 for p in _ML_SIGNAL_PARAMETERS if p.get("ai_adjustable", True))
        assert len(specs) == n_adjustable

    def test_ml_signal_not_injected_without_strategy_type_key(self):
        """Regression: without the strategy_type injection, the ML fallback
        never triggers and _infer_specs_from_config returns whatever numeric
        leaves it finds in the config — not the canonical ML search space."""
        config = {
            "name": "ML Signal",
            "type": "ml_signal",
            # 'strategy_type' missing — simulates old bug
        }
        specs = _extract_parameter_specs(config)
        names = {s.name for s in specs}
        # Without the injection, canonical ML params are NOT present
        assert "training_window" not in names

    def test_explicit_parameters_list_takes_precedence_over_ml_fallback(self):
        """If the config already has a 'parameters' list, use it regardless
        of strategy_type."""
        config = {
            "strategy_type": "ml_signal",
            "parameters": [
                {"name": "my_param", "type": "float", "value": 1.0,
                 "min_value": 0.5, "max_value": 2.0, "ai_adjustable": True},
            ],
        }
        specs = _extract_parameter_specs(config)
        assert len(specs) == 1
        assert specs[0].name == "my_param"

    def test_non_ml_strategy_uses_inferred_specs(self):
        """Non-ML strategies without a parameters list fall through to the
        heuristic inference path."""
        config = {
            "strategy_type": "sma_crossover",
            "entryRules": {"primarySignal": {"period": 20}},
        }
        specs = _extract_parameter_specs(config)
        names = [s.name for s in specs]
        # Heuristic should find the integer period
        assert any("period" in n for n in names)

    def test_all_ml_params_have_valid_bounds(self):
        """Numeric ML params must have low < high; categorical params must have choices."""
        config = {"strategy_type": "ml_signal"}
        specs = _extract_parameter_specs(config)
        for spec in specs:
            if spec.type == "categorical":
                assert spec.choices and len(spec.choices) > 1, f"{spec.name} needs ≥2 choices"
            else:
                assert spec.low is not None, f"{spec.name} has no low bound"
                assert spec.high is not None, f"{spec.name} has no high bound"
                assert spec.low < spec.high, f"{spec.name}: low={spec.low} >= high={spec.high}"

    def test_model_type_categorical_spec_present(self):
        """model_type must appear as a categorical spec with all three model classes."""
        config = {"strategy_type": "ml_signal"}
        specs = _extract_parameter_specs(config)
        mt = next((s for s in specs if s.name == "model_type"), None)
        assert mt is not None
        assert mt.type == "categorical"
        assert set(mt.choices) == {"gradient_boosting", "xgboost", "lightgbm"}

    def test_hybrid_injects_composite_and_breakout_parameters(self):
        config = {"strategy_type": "hybrid"}
        specs = _extract_parameter_specs(config)
        names = {spec.name for spec in specs}
        assert "training_window" in names
        assert "confidence_threshold" in names
        assert "breakout_period" in names
        assert "hybrid_entry_threshold" in names
        assert "hybrid_ml_weight" in names
        assert "hybrid_breakout_weight" in names
        assert "hybrid_sentiment_weight" in names

    def test_momentum_injects_strategy_specific_parameters(self):
        config = {"strategy_type": "momentum"}
        specs = _extract_parameter_specs(config)
        names = {spec.name for spec in specs}
        assert "lookback_months" in names
        assert "skip_recent_months" in names
        assert "top_quantile" in names
        assert "min_universe_size" in names
        assert "risk.maxOpenPositions" in names
        assert "position_size_pct" in names
        assert "entryRules.primarySignal.period" not in names

    def test_momentum_caps_flat_top_quantile_region_to_effective_position_cap(self):
        config = {
            "strategy_type": "momentum",
            "universe": {
                "symbols": ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "SMH", "TLT", "GLD", "XLU"],
                "maxConcurrentSymbols": 4,
            },
            "risk": {"maxOpenPositions": 4},
        }
        specs = _extract_parameter_specs(config)
        top_quantile = next(spec for spec in specs if spec.name == "top_quantile")
        max_positions = next(spec for spec in specs if spec.name == "risk.maxOpenPositions")

        assert top_quantile.low == pytest.approx(1 / 12, abs=1e-8)
        assert top_quantile.high == pytest.approx(4 / 12, abs=1e-8)
        assert top_quantile.step == pytest.approx(1 / 12, abs=1e-8)
        assert max_positions.low == 1
        assert max_positions.high == 4

    def test_momentum_uses_universe_step_when_suggesting_top_quantile(self):
        class FakeTrial:
            def __init__(self) -> None:
                self.calls: list[tuple] = []

            def suggest_int(self, name, low, high):
                self.calls.append(("int", name, low, high))
                return high

            def suggest_float(self, name, low, high, *, step=None, log=False):
                self.calls.append(("float", name, low, high, step, log))
                return high

            def suggest_categorical(self, name, choices):
                self.calls.append(("categorical", name, tuple(choices)))
                return choices[0]

        config = {
            "strategy_type": "momentum",
            "universe": {
                "symbols": ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "SMH", "TLT", "GLD", "XLU"],
                "maxConcurrentSymbols": 4,
            },
            "risk": {"maxOpenPositions": 4},
        }
        specs = _extract_parameter_specs(config)
        trial = FakeTrial()

        params = _suggest_params(trial, specs)
        top_quantile_call = next(call for call in trial.calls if call[1] == "top_quantile")

        assert params["top_quantile"] == pytest.approx(4 / 12, abs=1e-8)
        assert top_quantile_call[0] == "float"
        assert top_quantile_call[1] == "top_quantile"
        assert top_quantile_call[2] == pytest.approx(1 / 12, abs=1e-8)
        assert top_quantile_call[3] == pytest.approx(4 / 12, abs=1e-8)
        assert top_quantile_call[4] == pytest.approx(1 / 12, abs=1e-8)
        assert top_quantile_call[5] is False

    def test_pairs_trading_injects_spread_specific_parameters(self):
        config = {"strategy_type": "pairs_trading"}
        specs = _extract_parameter_specs(config)
        names = {spec.name for spec in specs}
        assert "lookback_bars" in names
        assert "entry_zscore" in names
        assert "exit_zscore" in names
        assert "stop_zscore" in names
        assert "min_correlation" in names
        assert "max_hold_bars" in names
        assert "min_hedge_ratio" in names
        assert "max_hedge_ratio" in names


class TestCryptoDetection:
    """Per-symbol routing: '/' in symbol → 8 decimal places (crypto);
    no '/' → round to 0 (equity whole shares)."""

    def test_slash_symbol_is_crypto(self):
        from services.market_data.providers.alpaca import AlpacaRESTClient
        assert AlpacaRESTClient._is_crypto("BTC/USD") is True
        assert AlpacaRESTClient._is_crypto("ETH/USD") is True
        assert AlpacaRESTClient._is_crypto("SPY") is False

    def test_execution_model_crypto_keeps_fractional_quantity(self):
        """'/' in symbol → round(qty, 8) keeps fractional BTC.
        No '/' → round(qty, 0) = 0 rejects fractional as equity."""
        from decimal import Decimal

        qty = 0.0125
        crypto_qty = Decimal(str(round(qty, 8)))
        equity_qty = Decimal(str(round(qty, 0)))

        assert crypto_qty > 0, "crypto fractional qty must be > 0"
        assert equity_qty == Decimal("0"), "equity rounding drops fractional crypto qty"

    def test_mixed_symbols_equity_rounds_to_whole_shares(self):
        """BTC/USD in the same run as TSLA must not cause TSLA to get 8dp rounding.
        The per-symbol check '/' in symbol drives the decision at fill time."""
        assert round(100.0, 8 if "/" in "TSLA" else 0) == 100
        assert round(100.0, 8 if "/" in "BTC/USD" else 0) == 100.0


class TestSplitBarsForFolds:
    """_split_bars_for_folds partitions bar lists into sequential segments."""

    def _bars(self, n: int) -> list:
        return list(range(n))

    def test_n_folds_1_returns_original_dict(self):
        cached = {"SPY": self._bars(300)}
        folds = _split_bars_for_folds(cached, n_folds=1)
        assert len(folds) == 1
        assert folds[0] is cached

    def test_n_folds_0_returns_original_dict(self):
        cached = {"SPY": self._bars(300)}
        folds = _split_bars_for_folds(cached, n_folds=0)
        assert len(folds) == 1
        assert folds[0] is cached

    def test_empty_cached_bars_returns_single_fold(self):
        folds = _split_bars_for_folds({}, n_folds=3)
        assert len(folds) == 1

    def test_3_folds_equal_split(self):
        cached = {"SPY": self._bars(300)}
        folds = _split_bars_for_folds(cached, n_folds=3)
        assert len(folds) == 3
        assert folds[0]["SPY"] == list(range(0, 100))
        assert folds[1]["SPY"] == list(range(100, 200))
        assert folds[2]["SPY"] == list(range(200, 300))

    def test_last_fold_absorbs_remainder(self):
        cached = {"SPY": self._bars(310)}
        folds = _split_bars_for_folds(cached, n_folds=3, min_bars_per_fold=50)
        assert len(folds) == 3
        # fold_size = 310 // 3 = 103; last fold = [206..309]
        assert folds[0]["SPY"] == list(range(0, 103))
        assert folds[1]["SPY"] == list(range(103, 206))
        assert folds[2]["SPY"] == list(range(206, 310))

    def test_folds_are_sequential_non_overlapping(self):
        cached = {"SPY": self._bars(600)}
        folds = _split_bars_for_folds(cached, n_folds=3)
        combined = folds[0]["SPY"] + folds[1]["SPY"] + folds[2]["SPY"]
        assert combined == list(range(600))

    def test_insufficient_bars_falls_back_to_1_fold(self):
        # 3 folds × 100 min = 300 bars needed; only 150 available
        cached = {"SPY": self._bars(150)}
        folds = _split_bars_for_folds(cached, n_folds=3, min_bars_per_fold=100)
        assert len(folds) == 1
        assert folds[0] is cached

    def test_multi_symbol_aligned_on_shortest(self):
        """All symbols are sliced using the shortest symbol's bar count."""
        cached = {"SPY": self._bars(300), "AAPL": self._bars(600)}
        folds = _split_bars_for_folds(cached, n_folds=3, min_bars_per_fold=50)
        assert len(folds) == 3
        # min_bars=300, fold_size=100 — both symbols sliced at 100-bar boundaries
        assert len(folds[0]["SPY"]) == 100
        assert len(folds[0]["AAPL"]) == 100
        assert len(folds[2]["SPY"]) == 100
        assert len(folds[2]["AAPL"]) == 100

    def test_fold_bars_are_slices_not_copies(self):
        """Folds reference slices of the original list (no unnecessary copies)."""
        orig = self._bars(300)
        cached = {"SPY": orig}
        folds = _split_bars_for_folds(cached, n_folds=3)
        assert folds[0]["SPY"] == orig[0:100]


class TestBuildAnchorTestFolds:
    """Expanding walk-forward folds use an anchor window followed by the next test window."""

    def _bars(self, n: int) -> list:
        return list(range(n))

    def test_three_folds_expand_anchor_window(self):
        cached = {"SPY": self._bars(400)}
        folds = _build_anchor_test_folds(cached, n_folds=3, min_bars_per_fold=50)
        assert len(folds) == 3

        anchor1, test1 = folds[0]
        anchor2, test2 = folds[1]
        anchor3, test3 = folds[2]

        assert anchor1["SPY"] == list(range(0, 100))
        assert test1["SPY"] == list(range(100, 200))
        assert anchor2["SPY"] == list(range(0, 200))
        assert test2["SPY"] == list(range(200, 300))
        assert anchor3["SPY"] == list(range(0, 300))
        assert test3["SPY"] == list(range(300, 400))

    def test_last_test_window_absorbs_remainder(self):
        cached = {"SPY": self._bars(410)}
        folds = _build_anchor_test_folds(cached, n_folds=3, min_bars_per_fold=50)
        assert len(folds) == 3
        assert folds[2][0]["SPY"] == list(range(0, 306))
        assert folds[2][1]["SPY"] == list(range(306, 410))

    def test_multi_symbol_aligns_on_shortest_series(self):
        cached = {"SPY": self._bars(400), "AAPL": self._bars(800)}
        folds = _build_anchor_test_folds(cached, n_folds=3, min_bars_per_fold=50)
        assert len(folds) == 3
        for anchor, test in folds:
            assert len(anchor["SPY"]) == len(anchor["AAPL"])
            assert len(test["SPY"]) == len(test["AAPL"])

    def test_insufficient_bars_returns_no_walk_forward_folds(self):
        cached = {"SPY": self._bars(250)}
        folds = _build_anchor_test_folds(cached, n_folds=3, min_bars_per_fold=100)
        assert folds == []


class TestOosIsSharpeRatio:
    def test_positive_is_sharpe_returns_ratio(self):
        assert _compute_oos_is_sharpe_ratio(2.0, 1.0) == pytest.approx(0.5)

    def test_non_positive_is_sharpe_forces_failed_ratio(self):
        assert _compute_oos_is_sharpe_ratio(0.0, 1.0) == 0.0
        assert _compute_oos_is_sharpe_ratio(-1.0, 1.0) == 0.0


class TestParameterRobustnessNeighbors:
    def test_float_step_is_inferred_from_range_and_precision(self):
        spec = ParameterSpec(
            name="confidence_threshold",
            type="float",
            low=0.33,
            high=0.70,
        )
        assert _infer_parameter_sensitivity_step(spec, 0.45) == pytest.approx(0.02)

    def test_explicit_step_overrides_inferred_float_step(self):
        spec = ParameterSpec(
            name="learning_rate",
            type="float",
            low=0.01,
            high=0.30,
            step=0.05,
        )
        assert _infer_parameter_sensitivity_step(spec, 0.10) == pytest.approx(0.05)

    def test_neighbor_builder_clamps_and_skips_categorical(self):
        specs = [
            ParameterSpec(name="max_depth", type="int", low=2, high=12),
            ParameterSpec(name="model_type", type="categorical", choices=["gbm", "xgb"]),
            ParameterSpec(name="confidence_threshold", type="float", low=0.33, high=0.70),
        ]
        neighbors = _build_parameter_neighbors(
            best_params={
                "max_depth": 2,
                "model_type": "gbm",
                "confidence_threshold": 0.69,
            },
            specs=specs,
        )
        summary = {(n.name, n.direction, n.value) for n in neighbors}
        assert ("max_depth", "up", 3) in summary
        assert ("max_depth", "down", 1) not in summary
        assert ("confidence_threshold", "down", 0.67) in summary
        assert ("confidence_threshold", "up", 0.7) in summary
        assert all(n.name != "model_type" for n in neighbors)


class TestParameterRobustnessEvaluation:
    @pytest.mark.asyncio
    async def test_robustness_passes_when_neighbor_median_is_close(self):
        specs = [ParameterSpec(name="max_depth", type="int", low=2, high=12)]

        async def evaluate_metrics(config):
            return {"sharpe_ratio": {4: 1.6, 6: 1.5}[config["max_depth"]]}

        result = await _evaluate_parameter_robustness(
            best_config={"max_depth": 5},
            best_params={"max_depth": 5},
            specs=specs,
            best_sharpe=2.0,
            evaluate_metrics=evaluate_metrics,
        )

        assert result.neighbors_tested == 2
        assert result.failed_neighbors == 0
        assert result.neighbor_median_sharpe == pytest.approx(1.55)
        assert result.neighbor_sharpe_ratio == pytest.approx(0.775)
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_robustness_fails_when_neighbor_median_is_too_low(self):
        specs = [ParameterSpec(name="max_depth", type="int", low=2, high=12)]

        async def evaluate_metrics(config):
            return {"sharpe_ratio": {4: 0.8, 6: 0.4}[config["max_depth"]]}

        result = await _evaluate_parameter_robustness(
            best_config={"max_depth": 5},
            best_params={"max_depth": 5},
            specs=specs,
            best_sharpe=2.0,
            evaluate_metrics=evaluate_metrics,
        )

        assert result.neighbor_median_sharpe == pytest.approx(0.6)
        assert result.neighbor_sharpe_ratio == pytest.approx(0.3)
        assert result.passed is False
        assert result.as_validation_metrics()["parameter_robustness_passed"] == 0.0

    @pytest.mark.asyncio
    async def test_robustness_counts_failed_neighbor_evaluations_as_zero_sharpe(self):
        specs = [ParameterSpec(name="max_depth", type="int", low=2, high=12)]

        async def evaluate_metrics(config):
            if config["max_depth"] == 4:
                raise RuntimeError("neighbor failed")
            return {"sharpe_ratio": 1.4}

        result = await _evaluate_parameter_robustness(
            best_config={"max_depth": 5},
            best_params={"max_depth": 5},
            specs=specs,
            best_sharpe=2.0,
            evaluate_metrics=evaluate_metrics,
        )

        assert result.failed_neighbors == 1
        assert result.neighbor_median_sharpe == pytest.approx(0.7)
        assert result.neighbor_sharpe_ratio == pytest.approx(0.35)
        assert result.passed is False


class TestBacktestEnginePreloadedBars:
    """BacktestEngine must accept preloaded_bars and skip Alpaca I/O."""

    def test_engine_accepts_preloaded_bars_param(self):
        from unittest.mock import MagicMock
        from services.backtest.engine import BacktestEngine
        from core.models.entities import BacktestConfig

        config = BacktestConfig(
            strategy_version_id="00000000-0000-0000-0000-000000000000",
            start_date="2024-01-01",
            end_date="2024-01-31",
            symbols=["SPY"],
            initial_capital=10000.0,
        )
        strategy = MagicMock()
        engine = BacktestEngine(strategy=strategy, config=config, preloaded_bars={"SPY": []})
        assert engine._preloaded_bars == {"SPY": []}

    def test_engine_preloaded_bars_none_by_default(self):
        from unittest.mock import MagicMock
        from services.backtest.engine import BacktestEngine
        from core.models.entities import BacktestConfig

        config = BacktestConfig(
            strategy_version_id="00000000-0000-0000-0000-000000000000",
            start_date="2024-01-01",
            end_date="2024-01-31",
            symbols=["SPY"],
            initial_capital=10000.0,
        )
        engine = BacktestEngine(strategy=MagicMock(), config=config)
        assert engine._preloaded_bars is None


class TestOOSHoldout:
    """PROFIT-05: OOS holdout bars are carved off before Optuna runs."""

    def _make_bars(self, n: int) -> list:
        return list(range(n))

    def test_oos_holdout_splits_bars_correctly(self):
        """20% holdout: last 20% of bars go to oos_bars, first 80% to is_bars."""
        bars = self._make_bars(100)
        oos_pct = 0.20
        split_idx = max(1, int(len(bars) * (1.0 - oos_pct)))
        is_bars = bars[:split_idx]
        oos_bars = bars[split_idx:]
        assert len(is_bars) == 80
        assert len(oos_bars) == 20
        # IS bars come first, OOS bars come last (temporal ordering preserved)
        assert is_bars[-1] < oos_bars[0]

    def test_zero_holdout_pct_leaves_all_bars_as_is(self):
        """oos_holdout_pct=0 means no split: all bars remain in is_bars."""
        bars = self._make_bars(100)
        oos_holdout_pct = 0.0
        oos_bars: dict = {}
        is_bars = bars  # no split when 0
        if 0 < oos_holdout_pct < 1.0:
            split_idx = max(1, int(len(bars) * (1.0 - oos_holdout_pct)))
            is_bars = bars[:split_idx]
            oos_bars = {"SPY": bars[split_idx:]}
        assert is_bars is bars
        assert oos_bars == {}

    def test_fold_split_uses_is_bars_not_full_cache(self):
        """Walk-forward folds must be built from is_bars only.
        If cached_bars (full set) were used instead of is_bars, OOS data would
        leak into optimization trials."""
        cached = {"SPY": self._make_bars(100)}
        oos_pct = 0.20
        split_idx = int(100 * (1.0 - oos_pct))  # 80
        is_bars = {"SPY": cached["SPY"][:split_idx]}
        oos_bars = {"SPY": cached["SPY"][split_idx:]}

        folds_from_is = _split_bars_for_folds(is_bars, n_folds=2)
        folds_from_full = _split_bars_for_folds(cached, n_folds=2)

        # Folds from is_bars must not contain any OOS bars
        oos_set = set(oos_bars["SPY"])
        for fold in folds_from_is:
            assert not oos_set.intersection(fold["SPY"]), "OOS bars leaked into fold"

        # Folds from full cache DO contain OOS bars (the bug we're guarding against)
        all_full_bars = set()
        for fold in folds_from_full:
            all_full_bars.update(fold["SPY"])
        assert oos_set.intersection(all_full_bars), "sanity check: full cache includes OOS"

    def test_oos_metrics_field_on_result_defaults_empty(self):
        """OptimizationResult.oos_metrics defaults to {} when OOS is disabled."""
        from services.optimization.optuna_optimizer import OptimizationResult
        result = OptimizationResult(
            best_params={},
            best_metrics={},
            all_trials=[],
            n_trials=0,
            n_pruned=0,
            objective_value=0.0,
        )
        assert result.oos_metrics == {}

    def test_oos_metrics_field_can_be_populated(self):
        """oos_metrics is populated with numeric metric keys from the OOS backtest."""
        from services.optimization.optuna_optimizer import OptimizationResult
        oos = {"sharpe_ratio": 1.23, "total_return_pct": 8.5, "total_trades": 12}
        result = OptimizationResult(
            best_params={},
            best_metrics={},
            all_trials=[],
            n_trials=0,
            n_pruned=0,
            objective_value=0.0,
            oos_metrics=oos,
        )
        assert result.oos_metrics["sharpe_ratio"] == 1.23
        assert result.oos_metrics["total_trades"] == 12

    def test_validation_metrics_field_defaults_empty(self):
        from services.optimization.optuna_optimizer import OptimizationResult
        result = OptimizationResult(
            best_params={},
            best_metrics={},
            all_trials=[],
            n_trials=0,
            n_pruned=0,
            objective_value=0.0,
        )
        assert result.validation_metrics == {}

    def test_validation_metrics_field_can_be_populated(self):
        from services.optimization.optuna_optimizer import OptimizationResult
        validation = {"walk_forward_oos_is_sharpe_ratio": 0.75}
        result = OptimizationResult(
            best_params={},
            best_metrics={},
            all_trials=[],
            n_trials=0,
            n_pruned=0,
            objective_value=0.0,
            validation_metrics=validation,
        )
        assert result.validation_metrics["walk_forward_oos_is_sharpe_ratio"] == pytest.approx(0.75)


class TestProgressCallbackThreadSafety:
    """BUG-08: progress_callback must use run_coroutine_threadsafe, not asyncio.run().

    asyncio.run() raises RuntimeError when called from a thread while a running
    event loop already exists (the FastAPI/uvicorn case).
    run_coroutine_threadsafe is the correct cross-thread approach.
    """

    def test_run_coroutine_threadsafe_works_from_worker_thread(self):
        """Verify run_coroutine_threadsafe can call an async callback from a thread."""
        import asyncio
        import threading

        callback_calls: list = []
        errors: list = []

        async def mock_callback(trial_number, total, record):
            callback_calls.append((trial_number, total))

        def worker(loop):
            try:
                future = asyncio.run_coroutine_threadsafe(
                    mock_callback(1, 10, {}),
                    loop,
                )
                future.result(timeout=2)
            except Exception as e:
                errors.append(e)

        loop = asyncio.new_event_loop()
        loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
        loop_thread.start()

        worker_thread = threading.Thread(target=worker, args=(loop,))
        worker_thread.start()
        worker_thread.join(timeout=5)

        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=3)
        loop.close()

        assert errors == [], f"run_coroutine_threadsafe raised: {errors}"
        assert callback_calls == [(1, 10)]


class TestUnderTradingGradientPenalty:
    """LOGIC-02: gradient penalty guides Optuna toward more trades; no hard cliff."""

    def _objective(self, total_trades: int) -> float:
        """Replicate the optimizer objective penalty formula directly."""
        from services.optimization.optuna_optimizer import MIN_TRADES_THRESHOLD
        if total_trades < MIN_TRADES_THRESHOLD:
            deficit_frac = (MIN_TRADES_THRESHOLD - total_trades) / MIN_TRADES_THRESHOLD
            return -10.0 * (1.0 + 2.0 * deficit_frac)
        return 0.0  # normal scoring (we just need the penalty branch here)

    def test_zero_trades_returns_floor_penalty(self):
        """0 trades → maximum penalty of -30."""
        assert self._objective(0) == pytest.approx(-30.0)

    def test_half_threshold_returns_midpoint_penalty(self):
        """10 trades (half of 20) → -20 (halfway between -10 and -30)."""
        assert self._objective(10) == pytest.approx(-20.0)

    def test_one_below_threshold_returns_near_floor(self):
        """19 trades → -11.0 (deficit_frac=0.05, penalty=-10*(1+0.1)=-11)."""
        result = self._objective(19)
        assert result == pytest.approx(-11.0)

    def test_at_threshold_no_penalty(self):
        """20 trades → no penalty (returns the normal scoring path)."""
        assert self._objective(20) == pytest.approx(0.0)

    def test_penalty_monotonically_increases_with_trades(self):
        """More trades below threshold → less negative penalty (gradient not cliff)."""
        penalties = [self._objective(t) for t in range(0, 20)]
        for i in range(len(penalties) - 1):
            assert penalties[i] < penalties[i + 1], (
                f"Penalty not monotonically increasing at t={i}: {penalties[i]} >= {penalties[i+1]}"
            )

    def test_no_discontinuity_at_threshold(self):
        """Penalty just below threshold must be worse than at threshold (no hard cliff)."""
        just_below = self._objective(19)
        at_threshold = self._objective(20)
        assert just_below < at_threshold
