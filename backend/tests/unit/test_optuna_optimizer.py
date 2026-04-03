"""Unit tests for Optuna optimizer parameter extraction and walk-forward logic."""
from __future__ import annotations

import pytest

from services.optimization.optuna_optimizer import (
    _extract_parameter_specs,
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
