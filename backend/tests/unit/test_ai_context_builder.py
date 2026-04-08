"""Tests for ContextBuilder — parameter extraction, normalization, and context assembly."""
from __future__ import annotations

import pytest
from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

from services.ai.context_builder import ContextBuilder, AnalysisContext
from core.models.entities import BacktestResult, BacktestConfig, PerformanceMetrics


TS = datetime(2024, 3, 15, tzinfo=timezone.utc)


STRATEGY_CONFIG = {
    "strategy_id": "strat_1",
    "name": "RSI Mean Reversion",
    "type": "mean_reversion",
    "version": 3,
    "parameters": [
        {"name": "rsi_period", "type": "int", "value": 14, "min_value": 5, "max_value": 30, "ai_adjustable": True},
        {"name": "rsi_threshold", "type": "float", "value": 30.0, "min_value": 20.0, "max_value": 40.0, "ai_adjustable": True},
        {"name": "locked_param", "type": "int", "value": 5, "ai_adjustable": False},
    ],
}


def _make_backtest_result(version: int = 1) -> BacktestResult:
    return BacktestResult(
        job_id=uuid4(),
        strategy_id=uuid4(),
        strategy_version=version,
        config=BacktestConfig(
            strategy_version_id=uuid4(),
            start_date="2024-01-01",
            end_date="2024-03-01",
            symbols=["AAPL"],
        ),
        metrics=PerformanceMetrics(
            total_return_pct=12.5,
            sharpe_ratio=1.8,
            sortino_ratio=2.1,
            max_drawdown_pct=8.3,
            win_rate=0.55,
            total_trades=42,
            profit_factor=1.6,
            expectancy_per_trade=0.4,
            commission_drag_pct=0.5,
        ),
    )


@pytest.fixture
def builder():
    return ContextBuilder()


class TestBuildMethod:
    def test_returns_analysis_context(self, builder):
        ctx = builder.build(
            strategy_id="strat_1",
            strategy_config=STRATEGY_CONFIG,
            backtest_results=[],
            live_performance={},
        )
        assert isinstance(ctx, AnalysisContext)

    def test_strategy_fields_populated(self, builder):
        ctx = builder.build(
            strategy_id="strat_x",
            strategy_config=STRATEGY_CONFIG,
            backtest_results=[],
            live_performance={},
        )
        assert ctx.strategy_id == "strat_x"
        assert ctx.strategy_name == "RSI Mean Reversion"
        assert ctx.strategy_type == "mean_reversion"
        assert ctx.strategy_version == 3

    def test_account_equity_and_tier_passed_through(self, builder):
        ctx = builder.build(
            strategy_id="strat_1",
            strategy_config=STRATEGY_CONFIG,
            backtest_results=[],
            live_performance={},
            account_equity=25000.0,
            scaling_tier="medium",
        )
        assert ctx.account_equity == 25000.0
        assert ctx.scaling_tier == "medium"

    def test_defaults_for_optional_fields(self, builder):
        ctx = builder.build(
            strategy_id="strat_1",
            strategy_config=STRATEGY_CONFIG,
            backtest_results=[],
            live_performance={},
        )
        assert ctx.current_regime == "unknown"
        assert ctx.account_equity == 10000.0
        assert ctx.scaling_tier == "small"
        assert ctx.signal_explainability["available"] is False

    def test_regime_data_sets_current_regime(self, builder):
        ctx = builder.build(
            strategy_id="strat_1",
            strategy_config=STRATEGY_CONFIG,
            backtest_results=[],
            live_performance={},
            regime_data={"regime": "trending_up", "confidence": 0.8},
        )
        assert ctx.current_regime == "trending_up"

    def test_missing_name_defaults_to_unknown(self, builder):
        ctx = builder.build(
            strategy_id="s",
            strategy_config={},
            backtest_results=[],
            live_performance={},
        )
        assert ctx.strategy_name == "Unknown"
        assert ctx.strategy_type == "unknown"
        assert ctx.strategy_version == 1


class TestExtractParameters:
    def test_returns_flat_dict_of_values(self, builder):
        params = builder._extract_parameters(STRATEGY_CONFIG)
        assert params["rsi_period"] == 14
        assert params["rsi_threshold"] == 30.0
        assert params["locked_param"] == 5

    def test_empty_parameters_returns_empty_dict(self, builder):
        params = builder._extract_parameters({"parameters": []})
        assert params == {}

    def test_missing_parameters_key_returns_empty(self, builder):
        params = builder._extract_parameters({})
        assert params == {}


class TestExtractAdjustableParameters:
    def test_only_ai_adjustable_true_included(self, builder):
        result = builder._extract_adjustable_parameters(STRATEGY_CONFIG)
        names = [p["name"] for p in result]
        assert "rsi_period" in names
        assert "rsi_threshold" in names
        assert "locked_param" not in names  # ai_adjustable=False

    def test_adjustable_params_include_bounds(self, builder):
        result = builder._extract_adjustable_parameters(STRATEGY_CONFIG)
        rsi = next(p for p in result if p["name"] == "rsi_period")
        assert rsi["min"] == 5
        assert rsi["max"] == 30
        assert rsi["current_value"] == 14

    def test_params_default_ai_adjustable_true(self, builder):
        """Parameters without ai_adjustable key default to adjustable."""
        config = {
            "parameters": [
                {"name": "x", "type": "float", "value": 1.0},  # no ai_adjustable key
            ]
        }
        result = builder._extract_adjustable_parameters(config)
        assert len(result) == 1
        assert result[0]["name"] == "x"

    def test_empty_parameters_returns_empty_list(self, builder):
        result = builder._extract_adjustable_parameters({"parameters": []})
        assert result == []


class TestNormalizeBacktestMetrics:
    def test_empty_results_returns_empty_list(self, builder):
        result = builder._normalize_backtest_metrics([])
        assert result == []

    def test_single_result_normalized_correctly(self, builder):
        bt = _make_backtest_result(version=2)
        result = builder._normalize_backtest_metrics([bt])
        assert len(result) == 1
        entry = result[0]
        assert entry["version"] == 2
        assert entry["total_return_pct"] == 12.5
        assert entry["sharpe_ratio"] == 1.8
        assert entry["win_rate"] == 0.55
        assert entry["total_trades"] == 42

    def test_takes_only_last_three(self, builder):
        results = [_make_backtest_result(version=i) for i in range(1, 6)]  # 5 results
        normalized = builder._normalize_backtest_metrics(results)
        assert len(normalized) == 3
        versions = [r["version"] for r in normalized]
        assert versions == [3, 4, 5]

    def test_period_string_constructed(self, builder):
        bt = _make_backtest_result()
        result = builder._normalize_backtest_metrics([bt])
        assert "2024-01-01" in result[0]["period"]
        assert "2024-03-01" in result[0]["period"]

    def test_two_results_both_included(self, builder):
        results = [_make_backtest_result(v) for v in [1, 2]]
        normalized = builder._normalize_backtest_metrics(results)
        assert len(normalized) == 2


class TestNormalizeSignalExplainability:
    def test_no_trade_records_returns_unavailable(self, builder):
        summary = builder._normalize_signal_explainability([])
        assert summary["available"] is False
        assert summary["recent_trade_count"] == 0
        assert summary["top_drivers"] == []

    def test_aggregates_top_shap_drivers_from_trade_records(self, builder):
        results = [
            {
                "strategy_version": 2,
                "trade_records": [
                    {
                        "net_pnl": 120.0,
                        "entry_signals": {
                            "shap_top_features": [
                                {"feature": "macd_hist", "shap_value": 0.31},
                                {"feature": "rsi", "shap_value": 0.18},
                            ]
                        },
                    },
                    {
                        "net_pnl": -40.0,
                        "entry_signals": {
                            "shap_top_features": [
                                {"feature": "macd_hist", "shap_value": 0.22},
                                {"feature": "vol_ratio", "shap_value": 0.15},
                            ]
                        },
                    },
                ],
            }
        ]
        summary = builder._normalize_signal_explainability(results)
        assert summary["available"] is True
        assert summary["recent_trade_count"] == 2
        assert summary["top_drivers"][0]["feature"] == "macd_hist"
        assert summary["top_drivers"][0]["appearances"] == 2
        assert summary["top_drivers"][0]["wins"] == 1
        assert summary["top_drivers"][0]["losses"] == 1


class TestNormalizeLivePerformance:
    def test_empty_dict_returns_defaults(self, builder):
        result = builder._normalize_live_performance({})
        assert result["total_trades_30d"] == 0
        assert result["win_rate_30d"] == 0.0
        assert result["pnl_30d"] == 0.0

    def test_values_mapped_correctly(self, builder):
        perf = {
            "total_trades": 15,
            "win_rate": 0.6,
            "net_pnl": 450.0,
            "sharpe_ratio": 1.2,
            "avg_hold_minutes": 35.5,
            "max_drawdown_pct": 3.2,
            "signals_blocked": 5,
            "signals_blocked_news": 2,
        }
        result = builder._normalize_live_performance(perf)
        assert result["total_trades_30d"] == 15
        assert result["win_rate_30d"] == 0.6
        assert result["pnl_30d"] == 450.0
        assert result["sharpe_30d"] == 1.2
        assert result["avg_hold_minutes"] == 35.5
        assert result["strategy_drawdown_pct"] == 3.2
        assert result["signals_blocked_by_risk"] == 5
        assert result["signals_blocked_by_news"] == 2


class TestNormalizeRegime:
    def test_empty_dict_returns_unknowns(self, builder):
        result = builder._normalize_regime({})
        assert result["current_regime"] == "unknown"
        assert result["regime_confidence"] == 0.0
        assert result["vix_percentile"] is None

    def test_values_passed_through(self, builder):
        regime = {
            "regime": "ranging",
            "confidence": 0.72,
            "vix_percentile": 35.0,
            "adx": 22.5,
            "vol_ratio": 1.1,
            "days_in_regime": 8,
        }
        result = builder._normalize_regime(regime)
        assert result["current_regime"] == "ranging"
        assert result["regime_confidence"] == 0.72
        assert result["vix_percentile"] == 35.0
        assert result["adx_value"] == 22.5
        assert result["rolling_vol_ratio"] == 1.1
        assert result["days_in_regime"] == 8


class TestNormalizeOrderBook:
    def test_empty_dict_returns_nones(self, builder):
        result = builder._normalize_order_book({})
        assert result["avg_obi_24h"] is None
        assert result["obi_regime"] is None
        assert result["avg_spread_bps_24h"] is None
        assert result["signal_block_rate_obi"] is None

    def test_values_mapped_correctly(self, builder):
        ob = {
            "avg_imbalance_24h": 0.15,
            "imbalance_regime": "bid_heavy",
            "avg_spread_bps": 4.2,
            "obi_block_rate": 0.08,
        }
        result = builder._normalize_order_book(ob)
        assert result["avg_obi_24h"] == 0.15
        assert result["obi_regime"] == "bid_heavy"
        assert result["avg_spread_bps_24h"] == 4.2
        assert result["signal_block_rate_obi"] == 0.08
