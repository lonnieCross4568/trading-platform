from __future__ import annotations

import pytest
from fastapi import HTTPException

from services.gateway.routers.ai import _validate_optimization_backtest_config


class TestOptimizationBacktestValidation:
    def test_ml_signal_intraday_rejects_daily_granularity(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_optimization_backtest_config(
                "ml_signal_intraday",
                {"data_granularity": "1Day"},
            )

        assert exc_info.value.status_code == 400
        assert "requires intraday bars" in str(exc_info.value.detail)

    def test_ml_signal_intraday_accepts_intraday_granularity(self) -> None:
        _validate_optimization_backtest_config(
            "ml_signal_intraday",
            {"data_granularity": "30Min"},
        )

    def test_ml_signal_intraday_accepts_compact_intraday_granularity(self) -> None:
        _validate_optimization_backtest_config(
            "ml_signal_intraday",
            {"data_granularity": "30m"},
        )

    def test_non_intraday_strategy_accepts_daily_granularity(self) -> None:
        _validate_optimization_backtest_config(
            "momentum",
            {"data_granularity": "1Day"},
        )
