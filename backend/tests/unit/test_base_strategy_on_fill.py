"""
Tests for BaseStrategy.on_fill — position tracking and daily P&L reporting.

Covers:
  - RISK-03: update_daily_pnl is called when a position is closed via on_fill
  - update_daily_pnl is NOT called on entry fills
  - Partial close only reports P&L for the filled quantity
  - Short close reports correct (inverted) P&L
  - No error when risk_engine is None (default)
"""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from core.models.enums import OrderSide, OrderType
from core.models.events import FillEvent


TS = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)


def _fill(
    side: OrderSide,
    price: float,
    qty: float = 10.0,
    symbol: str = "AAPL",
    ts: datetime = TS,
    signal_context: dict | None = None,
) -> FillEvent:
    return FillEvent(
        timestamp=ts,
        symbol=symbol,
        side=side,
        quantity=Decimal(str(qty)),
        price=Decimal(str(price)),
        commission=Decimal("0"),
        signal_context=signal_context or {},
        fill=None,
    )


def _strategy(config: dict | None = None):
    """Minimal concrete BaseStrategy for testing."""
    from services.strategy.base import BaseStrategy

    class _Stub(BaseStrategy):
        def _setup_indicators(self, symbol):
            pass

        def on_bar(self, event):
            return []

    cfg = {"strategy_id": "test"}
    if config:
        cfg.update(config)
    s = _Stub(config=cfg)
    s.initialize(symbols=["AAPL", "BTC/USD"], initial_capital=Decimal("10000"), is_backtest=True)
    return s


class TestOnFillPositionTracking:
    def test_buy_opens_long(self):
        s = _strategy()
        s.on_fill(_fill(OrderSide.BUY, price=100.0))
        assert "AAPL" in s._open_positions
        assert s._open_positions["AAPL"]["side"] == OrderSide.BUY

    def test_sell_closes_long(self):
        s = _strategy()
        s.on_fill(_fill(OrderSide.BUY, price=100.0))
        s.on_fill(_fill(OrderSide.SELL, price=110.0))
        assert "AAPL" not in s._open_positions

    def test_sell_opens_short(self):
        s = _strategy()
        s.on_fill(_fill(OrderSide.SELL, price=100.0))
        assert "AAPL" in s._open_positions
        assert s._open_positions["AAPL"]["side"] == OrderSide.SELL

    def test_buy_closes_short(self):
        s = _strategy()
        s.on_fill(_fill(OrderSide.SELL, price=100.0))
        s.on_fill(_fill(OrderSide.BUY, price=90.0))
        assert "AAPL" not in s._open_positions

    def test_partial_sell_reduces_qty(self):
        s = _strategy()
        s.on_fill(_fill(OrderSide.BUY, price=100.0, qty=10.0))
        s.on_fill(_fill(OrderSide.SELL, price=110.0, qty=4.0))
        assert "AAPL" in s._open_positions
        assert abs(s._open_positions["AAPL"]["quantity"] - 6.0) < 1e-8


class TestOnFillDailyPnlReporting:
    """RISK-03: on_fill must call risk_engine.update_daily_pnl when closing positions."""

    def test_no_pnl_call_on_long_entry(self):
        s = _strategy()
        mock_re = MagicMock()
        s.risk_engine = mock_re
        s.on_fill(_fill(OrderSide.BUY, price=100.0))
        mock_re.update_daily_pnl.assert_not_called()

    def test_no_pnl_call_on_short_entry(self):
        s = _strategy()
        mock_re = MagicMock()
        s.risk_engine = mock_re
        s.on_fill(_fill(OrderSide.SELL, price=100.0))
        mock_re.update_daily_pnl.assert_not_called()

    def test_pnl_reported_on_long_close(self):
        """Long entry @100, exit @110 × 10 shares → +$100 P&L."""
        s = _strategy()
        mock_re = MagicMock()
        s.risk_engine = mock_re

        s.on_fill(_fill(OrderSide.BUY, price=100.0, qty=10.0))
        s.on_fill(_fill(OrderSide.SELL, price=110.0, qty=10.0))

        mock_re.update_daily_pnl.assert_called_once()
        pnl_arg, ts_arg = mock_re.update_daily_pnl.call_args[0]
        assert pnl_arg == pytest.approx(Decimal("100.0"), abs=Decimal("0.001"))
        assert ts_arg == TS.replace(tzinfo=None)

    def test_negative_pnl_reported_on_losing_long(self):
        """Long entry @100, exit @95 × 10 → -$50 P&L."""
        s = _strategy()
        mock_re = MagicMock()
        s.risk_engine = mock_re

        s.on_fill(_fill(OrderSide.BUY, price=100.0, qty=10.0))
        s.on_fill(_fill(OrderSide.SELL, price=95.0, qty=10.0))

        pnl_arg, _ = mock_re.update_daily_pnl.call_args[0]
        assert pnl_arg == pytest.approx(Decimal("-50.0"), abs=Decimal("0.001"))

    def test_pnl_reported_on_short_close(self):
        """Short entry @100, cover @90 × 5 → +$50 P&L."""
        s = _strategy()
        mock_re = MagicMock()
        s.risk_engine = mock_re

        s.on_fill(_fill(OrderSide.SELL, price=100.0, qty=5.0))
        s.on_fill(_fill(OrderSide.BUY, price=90.0, qty=5.0))

        mock_re.update_daily_pnl.assert_called_once()
        pnl_arg, _ = mock_re.update_daily_pnl.call_args[0]
        assert pnl_arg == pytest.approx(Decimal("50.0"), abs=Decimal("0.001"))

    def test_partial_close_pnl_uses_fill_qty(self):
        """Partial exit of 4 out of 10 shares: P&L for 4 shares only."""
        s = _strategy()
        mock_re = MagicMock()
        s.risk_engine = mock_re

        s.on_fill(_fill(OrderSide.BUY, price=100.0, qty=10.0))
        s.on_fill(_fill(OrderSide.SELL, price=110.0, qty=4.0))

        pnl_arg, _ = mock_re.update_daily_pnl.call_args[0]
        assert pnl_arg == pytest.approx(Decimal("40.0"), abs=Decimal("0.001"))

    def test_no_error_when_risk_engine_is_none(self):
        """Default: risk_engine=None, closing fills must not raise."""
        s = _strategy()
        assert s.risk_engine is None
        s.on_fill(_fill(OrderSide.BUY, price=100.0))
        s.on_fill(_fill(OrderSide.SELL, price=110.0))  # should not raise


class TestOnFillExecutionQualityMonitoring:
    def test_fill_without_slippage_metadata_is_ignored(self):
        s = _strategy(config={"execution_quality_window": 3})

        s.on_fill(_fill(OrderSide.BUY, price=100.0))

        assert s._execution_quality_state["sample_count"] == 0

    def test_records_execution_quality_sample(self):
        s = _strategy(config={"execution_quality_window": 3})

        s.on_fill(_fill(
            OrderSide.BUY,
            price=100.0,
            signal_context={
                "expected_model_slippage_bps": 10.0,
                "actual_fill_slippage_bps": 12.0,
                "expected_fill_price": 99.88,
            },
        ))

        assert s._execution_quality_state["sample_count"] == 1
        assert s._execution_quality_state["average_expected_slippage_bps"] == pytest.approx(10.0)
        assert s._execution_quality_state["average_actual_slippage_bps"] == pytest.approx(12.0)

    def test_alert_emitted_when_rolling_actual_exceeds_model(self):
        s = _strategy(config={"execution_quality_window": 3})

        with patch("services.strategy.base.dispatch_alert", new=AsyncMock(return_value={"status": "sent"})) as mock_alert:
            for price in (100.0, 100.1, 100.2):
                s.on_fill(_fill(
                    OrderSide.BUY,
                    price=price,
                    signal_context={
                        "expected_model_slippage_bps": 10.0,
                        "actual_fill_slippage_bps": 16.0,
                        "expected_fill_price": price / 1.0016,
                    },
                ))

        mock_alert.assert_awaited_once()
        assert s._execution_quality_state["alert_active"] is True
        assert mock_alert.await_args.kwargs["details"]["average_actual_slippage_bps"] == pytest.approx(16.0)

    def test_alert_not_repeated_while_degradation_persists(self):
        s = _strategy(config={"execution_quality_window": 3})

        with patch("services.strategy.base.dispatch_alert", new=AsyncMock(return_value={"status": "sent"})) as mock_alert:
            for price in (100.0, 100.1, 100.2, 100.3):
                s.on_fill(_fill(
                    OrderSide.BUY,
                    price=price,
                    signal_context={
                        "expected_model_slippage_bps": 10.0,
                        "actual_fill_slippage_bps": 16.0,
                        "expected_fill_price": price / 1.0016,
                    },
                ))

        mock_alert.assert_awaited_once()
