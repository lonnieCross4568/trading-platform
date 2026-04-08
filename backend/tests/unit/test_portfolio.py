"""Unit tests for BacktestPortfolio — long and short position handling."""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import pytest

from services.backtest.portfolio import BacktestPortfolio
from core.models.entities import Fill
from core.models.enums import LiquidityType, OrderSide
from core.models.events import FillEvent
from uuid import uuid4


# ── Helpers ───────────────────────────────────────────────────────────────────

# Naive timestamps — BaseEvent.__post_init__ strips tzinfo so all internal
# timestamps are naive UTC. Tests must match to avoid aware/naive subtraction.
TS = datetime(2024, 1, 2)
TS2 = datetime(2024, 1, 3)


def _fill(symbol="SPY", side=OrderSide.BUY, qty="10", price="100.00",
          commission="0", ts=None) -> FillEvent:
    ts = ts or TS
    f = Fill(
        id=uuid4(),
        order_id=uuid4(),
        quantity=Decimal(qty),
        price=Decimal(price),
        commission=Decimal(commission),
        fill_time=ts,
        liquidity_type=LiquidityType.TAKER,
    )
    return FillEvent(
        timestamp=ts,
        fill=f,
        order_id="test",
        symbol=symbol,
        side=side,
        quantity=Decimal(qty),
        price=Decimal(price),
        commission=Decimal(commission),
    )


# ── Long position tests ───────────────────────────────────────────────────────

class TestLongPositions:
    def test_buy_creates_position(self):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.BUY, qty="10", price="100"))
        assert "SPY" in p.open_positions
        assert p.open_positions["SPY"].quantity == Decimal("10")
        assert not p.open_positions["SPY"].is_short

    def test_buy_reduces_cash(self):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.BUY, qty="10", price="100"))
        assert p.cash == Decimal("9000")

    def test_sell_closes_long_and_records_trade(self):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.BUY, qty="10", price="100"))
        p.apply_fill(_fill(side=OrderSide.SELL, qty="10", price="110", ts=TS2))
        assert "SPY" not in p.open_positions
        assert len(p.closed_trades) == 1
        assert p.closed_trades[0].net_pnl == Decimal("100")  # (110-100)*10

    def test_long_pnl_equity(self):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.BUY, qty="10", price="100"))
        p.update_price("SPY", Decimal("110"), TS2)
        assert p.equity == Decimal("10100")  # 9000 cash + 110*10 positions


# ── Short position tests ──────────────────────────────────────────────────────

class TestShortPositions:
    def test_sell_with_no_existing_position_opens_short(self):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.SELL, qty="10", price="100"))
        assert "SPY" in p.open_positions
        assert p.open_positions["SPY"].is_short
        assert p.open_positions["SPY"].quantity == Decimal("10")

    def test_short_entry_adds_proceeds_to_cash(self):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.SELL, qty="10", price="100"))
        # Cash increases by proceeds of short sale
        assert p.cash == Decimal("11000")

    def test_short_positions_value_reflects_liability(self):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.SELL, qty="10", price="100"))
        p.update_price("SPY", Decimal("100"), TS)
        # positions_value = -qty * current_price = -1000
        assert p.positions_value == Decimal("-1000")

    def test_short_equity_unchanged_at_entry_price(self):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.SELL, qty="10", price="100"))
        p.update_price("SPY", Decimal("100"), TS)
        # equity = 11000 cash - 1000 liability = 10000 (no P&L yet)
        assert p.equity == Decimal("10000")

    def test_short_profit_when_price_falls(self):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.SELL, qty="10", price="100"))
        p.update_price("SPY", Decimal("90"), TS2)
        # equity = 11000 - 90*10 = 11000 - 900 = 10100 (+$100 profit)
        assert p.equity == Decimal("10100")

    def test_short_loss_when_price_rises(self):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.SELL, qty="10", price="100"))
        p.update_price("SPY", Decimal("110"), TS2)
        # equity = 11000 - 110*10 = 11000 - 1100 = 9900 (-$100 loss)
        assert p.equity == Decimal("9900")

    def test_buy_covers_short_and_records_trade(self):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.SELL, qty="10", price="100"))
        p.apply_fill(_fill(side=OrderSide.BUY, qty="10", price="90", ts=TS2))
        assert "SPY" not in p.open_positions
        assert len(p.closed_trades) == 1
        trade = p.closed_trades[0]
        assert trade.net_pnl == Decimal("100")   # (100-90)*10
        assert trade.side == OrderSide.SELL
        assert trade.exit_side == OrderSide.BUY

    def test_short_cover_pnl_loss(self):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.SELL, qty="10", price="100"))
        p.apply_fill(_fill(side=OrderSide.BUY, qty="10", price="110", ts=TS2))
        trade = p.closed_trades[0]
        assert trade.net_pnl == Decimal("-100")  # (100-110)*10 = -100

    def test_close_position_short(self):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.SELL, qty="10", price="100"))
        p.close_position("SPY", Decimal("90"), TS2, reason="backtest_end")
        assert "SPY" not in p.open_positions
        assert len(p.closed_trades) == 1
        assert p.closed_trades[0].net_pnl == Decimal("100")

    def test_close_position_short_updates_cash(self):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.SELL, qty="10", price="100"))
        # cash = 11000 before close
        p.close_position("SPY", Decimal("90"), TS2)
        # cash -= 10 * 90 = 900 → 11000 - 900 = 10100
        assert p.cash == Decimal("10100")


# ── Mixed position tests ──────────────────────────────────────────────────────

class TestMixedPositions:
    def test_buy_does_not_open_long_when_short_exists(self):
        """BUY against an existing short covers it rather than opening a second position."""
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.SELL, qty="10", price="100"))
        p.apply_fill(_fill(side=OrderSide.BUY, qty="10", price="95", ts=TS2))
        assert "SPY" not in p.open_positions  # covered, not a new long
        assert len(p.closed_trades) == 1

    def test_equity_with_long_and_short_different_symbols(self):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(symbol="AAPL", side=OrderSide.BUY, qty="10", price="100"))
        p.apply_fill(_fill(symbol="SPY", side=OrderSide.SELL, qty="5", price="200"))
        p.update_price("AAPL", Decimal("110"), TS2)
        p.update_price("SPY", Decimal("190"), TS2)
        # cash: 10000 - 1000 (AAPL buy) + 1000 (SPY short proceeds) = 10000
        # positions_value: AAPL long = 110*10 = 1100; SPY short = -(190*5) = -950
        # equity = 10000 + 1100 - 950 = 10150
        assert p.equity == Decimal("10150")


# ── check_stop_triggers tests ─────────────────────────────────────────────────

class TestStopTriggers:
    """check_stop_triggers: correct exit side and intraday high/low logic."""

    def _portfolio_with_long(self, entry="100", qty="10", sl=None, tp=None):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.BUY, qty=qty, price=entry))
        pos = p.open_positions["SPY"]
        pos.stop_loss_price = Decimal(sl) if sl else None
        pos.take_profit_price = Decimal(tp) if tp else None
        return p

    def _portfolio_with_short(self, entry="100", qty="10", sl=None, tp=None):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.SELL, qty=qty, price=entry))
        pos = p.open_positions["SPY"]
        pos.stop_loss_price = Decimal(sl) if sl else None
        pos.take_profit_price = Decimal(tp) if tp else None
        return p

    # Long position — SL fires on low
    def test_long_sl_fires_on_low(self):
        p = self._portfolio_with_long(sl="95")
        sigs = p.check_stop_triggers("SPY", high=Decimal("100"), low=Decimal("94"), close=Decimal("96"), timestamp=TS)
        assert len(sigs) == 1
        assert sigs[0].side == OrderSide.SELL
        assert sigs[0].signal_context["exit_reason"] == "stop_loss"

    def test_long_sl_no_fire_when_low_above(self):
        p = self._portfolio_with_long(sl="95")
        sigs = p.check_stop_triggers("SPY", high=Decimal("100"), low=Decimal("96"), close=Decimal("98"), timestamp=TS)
        assert sigs == []

    # Long position — TP fires on high
    def test_long_tp_fires_on_high(self):
        p = self._portfolio_with_long(tp="105")
        sigs = p.check_stop_triggers("SPY", high=Decimal("106"), low=Decimal("99"), close=Decimal("104"), timestamp=TS)
        assert len(sigs) == 1
        assert sigs[0].side == OrderSide.SELL
        assert sigs[0].signal_context["exit_reason"] == "take_profit"

    def test_long_tp_no_fire_when_high_below(self):
        p = self._portfolio_with_long(tp="105")
        sigs = p.check_stop_triggers("SPY", high=Decimal("104"), low=Decimal("99"), close=Decimal("103"), timestamp=TS)
        assert sigs == []

    # SL takes priority over TP (elif chain)
    def test_long_sl_takes_priority_over_tp(self):
        p = self._portfolio_with_long(sl="95", tp="105")
        # Both high touches TP and low touches SL — SL wins
        sigs = p.check_stop_triggers("SPY", high=Decimal("106"), low=Decimal("94"), close=Decimal("100"), timestamp=TS)
        assert len(sigs) == 1
        assert sigs[0].signal_context["exit_reason"] == "stop_loss"

    # Short position — SL fires on high (price rose against short)
    def test_short_sl_fires_on_high(self):
        p = self._portfolio_with_short(sl="105")
        sigs = p.check_stop_triggers("SPY", high=Decimal("106"), low=Decimal("99"), close=Decimal("103"), timestamp=TS)
        assert len(sigs) == 1
        # Covering a short requires a BUY — not SELL
        assert sigs[0].side == OrderSide.BUY
        assert sigs[0].signal_context["exit_reason"] == "stop_loss"

    def test_short_sl_no_fire_when_high_below(self):
        p = self._portfolio_with_short(sl="105")
        sigs = p.check_stop_triggers("SPY", high=Decimal("104"), low=Decimal("99"), close=Decimal("102"), timestamp=TS)
        assert sigs == []

    # Short position — TP fires on low (price fell in short's favour)
    def test_short_tp_fires_on_low(self):
        p = self._portfolio_with_short(tp="95")
        sigs = p.check_stop_triggers("SPY", high=Decimal("100"), low=Decimal("94"), close=Decimal("96"), timestamp=TS)
        assert len(sigs) == 1
        assert sigs[0].side == OrderSide.BUY
        assert sigs[0].signal_context["exit_reason"] == "take_profit"

    def test_short_tp_no_fire_when_low_above(self):
        p = self._portfolio_with_short(tp="95")
        sigs = p.check_stop_triggers("SPY", high=Decimal("100"), low=Decimal("96"), close=Decimal("98"), timestamp=TS)
        assert sigs == []

    # No position — returns empty
    def test_no_position_returns_empty(self):
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        sigs = p.check_stop_triggers("SPY", Decimal("100"), Decimal("95"), Decimal("98"), TS)
        assert sigs == []

    # No SL/TP prices set — returns empty
    def test_long_no_prices_set_returns_empty(self):
        p = self._portfolio_with_long()  # sl=None, tp=None
        sigs = p.check_stop_triggers("SPY", Decimal("50"), Decimal("50"), Decimal("50"), TS)
        assert sigs == []


# ── TradeRecord.direction convention tests ───────────────────────────────────

class TestTradeRecordSide:
    """LOGIC-04: side reflects trade direction; exit_side reflects close action."""

    def test_long_close_records_buy_direction_and_sell_exit(self):
        """Closing a long via SELL fill → side=BUY, exit_side=SELL."""
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.BUY, qty="10", price="100"))
        p.apply_fill(_fill(side=OrderSide.SELL, qty="10", price="110", ts=TS2))
        assert p.closed_trades[0].side == OrderSide.BUY
        assert p.closed_trades[0].exit_side == OrderSide.SELL

    def test_short_cover_records_sell_direction_and_buy_exit(self):
        """Covering a short via BUY fill → side=SELL, exit_side=BUY."""
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.SELL, qty="10", price="100"))
        p.apply_fill(_fill(side=OrderSide.BUY, qty="10", price="90", ts=TS2))
        assert p.closed_trades[0].side == OrderSide.SELL
        assert p.closed_trades[0].exit_side == OrderSide.BUY

    def test_force_close_long_preserves_buy_direction(self):
        """close_position() on a long preserves direction and records exit action."""
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.BUY, qty="10", price="100"))
        p.close_position("SPY", Decimal("105"), TS2, reason="backtest_end")
        assert p.closed_trades[0].side == OrderSide.BUY
        assert p.closed_trades[0].exit_side == OrderSide.SELL

    def test_force_close_short_preserves_sell_direction(self):
        """close_position() on a short preserves direction and records exit action."""
        p = BacktestPortfolio(initial_cash=Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.SELL, qty="10", price="100"))
        p.close_position("SPY", Decimal("90"), TS2, reason="backtest_end")
        assert p.closed_trades[0].side == OrderSide.SELL
        assert p.closed_trades[0].exit_side == OrderSide.BUY
