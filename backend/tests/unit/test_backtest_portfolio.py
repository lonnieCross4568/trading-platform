"""Tests for BacktestPortfolio — fill handling, stop triggers, exposure, and P&L."""
from __future__ import annotations

import pytest
from datetime import datetime, timezone
from decimal import Decimal

from services.backtest.portfolio import BacktestPortfolio, _Position
from core.models.enums import OrderSide, OrderType
from core.models.events import FillEvent


# The backtest event system stores naive UTC datetimes (BaseEvent.__post_init__
# strips tzinfo so all internal timestamps are consistently naive UTC).
TS = datetime(2024, 3, 15, 14, 30)   # naive UTC
TS2 = datetime(2024, 3, 15, 15, 0)   # naive UTC


def _fill(
    symbol="AAPL",
    side=OrderSide.BUY,
    qty=Decimal("100"),
    price=Decimal("100.00"),
    commission=Decimal("0.50"),
    ts=None,
) -> FillEvent:
    return FillEvent(
        timestamp=ts or TS,
        symbol=symbol,
        side=side,
        quantity=qty,
        price=price,
        commission=commission,
        fill=None,
    )


class TestBuyFill:
    def test_buy_reduces_cash_by_cost_plus_commission(self):
        p = BacktestPortfolio(Decimal("10000"))
        p.apply_fill(_fill(qty=Decimal("100"), price=Decimal("50.00"), commission=Decimal("1.00")))
        # cost = 100 * 50 + 1 = 5001
        assert p.cash == Decimal("10000") - Decimal("5001")

    def test_buy_creates_position(self):
        p = BacktestPortfolio(Decimal("10000"))
        p.apply_fill(_fill(qty=Decimal("100"), price=Decimal("50.00")))
        assert "AAPL" in p.open_positions
        pos = p.open_positions["AAPL"]
        assert pos.quantity == Decimal("100")
        assert pos.avg_cost == Decimal("50.00")

    def test_buy_updates_last_price(self):
        p = BacktestPortfolio(Decimal("10000"))
        p.apply_fill(_fill(price=Decimal("75.00")))
        assert p.last_prices["AAPL"] == Decimal("75.00")

    def test_second_buy_averages_cost(self):
        p = BacktestPortfolio(Decimal("50000"))
        p.apply_fill(_fill(qty=Decimal("100"), price=Decimal("100.00"), commission=Decimal("0")))
        p.apply_fill(_fill(qty=Decimal("100"), price=Decimal("110.00"), commission=Decimal("0")))
        pos = p.open_positions["AAPL"]
        # avg cost = (100*100 + 100*110) / 200 = 105.00
        assert pos.avg_cost == Decimal("105.00")
        assert pos.quantity == Decimal("200")


class TestSellFill:
    def test_sell_increases_cash_by_proceeds_minus_commission(self):
        p = BacktestPortfolio(Decimal("10000"))
        p.apply_fill(_fill(side=OrderSide.BUY, qty=Decimal("100"), price=Decimal("100.00"), commission=Decimal("0")))
        p.apply_fill(_fill(side=OrderSide.SELL, qty=Decimal("100"), price=Decimal("110.00"), commission=Decimal("1.00")))
        # proceeds = 100 * 110 - 1 = 10999
        assert p.cash == Decimal("10000") - Decimal("10000") + Decimal("10999")

    def test_sell_creates_trade_record(self):
        p = BacktestPortfolio(Decimal("20000"))
        p.apply_fill(_fill(side=OrderSide.BUY, qty=Decimal("100"), price=Decimal("100.00"), commission=Decimal("0")))
        p.apply_fill(_fill(side=OrderSide.SELL, qty=Decimal("100"), price=Decimal("110.00"), commission=Decimal("0")))
        assert len(p.closed_trades) == 1
        trade = p.closed_trades[0]
        assert trade.symbol == "AAPL"
        assert trade.entry_price == Decimal("100.00")
        assert trade.exit_price == Decimal("110.00")

    def test_full_sell_removes_position(self):
        p = BacktestPortfolio(Decimal("20000"))
        p.apply_fill(_fill(side=OrderSide.BUY, qty=Decimal("100"), price=Decimal("100.00"), commission=Decimal("0")))
        p.apply_fill(_fill(side=OrderSide.SELL, qty=Decimal("100"), price=Decimal("110.00"), commission=Decimal("0")))
        assert "AAPL" not in p.open_positions

    def test_partial_sell_reduces_quantity(self):
        p = BacktestPortfolio(Decimal("20000"))
        p.apply_fill(_fill(side=OrderSide.BUY, qty=Decimal("100"), price=Decimal("100.00"), commission=Decimal("0")))
        p.apply_fill(_fill(side=OrderSide.SELL, qty=Decimal("40"), price=Decimal("105.00"), commission=Decimal("0")))
        assert "AAPL" in p.open_positions
        assert p.open_positions["AAPL"].quantity == Decimal("60")

    def test_sell_with_no_open_position_is_noop(self):
        p = BacktestPortfolio(Decimal("10000"))
        initial_cash = p.cash
        # Sell without ever buying — should not raise
        p.apply_fill(_fill(side=OrderSide.SELL, qty=Decimal("50"), price=Decimal("100.00"), commission=Decimal("0")))
        # Cash increases (short proceeds added), but no trade record since no position
        assert len(p.closed_trades) == 0

    def test_net_pnl_on_trade_record_is_correct(self):
        p = BacktestPortfolio(Decimal("20000"))
        p.apply_fill(_fill(side=OrderSide.BUY, qty=Decimal("100"), price=Decimal("100.00"), commission=Decimal("0")))
        p.apply_fill(_fill(side=OrderSide.SELL, qty=Decimal("100"), price=Decimal("110.00"), commission=Decimal("5.00")))
        trade = p.closed_trades[0]
        # gross pnl = (110-100)*100 - 5 + 5 = 1000; net pnl = (110-100)*100 - 5 = 995
        assert trade.net_pnl == Decimal("995.00")


class TestEquityAndPositionsValue:
    def test_positions_value_uses_last_price(self):
        p = BacktestPortfolio(Decimal("10000"))
        p.apply_fill(_fill(qty=Decimal("100"), price=Decimal("100.00"), commission=Decimal("0")))
        p.update_price("AAPL", Decimal("110.00"), TS)
        assert p.positions_value == Decimal("11000")

    def test_positions_value_uses_avg_cost_if_no_last_price(self):
        p = BacktestPortfolio(Decimal("10000"))
        p.apply_fill(_fill(qty=Decimal("100"), price=Decimal("100.00"), commission=Decimal("0")))
        # last_prices is set by apply_fill, but let's remove it to test fallback
        del p.last_prices["AAPL"]
        # Should fall back to avg_cost
        assert p.positions_value == Decimal("10000")

    def test_equity_is_cash_plus_positions_value(self):
        p = BacktestPortfolio(Decimal("10000"))
        p.apply_fill(_fill(qty=Decimal("100"), price=Decimal("50.00"), commission=Decimal("0")))
        # cash = 10000 - 5000 = 5000; positions = 5000 (at avg_cost) => equity = 10000
        assert p.equity == Decimal("10000")

    def test_take_snapshot_records_equity(self):
        p = BacktestPortfolio(Decimal("10000"))
        p.take_snapshot(TS)
        assert len(p.equity_history) == 1
        ts, equity = p.equity_history[0]
        assert ts == TS
        assert equity == Decimal("10000")

    def test_initial_positions_value_is_zero(self):
        p = BacktestPortfolio(Decimal("10000"))
        assert p.positions_value == Decimal("0")


class TestExposure:
    def test_get_symbol_exposure_no_position(self):
        p = BacktestPortfolio(Decimal("10000"))
        assert p.get_symbol_exposure("AAPL") == Decimal("0")

    def test_get_symbol_exposure_with_position(self):
        p = BacktestPortfolio(Decimal("10000"))
        p.apply_fill(_fill(qty=Decimal("100"), price=Decimal("50.00"), commission=Decimal("0")))
        # last_prices set to 50.00
        exposure = p.get_symbol_exposure("AAPL")
        assert exposure == Decimal("5000.00")

    def test_get_sector_exposure_no_positions(self):
        p = BacktestPortfolio(Decimal("10000"))
        assert p.get_sector_exposure("technology") == Decimal("0")

    def test_get_sector_exposure_with_positions(self):
        p = BacktestPortfolio(Decimal("50000"))
        p.apply_fill(_fill(symbol="AAPL", qty=Decimal("100"), price=Decimal("100.00"), commission=Decimal("0")))
        p.apply_fill(_fill(symbol="MSFT", qty=Decimal("50"), price=Decimal("200.00"), commission=Decimal("0")))
        p.set_symbol_sector("AAPL", "technology")
        p.set_symbol_sector("MSFT", "technology")
        # AAPL exposure = 100*100 = 10000, MSFT = 50*200 = 10000 → total 20000
        exposure = p.get_sector_exposure("technology")
        assert exposure == Decimal("20000")

    def test_sector_exposure_excludes_other_sectors(self):
        p = BacktestPortfolio(Decimal("50000"))
        p.apply_fill(_fill(symbol="AAPL", qty=Decimal("100"), price=Decimal("100.00"), commission=Decimal("0")))
        p.set_symbol_sector("AAPL", "energy")
        assert p.get_sector_exposure("technology") == Decimal("0")

    def test_set_symbol_sector_stores_mapping(self):
        p = BacktestPortfolio(Decimal("10000"))
        p.set_symbol_sector("AAPL", "technology")
        assert p._symbol_sectors["AAPL"] == "technology"


class TestStopTriggers:
    def _portfolio_with_position(self, stop=None, tp=None) -> BacktestPortfolio:
        p = BacktestPortfolio(Decimal("20000"))
        p.apply_fill(_fill(qty=Decimal("100"), price=Decimal("100.00"), commission=Decimal("0")))
        pos = p.open_positions["AAPL"]
        if stop:
            pos.stop_loss_price = stop
        if tp:
            pos.take_profit_price = tp
        return p

    def test_no_triggers_when_no_position(self):
        p = BacktestPortfolio(Decimal("10000"))
        signals = p.check_stop_triggers("AAPL", Decimal("105"), Decimal("95"), Decimal("100"), TS)
        assert signals == []

    def test_no_triggers_when_no_stop_or_tp_set(self):
        p = self._portfolio_with_position()
        signals = p.check_stop_triggers("AAPL", Decimal("105"), Decimal("95"), Decimal("100"), TS)
        assert signals == []

    def test_stop_loss_triggered_when_low_hits(self):
        p = self._portfolio_with_position(stop=Decimal("95.00"))
        # low=94.00 ≤ stop=95.00 → should trigger
        signals = p.check_stop_triggers("AAPL", Decimal("100"), Decimal("94.00"), Decimal("97"), TS)
        assert len(signals) == 1
        assert signals[0].signal_context["exit_reason"] == "stop_loss"

    def test_stop_loss_not_triggered_when_low_above(self):
        p = self._portfolio_with_position(stop=Decimal("95.00"))
        # low=96 > stop=95 → no trigger
        signals = p.check_stop_triggers("AAPL", Decimal("102"), Decimal("96.00"), Decimal("100"), TS)
        assert signals == []

    def test_take_profit_triggered_when_high_hits(self):
        p = self._portfolio_with_position(tp=Decimal("110.00"))
        # high=111 ≥ tp=110 → should trigger
        signals = p.check_stop_triggers("AAPL", Decimal("111.00"), Decimal("100"), Decimal("105"), TS)
        assert len(signals) == 1
        assert signals[0].signal_context["exit_reason"] == "take_profit"

    def test_take_profit_not_triggered_when_high_below(self):
        p = self._portfolio_with_position(tp=Decimal("110.00"))
        # high=109 < tp=110 → no trigger
        signals = p.check_stop_triggers("AAPL", Decimal("109.00"), Decimal("98"), Decimal("105"), TS)
        assert signals == []

    def test_stop_loss_takes_priority_over_take_profit(self):
        """When both stop and TP hit simultaneously, stop_loss fires first (elif)."""
        p = self._portfolio_with_position(stop=Decimal("95.00"), tp=Decimal("110.00"))
        # low hits stop AND high hits tp — stop_loss elif branch taken first
        signals = p.check_stop_triggers("AAPL", Decimal("115.00"), Decimal("94.00"), Decimal("100"), TS)
        assert len(signals) == 1
        assert signals[0].signal_context["exit_reason"] == "stop_loss"

    def test_signal_has_correct_quantity(self):
        p = self._portfolio_with_position(stop=Decimal("90.00"))
        signals = p.check_stop_triggers("AAPL", Decimal("100"), Decimal("89.00"), Decimal("95"), TS)
        assert signals[0].quantity == Decimal("100")

    def test_signal_uses_market_order(self):
        p = self._portfolio_with_position(stop=Decimal("90.00"))
        signals = p.check_stop_triggers("AAPL", Decimal("100"), Decimal("89.00"), Decimal("95"), TS)
        assert signals[0].order_type == OrderType.MARKET


class TestClosePosition:
    def test_close_position_removes_it(self):
        p = BacktestPortfolio(Decimal("20000"))
        p.apply_fill(_fill(qty=Decimal("100"), price=Decimal("100.00"), commission=Decimal("0")))
        p.close_position("AAPL", Decimal("110.00"), TS2, reason="end_of_test")
        assert "AAPL" not in p.open_positions

    def test_close_position_adds_trade_record(self):
        p = BacktestPortfolio(Decimal("20000"))
        p.apply_fill(_fill(qty=Decimal("100"), price=Decimal("100.00"), commission=Decimal("0")))
        p.close_position("AAPL", Decimal("110.00"), TS2, reason="end_of_test")
        assert len(p.closed_trades) == 1
        assert p.closed_trades[0].exit_reason == "end_of_test"

    def test_close_position_adds_cash(self):
        p = BacktestPortfolio(Decimal("10000"))
        p.apply_fill(_fill(qty=Decimal("100"), price=Decimal("50.00"), commission=Decimal("0")))
        # cash after buy = 10000 - 5000 = 5000
        p.close_position("AAPL", Decimal("55.00"), TS2)
        # cash after close = 5000 + 100*55 = 10500
        assert p.cash == Decimal("10500")

    def test_close_nonexistent_position_is_noop(self):
        p = BacktestPortfolio(Decimal("10000"))
        initial_cash = p.cash
        p.close_position("UNKNOWN", Decimal("100.00"), TS)
        assert p.cash == initial_cash
        assert len(p.closed_trades) == 0

    def test_close_position_hold_duration_computed_correctly(self):
        """Regression: trial-end close must use naive UTC timestamp to avoid
        'can't subtract offset-naive and offset-aware datetimes' error."""
        p = BacktestPortfolio(Decimal("20000"))
        p.apply_fill(_fill(qty=Decimal("100"), price=Decimal("100.00"), commission=Decimal("0")))
        # TS is naive UTC (14:30), TS2 is naive UTC (15:00) → 30 min hold
        p.close_position("AAPL", Decimal("102.00"), TS2)
        trade = p.closed_trades[0]
        assert trade.hold_duration_minutes == 30.0

    def test_close_position_records_correct_pnl(self):
        p = BacktestPortfolio(Decimal("20000"))
        p.apply_fill(_fill(qty=Decimal("100"), price=Decimal("100.00"), commission=Decimal("0")))
        p.close_position("AAPL", Decimal("105.00"), TS2)
        trade = p.closed_trades[0]
        assert trade.net_pnl == Decimal("500.00")


class TestPositionClass:
    def test_position_defaults(self):
        pos = _Position(
            symbol="AAPL",
            quantity=Decimal("100"),
            avg_cost=Decimal("50.00"),
            entry_time=TS,
        )
        assert pos.stop_loss_price is None
        assert pos.take_profit_price is None
        assert pos.commission == Decimal("0")

    def test_position_with_stops(self):
        pos = _Position(
            symbol="TSLA",
            quantity=Decimal("50"),
            avg_cost=Decimal("200.00"),
            entry_time=TS,
        )
        pos.stop_loss_price = Decimal("190.00")
        pos.take_profit_price = Decimal("220.00")
        assert pos.stop_loss_price == Decimal("190.00")
        assert pos.take_profit_price == Decimal("220.00")
