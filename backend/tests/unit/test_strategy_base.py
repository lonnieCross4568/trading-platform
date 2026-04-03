"""Tests for BaseStrategy — event handlers, time exits, signal helpers."""
from __future__ import annotations

import pytest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import MagicMock

from services.strategy.base import BaseStrategy
from core.models.entities import UnifiedOrderBook, OrderBookLevel
from core.models.enums import DataProvider, OrderSide, OrderType
from core.models.events import (
    BarEvent, DepthEvent, FillEvent, HeartbeatEvent,
    NewsEvent, QuoteEvent, TickEvent,
)


TS = datetime(2024, 3, 15, 14, 30, tzinfo=timezone.utc)


class ConcreteStrategy(BaseStrategy):
    """Minimal concrete implementation for testing."""

    def _setup_indicators(self, symbol: str) -> None:
        pass

    def on_bar(self, event: BarEvent):
        self._update_bar_indicators(event.candle)
        return []


class TestBaseStrategyInitialise:
    def test_initialise_sets_symbols(self):
        s = ConcreteStrategy(config={})
        s.initialize(["AAPL", "MSFT"], Decimal("10000"))
        assert s.symbols == ["AAPL", "MSFT"]

    def test_initialise_sets_capital(self):
        s = ConcreteStrategy(config={})
        s.initialize(["AAPL"], Decimal("25000"))
        assert s.initial_capital == Decimal("25000")

    def test_initialise_default_is_backtest(self):
        s = ConcreteStrategy(config={})
        s.initialize(["AAPL"], Decimal("10000"))
        assert s.is_backtest is True

    def test_on_start_called_during_initialise(self):
        called = []

        class TrackedStrategy(ConcreteStrategy):
            def on_start(self):
                called.append(True)

        s = TrackedStrategy(config={})
        s.initialize(["AAPL"], Decimal("10000"))
        assert called == [True]


class TestDefaultEventHandlers:
    def setup_method(self):
        self.s = ConcreteStrategy(config={"strategy_id": "test"})
        self.s.initialize(["AAPL"], Decimal("10000"))

    def test_on_bar_returns_empty_list(self, sample_candle, utcnow):
        from core.models.events import BarEvent
        event = BarEvent(timestamp=TS, candle=sample_candle)
        result = self.s.on_bar(event)
        assert result == []

    def test_on_tick_returns_empty(self):
        from core.models.entities import TickData
        tick = TickData(
            symbol="AAPL", exchange="NASDAQ",
            price=Decimal("100"), size=Decimal("10"),
            timestamp=TS, provider=DataProvider.ALPACA,
        )
        result = self.s.on_tick(TickEvent(timestamp=TS, tick=tick))
        assert result == []

    def test_on_quote_returns_empty(self, sample_quote):
        result = self.s.on_quote(QuoteEvent(timestamp=TS, quote=sample_quote))
        assert result == []

    def test_on_heartbeat_returns_empty(self):
        result = self.s.on_heartbeat(HeartbeatEvent(timestamp=TS, source="test"))
        assert result == []


class TestOnDepth:
    def test_stores_order_book(self, sample_order_book):
        s = ConcreteStrategy(config={})
        s.initialize(["AAPL"], Decimal("10000"))
        event = DepthEvent(timestamp=TS, book=sample_order_book)
        s.on_depth(event)
        assert s._order_books["AAPL"] is sample_order_book

    def test_returns_empty_list(self, sample_order_book):
        s = ConcreteStrategy(config={})
        s.initialize(["AAPL"], Decimal("10000"))
        result = s.on_depth(DepthEvent(timestamp=TS, book=sample_order_book))
        assert result == []


class TestOnNews:
    def test_updates_sentiment_ema(self):
        s = ConcreteStrategy(config={})
        s.initialize(["AAPL"], Decimal("10000"))
        event = NewsEvent(
            timestamp=TS,
            headline="AAPL beats earnings",
            sentiment_score=0.8,
            symbols=["AAPL"],
        )
        s.on_news(event)
        # EMA: 0.0 * 0.9 + 0.8 * 0.1 = 0.08
        assert s._sentiment["AAPL"] == pytest.approx(0.08)

    def test_handles_multiple_symbols(self):
        s = ConcreteStrategy(config={})
        s.initialize(["AAPL", "MSFT"], Decimal("10000"))
        event = NewsEvent(
            timestamp=TS, headline="Tech rally",
            sentiment_score=0.5, symbols=["AAPL", "MSFT"],
        )
        s.on_news(event)
        assert s._sentiment["AAPL"] > 0
        assert s._sentiment["MSFT"] > 0


class TestOnFill:
    def setup_method(self):
        self.s = ConcreteStrategy(config={})
        self.s.initialize(["AAPL"], Decimal("10000"))

    def _fill_event(self, side, qty=100, price=100.0):
        from core.models.entities import Fill
        from uuid import uuid4
        fill = Fill(
            order_id=uuid4(),
            quantity=Decimal(str(qty)),
            price=Decimal(str(price)),
            fill_time=TS,
        )
        return FillEvent(
            timestamp=TS,
            fill=fill,
            order_id=str(fill.order_id),
            symbol="AAPL",
            side=side,
            quantity=Decimal(str(qty)),
            price=Decimal(str(price)),
        )

    def test_buy_fill_adds_open_position(self):
        self.s.on_fill(self._fill_event(OrderSide.BUY))
        assert "AAPL" in self.s._open_positions

    def test_buy_fill_records_entry_price(self):
        self.s.on_fill(self._fill_event(OrderSide.BUY, price=150.0))
        assert self.s._open_positions["AAPL"]["entry_price"] == 150.0

    def test_sell_fill_removes_open_position(self):
        self.s.on_fill(self._fill_event(OrderSide.BUY))
        self.s.on_fill(self._fill_event(OrderSide.SELL))
        assert "AAPL" not in self.s._open_positions

    def test_sell_fill_no_existing_position_opens_short(self):
        # SELL with no prior BUY → opens a short position (not a no-op)
        self.s.on_fill(self._fill_event(OrderSide.SELL))
        assert "AAPL" in self.s._open_positions
        assert self.s._open_positions["AAPL"]["side"] == OrderSide.SELL


class TestTimeExits:
    def test_no_config_returns_empty(self):
        s = ConcreteStrategy(config={})
        s.initialize(["AAPL"], Decimal("10000"))
        s._open_positions["AAPL"] = {"entry_time": TS, "quantity": 100, "side": OrderSide.BUY}
        portfolio = MagicMock()
        result = s.check_time_exits(TS + timedelta(hours=5), portfolio)
        assert result == []

    def test_time_exit_triggered_when_exceeded(self, sample_candle):
        s = ConcreteStrategy(config={
            "exit_rules": {"time_exit": {"max_hold_minutes": 60}}
        })
        s.initialize(["AAPL"], Decimal("10000"))
        entry_time = TS - timedelta(minutes=90)  # 90 min ago > 60 min limit
        s._open_positions["AAPL"] = {"entry_time": entry_time, "quantity": 100}
        portfolio = MagicMock()
        pos_mock = MagicMock()
        pos_mock.quantity = Decimal("100")
        portfolio.open_positions = {"AAPL": pos_mock}
        signals = s.check_time_exits(TS, portfolio)
        assert len(signals) == 1
        assert signals[0].side == OrderSide.SELL

    def test_time_exit_not_triggered_before_limit(self):
        s = ConcreteStrategy(config={
            "exit_rules": {"time_exit": {"max_hold_minutes": 120}}
        })
        s.initialize(["AAPL"], Decimal("10000"))
        entry_time = TS - timedelta(minutes=60)  # 60 min ago < 120 limit
        s._open_positions["AAPL"] = {"entry_time": entry_time}
        portfolio = MagicMock()
        portfolio.open_positions = {}
        signals = s.check_time_exits(TS, portfolio)
        assert signals == []

    def test_time_exit_no_portfolio_position_skipped(self):
        s = ConcreteStrategy(config={
            "exit_rules": {"time_exit": {"max_hold_minutes": 30}}
        })
        s.initialize(["AAPL"], Decimal("10000"))
        s._open_positions["AAPL"] = {"entry_time": TS - timedelta(hours=2)}
        portfolio = MagicMock()
        portfolio.open_positions = {}  # not actually in portfolio
        signals = s.check_time_exits(TS, portfolio)
        assert signals == []


class TestSignalHelpers:
    def setup_method(self):
        self.s = ConcreteStrategy(config={"strategy_id": "test_strat"})
        self.s.initialize(["AAPL"], Decimal("10000"))

    def test_make_entry_signal_fields(self):
        sig = self.s._make_entry_signal("AAPL", Decimal("100"), TS)
        assert sig.side == OrderSide.BUY
        assert sig.symbol == "AAPL"
        assert sig.quantity == Decimal("100")
        assert sig.order_type == OrderType.MARKET

    def test_make_entry_signal_with_context(self):
        ctx = {"rsi": 28.5, "reason": "oversold"}
        sig = self.s._make_entry_signal("AAPL", Decimal("50"), TS, context=ctx)
        assert sig.signal_context == ctx

    def test_make_exit_signal_fields(self):
        sig = self.s._make_exit_signal("AAPL", Decimal("100"), TS, reason="take_profit")
        assert sig.side == OrderSide.SELL
        assert sig.signal_context["exit_reason"] == "take_profit"

    def test_get_news_filter_score_default_zero(self):
        assert self.s._get_news_filter_score("AAPL") == 0.0

    def test_get_news_filter_score_after_update(self):
        self.s._sentiment["AAPL"] = 0.5
        assert self.s._get_news_filter_score("AAPL") == 0.5

    def test_get_obi_no_book_returns_none(self):
        assert self.s._get_obi("AAPL") is None

    def test_get_obi_with_book(self, sample_order_book):
        self.s._order_books["AAPL"] = sample_order_book
        obi = self.s._get_obi("AAPL")
        assert obi is not None
        assert -1.0 <= obi <= 1.0


class TestUpdateIndicators:
    def test_update_indicators_calls_update_bar_indicators(self, sample_candle):
        called = []

        class TrackedStrategy(ConcreteStrategy):
            def _update_bar_indicators(self, candle):
                called.append(candle.symbol)

        s = TrackedStrategy(config={})
        s.initialize(["AAPL"], Decimal("10000"))
        from core.models.events import BarEvent
        s._update_indicators(BarEvent(timestamp=TS, candle=sample_candle))
        assert called == ["AAPL"]
