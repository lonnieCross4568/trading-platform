"""Tests for BaseStrategy — event handlers, time exits, signal helpers."""
from __future__ import annotations

from collections import deque
import pytest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import MagicMock

from services.strategy.base import BaseStrategy
from core.models.entities import UnifiedCandle, UnifiedOrderBook, OrderBookLevel
from core.models.enums import DataProvider, OrderSide, OrderType, TimeInForce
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


class SecondaryConcreteStrategy(ConcreteStrategy):
    def _setup_indicators(self, symbol: str) -> None:
        super()._setup_indicators(symbol)
        if not hasattr(self, "_secondary_bar_history"):
            self._secondary_bar_history = {}
        self._secondary_bar_history[symbol] = deque(maxlen=32)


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

    def _fill_event(self, side, qty=100, price=100.0, signal_context=None):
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
            signal_context=signal_context or {},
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

    def test_same_side_buy_adds_to_existing_long(self):
        self.s.on_fill(self._fill_event(OrderSide.BUY, qty=40, price=100.0))
        self.s.on_fill(self._fill_event(OrderSide.BUY, qty=10, price=110.0))
        pos = self.s._open_positions["AAPL"]
        assert pos["quantity"] == pytest.approx(50.0)
        assert pos["entry_price"] == pytest.approx(102.0)

    def test_same_side_sell_adds_to_existing_short(self):
        self.s.on_fill(self._fill_event(OrderSide.SELL, qty=40, price=100.0))
        self.s.on_fill(self._fill_event(OrderSide.SELL, qty=10, price=90.0))
        pos = self.s._open_positions["AAPL"]
        assert pos["quantity"] == pytest.approx(50.0)
        assert pos["entry_price"] == pytest.approx(98.0)

    def test_live_broker_trailing_stop_is_queued_after_entry_fill(self):
        s = ConcreteStrategy(config={
            "exit_rules": {
                "trailing_stop": {
                    "enabled": True,
                    "trailPercent": 1.5,
                    "orderMode": "broker",
                }
            }
        })
        s.initialize(["AAPL"], Decimal("10000"), is_backtest=False)
        s.on_fill(self._fill_event(OrderSide.BUY, qty=25, price=100.0))
        staged = s.drain_post_fill_signals()
        assert len(staged) == 1
        assert staged[0].order_type == OrderType.TRAILING_STOP
        assert staged[0].side == OrderSide.SELL
        assert staged[0].stop_price == Decimal("1.5")
        assert staged[0].time_in_force == TimeInForce.GTC

    def test_live_scale_out_waits_until_tp1_fill_before_queuing_trailing(self):
        s = ConcreteStrategy(config={
            "exitRules": {
                "takeProfit": {"value": 2.0},
                "scaleOut": {
                    "enabled": True,
                    "quantityPercent": 50,
                    "moveStopToBreakeven": True,
                },
                "trailingStop": {
                    "enabled": True,
                    "trailPercent": 1.0,
                    "orderMode": "broker",
                },
            }
        })
        s.initialize(["AAPL"], Decimal("10000"), is_backtest=False)

        entry_fill = self._fill_event(
            OrderSide.BUY,
            qty=10,
            price=100.0,
            signal_context={
                "position_protection": {
                    "take_profit_pct": 2.0,
                    "scale_out_enabled": True,
                    "scale_out_fraction": 0.5,
                    "move_stop_to_breakeven": True,
                    "trailing_stop_pct": 1.0,
                }
            },
        )
        s.on_fill(entry_fill)
        assert s.drain_post_fill_signals() == []

        pos = s._open_positions["AAPL"]
        assert pos["scale_out_enabled"] is True
        assert pos["scale_out_taken"] is False
        assert pos["take_profit_price"] == pytest.approx(102.0)

        tp_fill = self._fill_event(
            OrderSide.SELL,
            qty=5,
            price=102.0,
            signal_context={
                "exit_reason": "take_profit",
                "scale_out_exit": True,
                "scale_out_stage": "tp1",
            },
        )
        s.on_fill(tp_fill)

        pos = s._open_positions["AAPL"]
        assert pos["quantity"] == pytest.approx(5.0)
        assert pos["scale_out_taken"] is True
        assert pos["take_profit_price"] is None
        assert pos["stop_loss_price"] == pytest.approx(100.0)
        assert pos["trailing_stop_broker_managed"] is True

        staged = s.drain_post_fill_signals()
        assert len(staged) == 1
        assert staged[0].order_type == OrderType.TRAILING_STOP
        assert staged[0].quantity == Decimal("5.0")
        assert staged[0].side == OrderSide.SELL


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

    def test_time_exit_short_position_emits_buy(self):
        s = ConcreteStrategy(config={
            "exit_rules": {"time_exit": {"max_hold_minutes": 30}}
        })
        s.initialize(["AAPL"], Decimal("10000"))
        s._open_positions["AAPL"] = {
            "entry_time": TS - timedelta(hours=2),
            "quantity": 100,
            "side": OrderSide.SELL,
        }
        portfolio = MagicMock()
        pos_mock = MagicMock()
        pos_mock.quantity = Decimal("100")
        pos_mock.is_short = True
        portfolio.open_positions = {"AAPL": pos_mock}
        signals = s.check_time_exits(TS, portfolio)
        assert len(signals) == 1
        assert signals[0].side == OrderSide.BUY

    def test_intraday_eod_force_close_emits_sell_for_long(self):
        s = ConcreteStrategy(config={"data_granularity": "5m"})
        s.initialize(["AAPL"], Decimal("10000"))
        s._open_positions["AAPL"] = {
            "entry_time": TS,
            "quantity": 100,
            "side": OrderSide.BUY,
        }
        portfolio = MagicMock()
        pos_mock = MagicMock()
        pos_mock.quantity = Decimal("100")
        portfolio.open_positions = {"AAPL": pos_mock}
        cutoff = datetime(2024, 3, 15, 19, 55, tzinfo=timezone.utc)
        signals = s.check_time_exits(cutoff, portfolio)
        assert len(signals) == 1
        assert signals[0].side == OrderSide.SELL
        assert signals[0].signal_context["exit_reason"] == "eod_force_close"

    def test_intraday_eod_force_close_emits_buy_for_short(self):
        s = ConcreteStrategy(config={"data_granularity": "5m"})
        s.initialize(["AAPL"], Decimal("10000"))
        s._open_positions["AAPL"] = {
            "entry_time": TS,
            "quantity": 100,
            "side": OrderSide.SELL,
        }
        portfolio = MagicMock()
        pos_mock = MagicMock()
        pos_mock.quantity = Decimal("100")
        pos_mock.is_short = True
        portfolio.open_positions = {"AAPL": pos_mock}
        cutoff = datetime(2024, 3, 15, 19, 55, tzinfo=timezone.utc)
        signals = s.check_time_exits(cutoff, portfolio)
        assert len(signals) == 1
        assert signals[0].side == OrderSide.BUY

    def test_intraday_eod_force_close_skips_crypto_by_default(self):
        s = ConcreteStrategy(config={"data_granularity": "5m"})
        s.initialize(["BTC/USD"], Decimal("10000"))
        s._open_positions["BTC/USD"] = {
            "entry_time": TS,
            "quantity": 1,
            "side": OrderSide.BUY,
        }
        portfolio = MagicMock()
        pos_mock = MagicMock()
        pos_mock.quantity = Decimal("1")
        portfolio.open_positions = {"BTC/USD": pos_mock}
        cutoff = datetime(2024, 3, 15, 19, 55, tzinfo=timezone.utc)
        assert s.check_time_exits(cutoff, portfolio) == []

    def test_allow_overnight_disables_eod_force_close(self):
        s = ConcreteStrategy(config={
            "data_granularity": "5m",
            "allow_overnight_positions": True,
        })
        s.initialize(["AAPL"], Decimal("10000"))
        s._open_positions["AAPL"] = {
            "entry_time": TS,
            "quantity": 100,
            "side": OrderSide.BUY,
        }
        portfolio = MagicMock()
        pos_mock = MagicMock()
        pos_mock.quantity = Decimal("100")
        portfolio.open_positions = {"AAPL": pos_mock}
        cutoff = datetime(2024, 3, 15, 19, 55, tzinfo=timezone.utc)
        assert s.check_time_exits(cutoff, portfolio) == []

    def test_live_force_close_can_emit_moc(self):
        s = ConcreteStrategy(config={
            "data_granularity": "5m",
            "force_close_order_type": "moc",
        })
        s.initialize(["AAPL"], Decimal("10000"), is_backtest=False)
        s._open_positions["AAPL"] = {
            "entry_time": TS,
            "quantity": 100,
            "side": OrderSide.BUY,
        }
        portfolio = MagicMock()
        pos_mock = MagicMock()
        pos_mock.quantity = Decimal("100")
        portfolio.open_positions = {"AAPL": pos_mock}
        cutoff = datetime(2024, 3, 15, 19, 50, tzinfo=timezone.utc)
        signals = s.check_time_exits(cutoff, portfolio)
        assert len(signals) == 1
        assert signals[0].time_in_force == TimeInForce.MOC

    def test_backtest_force_close_moc_config_stays_day_order(self):
        s = ConcreteStrategy(config={
            "data_granularity": "5m",
            "force_close_order_type": "moc",
        })
        s.initialize(["AAPL"], Decimal("10000"), is_backtest=True)
        s._open_positions["AAPL"] = {
            "entry_time": TS,
            "quantity": 100,
            "side": OrderSide.BUY,
        }
        portfolio = MagicMock()
        pos_mock = MagicMock()
        pos_mock.quantity = Decimal("100")
        portfolio.open_positions = {"AAPL": pos_mock}
        cutoff = datetime(2024, 3, 15, 19, 55, tzinfo=timezone.utc)
        signals = s.check_time_exits(cutoff, portfolio)
        assert len(signals) == 1
        assert signals[0].time_in_force == TimeInForce.DAY


class TestEntryWindows:
    def _strategy(self, **config):
        s = ConcreteStrategy(config={"data_granularity": "5m", **config})
        s.initialize(["AAPL"], Decimal("10000"))
        return s

    def test_default_filter_blocks_first_15_minutes_of_session(self):
        s = self._strategy()
        ts = datetime(2024, 1, 2, 14, 35, tzinfo=timezone.utc)  # 09:35 ET
        sig = s._make_entry_signal("AAPL", Decimal("10"), ts)
        assert s._entries_allowed_at(ts) is False
        assert s._filter_entry_signals([sig], ts) == []

    def test_default_filter_allows_mid_session_entry(self):
        s = self._strategy()
        ts = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)  # 10:00 ET
        sig = s._make_entry_signal("AAPL", Decimal("10"), ts)
        assert s._entries_allowed_at(ts) is True
        assert s._filter_entry_signals([sig], ts) == [sig]

    def test_allowed_entry_windows_override_supports_multiple_ranges(self):
        s = self._strategy(
            allowed_entry_windows="10:00-11:00, 13:00-14:00",
        )
        allowed = datetime(2024, 1, 2, 15, 30, tzinfo=timezone.utc)  # 10:30 ET
        blocked = datetime(2024, 1, 2, 16, 30, tzinfo=timezone.utc)  # 11:30 ET
        assert s._entries_allowed_at(allowed) is True
        assert s._entries_allowed_at(blocked) is False

    def test_empty_allowed_entry_windows_blocks_all_entries(self):
        s = self._strategy(allowed_entry_windows=[])
        ts = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)
        sig = s._make_entry_signal("AAPL", Decimal("10"), ts)
        assert s._entries_allowed_at(ts) is False
        assert s._filter_entry_signals([sig], ts) == []

    def test_entry_filter_keeps_exit_signals(self):
        s = self._strategy()
        ts = datetime(2024, 1, 2, 14, 35, tzinfo=timezone.utc)  # blocked
        exit_sig = s._make_exit_signal("AAPL", Decimal("10"), ts, reason="time_exit")
        assert s._filter_entry_signals([exit_sig], ts) == [exit_sig]


class TestHigherTimeframeConfirmation:
    def _strategy(self, **config):
        s = ConcreteStrategy(
            config={
                "data_granularity": "15m",
                "allowed_entry_windows": "00:00-23:59",
                **config,
            }
        )
        s.initialize(["AAPL"], Decimal("10000"))
        return s

    def _secondary_strategy(self, **config):
        s = SecondaryConcreteStrategy(
            config={
                "data_granularity": "15m",
                "secondary_interval": "1h",
                "allowed_entry_windows": "00:00-23:59",
                **config,
            }
        )
        s.initialize(["AAPL"], Decimal("10000"))
        return s

    @staticmethod
    def _bar(close: float, dt: datetime) -> BarEvent:
        candle = UnifiedCandle(
            symbol="AAPL",
            interval="15m",
            timestamp=dt,
            open=Decimal(str(close)),
            high=Decimal(str(close * 1.001)),
            low=Decimal(str(close * 0.999)),
            close=Decimal(str(close)),
            volume=Decimal("1000"),
            provider=DataProvider.ALPACA,
        )
        return BarEvent(timestamp=dt, candle=candle)

    def test_blocks_long_when_aggregated_higher_tf_trend_is_down(self):
        s = self._strategy(higher_tf_sma_period=3, higher_tf_multiple=4)
        start = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)
        prices = [
            100.0, 101.0, 102.0, 103.0,
            104.0, 105.0, 106.0, 107.0,
            108.0, 109.0, 110.0, 111.0,
            100.0, 99.0, 98.0, 97.0,
        ]
        for idx, price in enumerate(prices):
            s.on_bar(self._bar(price, start + timedelta(minutes=15 * idx)))

        ts = start + timedelta(minutes=15 * len(prices))
        sig = s._make_entry_signal("AAPL", Decimal("10"), ts, side=OrderSide.BUY)
        assert s._filter_entry_signals([sig], ts) == []

    def test_blocks_short_when_aggregated_higher_tf_trend_is_up(self):
        s = self._strategy(higher_tf_sma_period=3, higher_tf_multiple=4)
        start = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)
        prices = [
            97.0, 98.0, 99.0, 100.0,
            101.0, 102.0, 103.0, 104.0,
            105.0, 106.0, 107.0, 108.0,
            109.0, 110.0, 111.0, 112.0,
        ]
        for idx, price in enumerate(prices):
            s.on_bar(self._bar(price, start + timedelta(minutes=15 * idx)))

        ts = start + timedelta(minutes=15 * len(prices))
        sig = s._make_entry_signal("AAPL", Decimal("10"), ts, side=OrderSide.SELL)
        assert s._filter_entry_signals([sig], ts) == []

    def test_skips_filter_when_history_is_insufficient(self):
        s = self._strategy(higher_tf_sma_period=5, higher_tf_multiple=4)
        start = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)
        for idx, price in enumerate([100.0, 101.0, 102.0, 103.0, 104.0]):
            s.on_bar(self._bar(price, start + timedelta(minutes=15 * idx)))

        ts = start + timedelta(minutes=90)
        sig = s._make_entry_signal("AAPL", Decimal("10"), ts, side=OrderSide.BUY)
        assert s._filter_entry_signals([sig], ts) == [sig]

    def test_secondary_history_takes_precedence_when_available(self):
        s = self._secondary_strategy(higher_tf_sma_period=5)
        start = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)
        for idx, price in enumerate([110.0, 108.0, 106.0, 104.0, 102.0, 100.0, 98.0, 96.0]):
            s.on_bar(self._bar(price, start + timedelta(minutes=15 * idx)))

        s._secondary_bar_history["AAPL"] = deque([98.0, 99.0, 100.0, 101.0, 103.0], maxlen=16)
        ts = start + timedelta(minutes=15 * 8)
        sig = s._make_entry_signal("AAPL", Decimal("10"), ts, side=OrderSide.BUY)
        assert s._filter_entry_signals([sig], ts) == [sig]

    def test_secondary_history_skips_filter_when_insufficient(self):
        s = self._secondary_strategy(higher_tf_sma_period=5)
        start = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)
        for idx, price in enumerate([110.0, 108.0, 106.0, 104.0, 102.0, 100.0, 98.0, 96.0]):
            s.on_bar(self._bar(price, start + timedelta(minutes=15 * idx)))

        s._secondary_bar_history["AAPL"] = deque([100.0, 99.0, 98.0], maxlen=16)
        ts = start + timedelta(minutes=15 * 8)
        sig = s._make_entry_signal("AAPL", Decimal("10"), ts, side=OrderSide.BUY)
        assert s._filter_entry_signals([sig], ts) == [sig]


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

    def test_make_entry_signal_adds_position_protection_from_config(self):
        s = ConcreteStrategy(config={
            "strategy_id": "with_protection",
            "take_profit_pct": 2.0,
            "stop_loss_pct": 1.0,
            "exit_rules": {
                "trailing_stop": {
                    "enabled": True,
                    "trailPercent": 0.75,
                    "activationPercent": 1.25,
                }
            },
        })
        s.initialize(["AAPL"], Decimal("10000"))
        sig = s._make_entry_signal("AAPL", Decimal("10"), TS, context={"entry_reason": "test"})
        protection = sig.signal_context["position_protection"]
        assert protection["take_profit_pct"] == 2.0
        assert protection["stop_loss_pct"] == 1.0
        assert protection["trailing_stop_pct"] == 0.75
        assert protection["trailing_activation_pct"] == 1.25
        assert sig.signal_context["entry_reason"] == "test"

    def test_make_entry_signal_parses_scale_out_from_camel_case_config(self):
        s = ConcreteStrategy(config={
            "strategy_id": "with_scale_out",
            "exitRules": {
                "takeProfit": {"value": 2.5},
                "trailingStop": {
                    "enabled": True,
                    "trailPercent": 0.5,
                    "activationPercent": 1.0,
                },
                "scaleOut": {
                    "enabled": True,
                    "quantityPercent": 50,
                    "moveStopToBreakeven": True,
                },
            },
        })
        s.initialize(["AAPL"], Decimal("10000"))
        sig = s._make_entry_signal("AAPL", Decimal("10"), TS)
        protection = sig.signal_context["position_protection"]
        assert protection["take_profit_pct"] == 2.5
        assert protection["trailing_stop_pct"] == 0.5
        assert protection["trailing_activation_pct"] == 1.0
        assert protection["scale_out_enabled"] is True
        assert protection["scale_out_fraction"] == pytest.approx(0.5)
        assert protection["move_stop_to_breakeven"] is True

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
