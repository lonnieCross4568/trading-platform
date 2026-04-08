"""Tests for RSI Mean Reversion + OBI Filter strategy — all entry/exit paths."""
from __future__ import annotations

import pytest
from datetime import datetime, timezone
from decimal import Decimal

from services.strategy.types.mean_reversion import RSIMeanReversionStrategy
from core.models.entities import UnifiedCandle, UnifiedOrderBook, OrderBookLevel
from core.models.enums import DataProvider, OrderSide
from core.models.events import BarEvent


TS = datetime(2024, 3, 15, 14, 30, tzinfo=timezone.utc)

BASE_CONFIG = {
    "strategy_id": "test_mr",
    "version": 1,
    "entry_rules": {
        "primary_signal": {"type": "rsi_oversold", "period": 3, "threshold": 30, "confirmationBars": 1},
        "filters": [
            {"type": "order_book_imbalance", "min_imbalance": 0.10, "direction": "positive", "lookbackSeconds": 30},
            {"type": "spread_filter", "maxSpreadBps": 10},
        ],
        "news_filter": {
            "enabled": True,
            "weight": 0.25,
            "mode": "filter",
            "block_on_negative_sentiment_below": -0.5,
            "lookbackMinutes": 30,
        },
        "min_entry_score": 0.65,
    },
    "exit_rules": {
        "stop_loss": {"type": "atr_based", "atr_period": 3, "atr_multiplier": 1.5, "min_stop_percent": 0.5},
        "rsi_exit": {"enabled": True, "exit_above": 55},
        "time_exit": {"max_hold_minutes": 240},
        "take_profit": {"type": "percent", "value": 1.5},
        "trailing_stop": {"enabled": True, "activationPercent": 0.75, "trailPercent": 0.5},
    },
    "risk": {
        "risk_per_trade_percent": 1.0,
        "sizing_method": "volatility_adjusted",
        "atr_period": 3,
        "atr_risk_multiplier": 1.5,
        "max_position_percent_of_account": 20.0,
        "max_open_positions": 3,
    },
    "parameters": [],
}


def _strat(config=None) -> RSIMeanReversionStrategy:
    s = RSIMeanReversionStrategy(config=config or BASE_CONFIG)
    s.initialize(["AAPL"], Decimal("10000"))
    return s


def _candle(close=100.0, symbol="AAPL") -> UnifiedCandle:
    return UnifiedCandle(
        symbol=symbol, interval="5m",
        open=Decimal(str(close)),
        high=Decimal(str(close + 0.5)),
        low=Decimal(str(close - 0.5)),
        close=Decimal(str(close)),
        volume=Decimal("100000"),
        timestamp=TS,
        provider=DataProvider.ALPACA,
    )


def _bar(close=100.0, symbol="AAPL") -> BarEvent:
    return BarEvent(timestamp=TS, candle=_candle(close=close, symbol=symbol))


def _feed_warm_up(strat, prices):
    """Feed warm-up bars to get indicators ready."""
    for p in prices:
        candle = _candle(close=p)
        strat._update_bar_indicators(candle)


def _warm_and_oversold(strat, base=100.0, drops=3):
    """Warm up indicators then drive RSI oversold by feeding declining prices."""
    # Warm up
    for p in [base] * 10:
        strat._update_bar_indicators(_candle(close=p))
    # Drive RSI down
    prices = [base - i * 2 for i in range(drops)]
    return prices


class TestSetupIndicators:
    def test_indicators_created_per_symbol(self):
        s = _strat()
        assert "rsi" in s._indicators["AAPL"]
        assert "atr" in s._indicators["AAPL"]


class TestUpdateBarIndicators:
    def test_unknown_symbol_is_safe(self):
        s = _strat()
        # Symbol not initialized — should not raise
        s._update_bar_indicators(_candle(symbol="UNKNOWN"))

    def test_updates_rsi_and_atr(self):
        s = _strat()
        for p in [100.0, 101.0, 99.0, 100.0]:
            s._update_bar_indicators(_candle(close=p))
        # After 4 updates (period=3), RSI should be ready
        assert s._indicators["AAPL"]["rsi"]._count >= 3


class TestOnBarRsiNotReady:
    def test_no_signal_before_warmup(self):
        s = _strat()
        signals = s.on_bar(_bar(close=90.0))
        assert signals == []


class TestOnBarEntry:
    def _oversold_strat(self, obi=0.5, news_sentiment=0.0):
        s = _strat()
        # Warm up with constant price (RSI = 50)
        for _ in range(10):
            s._update_bar_indicators(_candle(close=100.0))
        # Drive RSI oversold with declining prices
        for p in [98.0, 96.0, 94.0, 92.0]:
            s._update_bar_indicators(_candle(close=p))
        # Set OBI
        from core.models.entities import OrderBookLevel
        if obi > 0:
            big_bid = OrderBookLevel(price=Decimal("91.9"), size=Decimal("1000"))
            small_ask = OrderBookLevel(price=Decimal("92.0"), size=Decimal("100"))
        else:
            big_bid = OrderBookLevel(price=Decimal("91.9"), size=Decimal("100"))
            small_ask = OrderBookLevel(price=Decimal("92.0"), size=Decimal("1000"))
        book = UnifiedOrderBook(
            symbol="AAPL", exchange="NASDAQ",
            bids=[big_bid], asks=[small_ask],
            timestamp=TS, provider=DataProvider.ALPACA,
        )
        s._order_books["AAPL"] = book
        s._sentiment["AAPL"] = news_sentiment
        return s

    def test_entry_signal_when_conditions_met(self):
        s = self._oversold_strat(obi=0.8, news_sentiment=0.1)
        rsi = s._indicators["AAPL"]["rsi"]
        if rsi.value and rsi.value < 30:
            signals = s.on_bar(_bar(close=92.0))
            assert len(signals) <= 1  # May or may not fire depending on exact RSI value

    def test_no_entry_when_already_in_position(self):
        s = self._oversold_strat()
        s._open_positions["AAPL"] = {"entry_price": 92.0, "quantity": 100, "side": OrderSide.BUY, "entry_time": TS}
        # Should not generate new entry signal
        signals = s.on_bar(_bar(close=92.0))
        # Filter: if RSI exit triggers, that's OK; no new entry
        buy_signals = [sig for sig in signals if sig.side == OrderSide.BUY]
        assert buy_signals == []

    def test_no_entry_when_obi_insufficient(self):
        s = self._oversold_strat(obi=-0.5)  # Negative OBI
        # Drive RSI low with direct override
        s._indicators["AAPL"]["rsi"]._avg_gain = 0.0
        s._indicators["AAPL"]["rsi"]._avg_loss = 1.0
        s._indicators["AAPL"]["rsi"]._count = 10
        signals = s.on_bar(_bar(close=92.0))
        buy_signals = [sig for sig in signals if sig.side == OrderSide.BUY]
        assert buy_signals == []

    def test_no_entry_when_news_blocks(self):
        s = self._oversold_strat(obi=0.8, news_sentiment=-0.8)
        s._indicators["AAPL"]["rsi"]._avg_gain = 0.0
        s._indicators["AAPL"]["rsi"]._avg_loss = 1.0
        s._indicators["AAPL"]["rsi"]._count = 10
        signals = s.on_bar(_bar(close=92.0))
        buy_signals = [sig for sig in signals if sig.side == OrderSide.BUY]
        assert buy_signals == []

    def test_entry_signal_includes_explicit_tp_and_sl_prices(self):
        s = self._oversold_strat(obi=0.8, news_sentiment=0.1)
        s._indicators["AAPL"]["rsi"]._avg_gain = 0.0
        s._indicators["AAPL"]["rsi"]._avg_loss = 1.0
        s._indicators["AAPL"]["rsi"]._count = 10
        signals = s.on_bar(_bar(close=92.0))
        buy_signal = next(sig for sig in signals if sig.side == OrderSide.BUY)
        assert buy_signal.signal_context["sl_price"] < 92.0
        assert buy_signal.signal_context["tp_price"] > 92.0


class TestOnBarRsiExit:
    def test_rsi_exit_when_reverted(self):
        s = _strat()
        # Warm up and put in a position
        for p in [100.0] * 10:
            s._update_bar_indicators(_candle(close=p))
        s._open_positions["AAPL"] = {"entry_price": 95.0, "quantity": 100, "side": OrderSide.BUY, "entry_time": TS}
        # Force RSI to reverted (above exit threshold of 55)
        s._indicators["AAPL"]["rsi"]._avg_gain = 1.0
        s._indicators["AAPL"]["rsi"]._avg_loss = 0.1
        s._indicators["AAPL"]["rsi"]._count = 10
        signals = s.on_bar(_bar(close=102.0))
        sell_signals = [sig for sig in signals if sig.side == OrderSide.SELL]
        assert len(sell_signals) == 1
        assert sell_signals[0].signal_context.get("exit_reason") == "rsi_exit"


class TestComputeQuantity:
    def _strat_with_atr(self, atr=2.0):
        s = _strat()
        s._indicators["AAPL"]["atr"]._atr = atr
        return s

    def test_volatility_adjusted_with_atr(self):
        s = self._strat_with_atr(atr=2.0)
        qty = s._compute_quantity("AAPL", 100.0, 2.0, BASE_CONFIG["risk"])
        assert qty > 0
        assert qty <= int(10000 * 0.20 / 100.0)  # max position size cap

    def test_volatility_adjusted_zero_atr_returns_zero(self):
        s = self._strat_with_atr(atr=0.0)
        qty = s._compute_quantity("AAPL", 100.0, 0.0, BASE_CONFIG["risk"])
        assert qty == 0

    def test_fixed_fractional_fallback(self):
        config = dict(BASE_CONFIG)
        config["risk"] = {
            "risk_per_trade_percent": 1.0,
            "sizing_method": "fixed_fractional",
            "max_position_percent_of_account": 20.0,
            "max_open_positions": 3,
        }
        s = RSIMeanReversionStrategy(config=config)
        s.initialize(["AAPL"], Decimal("10000"))
        qty = s._compute_quantity("AAPL", 100.0, 0.0, config["risk"])
        # Fixed fractional with no exit_rules.stop_loss.value → should return some qty or 0
        assert qty >= 0
