"""
Unit tests for the Donchian Channel Breakout strategy.

Covers:
  - Channel high/low computed from prior bars (no look-ahead)
  - Long entry fires when close breaks above channel high
  - Short entry fires when close breaks below channel low (allow_short=True)
  - No entry when require_close_above=True and only high touches the channel
  - Stop loss exit (intrabar low)
  - Take profit exit (intrabar high)
  - Time exit after max_hold_bars
  - No double-entry while in a position
  - Position sizing scales with current_equity
  - min_atr_pct filter blocks low-vol entries
  - loader registers 'breakout' type
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from decimal import Decimal

import pytest

from services.strategy.types.breakout import BreakoutStrategy
from services.strategy.loader import get_strategy_class
from core.models.entities import UnifiedCandle
from core.models.enums import DataProvider, OrderSide, OrderType
from core.models.events import BarEvent


# ── Helpers ───────────────────────────────────────────────────────────────────

SYMBOL = "BTC/USD"

def _cfg(**overrides) -> dict:
    defaults = {
        "strategy_id": "test",
        "breakout_period": 5,
        "atr_period": 3,
        "atr_stop_mult": 1.0,
        "atr_tp_mult": 2.0,
        "max_hold_bars": 10,
        "position_size_pct": 10.0,
        "min_atr_pct": 0.0,
        "allow_short": False,
        "require_close_above": True,
    }
    defaults.update(overrides)
    return defaults


def _make_strat(**overrides) -> BreakoutStrategy:
    s = BreakoutStrategy(config=_cfg(**overrides))
    s.initialize(symbols=[SYMBOL], initial_capital=Decimal("10000"), is_backtest=True)
    return s


def _bar(
    close: float,
    high: float | None = None,
    low: float | None = None,
    dt: datetime | None = None,
) -> BarEvent:
    if dt is None:
        dt = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
    candle = UnifiedCandle(
        symbol=SYMBOL,
        interval="30m",
        timestamp=dt,
        open=close * 0.999,
        high=high if high is not None else close * 1.001,
        low=low if low is not None else close * 0.999,
        close=close,
        volume=1_000_000,
        provider=DataProvider.ALPACA,
    )
    return BarEvent(timestamp=dt, candle=candle)


def _feed_bars(strat: BreakoutStrategy, prices: list[float], start_dt: datetime | None = None) -> list:
    """Feed a series of flat bars and return the last signals list."""
    dt = start_dt or datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
    signals = []
    for i, p in enumerate(prices):
        signals = strat.on_bar(_bar(p, dt=dt + timedelta(minutes=30 * i)))
    return signals


# ── Channel tests ─────────────────────────────────────────────────────────────

class TestChannel:

    def test_no_signal_before_enough_bars(self):
        s = _make_strat()
        # Need breakout_period + 1 bars to have a channel; atr_period + 1 for ATR
        for _ in range(4):
            signals = s.on_bar(_bar(100.0))
        assert signals == []

    def test_channel_excludes_current_bar(self):
        """The channel high/low must be computed from prior bars only."""
        s = _make_strat(breakout_period=3)
        dt = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
        # Bars: 100, 100, 100 → channel high = 100
        # Bar 4 closes at 101 → should trigger breakout
        prices = [100.0, 100.0, 100.0]
        for i, p in enumerate(prices):
            s.on_bar(_bar(p, dt=dt + timedelta(minutes=30 * i)))
        # 4th bar closes above channel high of 100
        signals = s.on_bar(_bar(101.0, dt=dt + timedelta(minutes=90)))
        entry = [sig for sig in signals if sig.side == OrderSide.BUY]
        assert len(entry) == 1

    def test_no_entry_when_close_at_channel_high(self):
        """Close must strictly exceed channel high, not equal it."""
        s = _make_strat(breakout_period=3)
        dt = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
        prices = [100.0, 100.0, 100.0]
        for i, p in enumerate(prices):
            s.on_bar(_bar(p, dt=dt + timedelta(minutes=30 * i)))
        # Close == channel high — should NOT trigger
        signals = s.on_bar(_bar(100.0, dt=dt + timedelta(minutes=90)))
        assert not any(sig.side == OrderSide.BUY for sig in signals)


# ── Entry tests ───────────────────────────────────────────────────────────────

class TestEntry:

    def test_long_entry_on_upside_breakout(self):
        s = _make_strat()
        dt = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
        # 5 bars at 100, then break above
        for i in range(5):
            s.on_bar(_bar(100.0, dt=dt + timedelta(minutes=30 * i)))
        signals = s.on_bar(_bar(102.0, dt=dt + timedelta(minutes=150)))
        assert any(sig.side == OrderSide.BUY for sig in signals)

    def test_no_short_entry_by_default(self):
        s = _make_strat(allow_short=False)
        dt = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
        for i in range(5):
            s.on_bar(_bar(100.0, dt=dt + timedelta(minutes=30 * i)))
        # Price drops below channel low
        signals = s.on_bar(_bar(98.0, dt=dt + timedelta(minutes=150)))
        assert not any(sig.side == OrderSide.SELL for sig in signals)

    def test_short_entry_when_allowed(self):
        s = _make_strat(allow_short=True)
        dt = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
        for i in range(5):
            s.on_bar(_bar(100.0, dt=dt + timedelta(minutes=30 * i)))
        signals = s.on_bar(_bar(98.0, dt=dt + timedelta(minutes=150)))
        assert any(sig.side == OrderSide.SELL for sig in signals)

    def test_require_close_above_blocks_intrabar_touch(self):
        """When require_close_above=True, a high touching the channel but close below shouldn't trigger."""
        s = _make_strat(require_close_above=True)
        dt = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
        for i in range(5):
            s.on_bar(_bar(100.0, dt=dt + timedelta(minutes=30 * i)))
        # High touches above channel but close is below
        signals = s.on_bar(_bar(99.5, high=102.0, dt=dt + timedelta(minutes=150)))
        assert not any(sig.side == OrderSide.BUY for sig in signals)

    def test_no_double_entry(self):
        s = _make_strat()
        dt = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
        for i in range(5):
            s.on_bar(_bar(100.0, dt=dt + timedelta(minutes=30 * i)))
        # First breakout bar
        s.on_bar(_bar(102.0, dt=dt + timedelta(minutes=150)))
        # Second bar still above channel — should not re-enter
        signals = s.on_bar(_bar(103.0, dt=dt + timedelta(minutes=180)))
        assert not any(sig.side == OrderSide.BUY for sig in signals)


# ── Exit tests ────────────────────────────────────────────────────────────────

class TestExit:

    def _enter(self, strat: BreakoutStrategy, entry_price: float = 102.0) -> datetime:
        dt = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
        for i in range(5):
            strat.on_bar(_bar(100.0, dt=dt + timedelta(minutes=30 * i)))
        strat.on_bar(_bar(entry_price, dt=dt + timedelta(minutes=150)))
        return dt + timedelta(minutes=180)

    def test_take_profit_exit(self):
        s = _make_strat(atr_stop_mult=1.0, atr_tp_mult=2.0)
        next_dt = self._enter(s)
        # ATR ≈ very small on flat bars; TP = entry + atr*2 ≈ just above 102
        # Force a high that clearly exceeds any TP price
        signals = s.on_bar(_bar(102.0, high=200.0, low=101.0, dt=next_dt))
        exits = [sig for sig in signals if sig.side == OrderSide.SELL]
        assert len(exits) == 1
        assert exits[0].signal_context.get("exit_reason") == "take_profit"
        assert exits[0].order_type == OrderType.LIMIT

    def test_stop_loss_exit(self):
        s = _make_strat(atr_stop_mult=1.0, atr_tp_mult=10.0)
        next_dt = self._enter(s)
        # Force a low that clearly goes below any SL price
        signals = s.on_bar(_bar(102.0, high=102.5, low=0.01, dt=next_dt))
        exits = [sig for sig in signals if sig.side == OrderSide.SELL]
        assert len(exits) == 1
        assert exits[0].signal_context.get("exit_reason") == "stop_loss"
        assert exits[0].order_type == OrderType.STOP

    def test_time_exit(self):
        s = _make_strat(max_hold_bars=3, atr_stop_mult=100.0, atr_tp_mult=100.0)
        next_dt = self._enter(s)
        # Hold for max_hold_bars bars without hitting SL or TP
        signals = []
        for i in range(3):
            signals = s.on_bar(_bar(102.0, dt=next_dt + timedelta(minutes=30 * i)))
        exits = [sig for sig in signals if sig.side == OrderSide.SELL]
        assert len(exits) == 1
        assert exits[0].signal_context.get("exit_reason") == "time_exit"


# ── Position sizing ───────────────────────────────────────────────────────────

class TestPositionSizing:

    def test_sizing_scales_with_equity(self):
        """Doubling current_equity should roughly double the position quantity."""
        s1 = _make_strat(position_size_pct=10.0)
        s2 = _make_strat(position_size_pct=10.0)
        s2.current_equity = Decimal("20000")

        dt = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
        sigs1, sigs2 = [], []
        for i in range(5):
            s1.on_bar(_bar(100.0, dt=dt + timedelta(minutes=30 * i)))
            s2.on_bar(_bar(100.0, dt=dt + timedelta(minutes=30 * i)))
        sigs1 = s1.on_bar(_bar(102.0, dt=dt + timedelta(minutes=150)))
        sigs2 = s2.on_bar(_bar(102.0, dt=dt + timedelta(minutes=150)))

        q1 = next((s.quantity for s in sigs1 if s.side == OrderSide.BUY), None)
        q2 = next((s.quantity for s in sigs2 if s.side == OrderSide.BUY), None)
        assert q1 is not None and q2 is not None
        ratio = float(q2) / float(q1)
        assert abs(ratio - 2.0) < 0.1, f"Expected ~2× qty, got {ratio:.3f}"


# ── Volatility filter ─────────────────────────────────────────────────────────

class TestMinAtrPct:

    def test_low_vol_bars_blocked(self):
        s = _make_strat(min_atr_pct=5.0)  # require ATR > 5% of price
        dt = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
        # Flat bars → ATR ≈ 0.1% → blocked
        for i in range(5):
            s.on_bar(_bar(100.0, dt=dt + timedelta(minutes=30 * i)))
        signals = s.on_bar(_bar(102.0, dt=dt + timedelta(minutes=150)))
        assert not any(sig.side == OrderSide.BUY for sig in signals)


# ── Loader ────────────────────────────────────────────────────────────────────

class TestLoaderBreakout:
    def test_breakout_registered(self):
        cls = get_strategy_class("breakout")
        assert cls is BreakoutStrategy
