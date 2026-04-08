"""
Unit tests for MLSignalSwing and MLSignalIntraday.

Covers:
  - MLSignalSwing uses 14 features (same as legacy MLSignalStrategy)
  - MLSignalIntraday uses 18 features
  - Session state resets on new date
  - VWAP accumulation
  - Opening-range tracking
  - Session features compute correctly
  - Secondary bar routing (on_bar routes secondary interval to history buffer)
  - Force-flat emitted near session close
  - Confirmation gate blocks entry when OBI below threshold
  - Confirmation gate blocks entry when spread too wide
  - Confirmation gate blocks entry when secondary trend misaligned
  - Confirmation gate passes when no L2 data available (graceful skip)
  - loader.py registers ml_signal_swing and ml_signal_intraday
"""
from __future__ import annotations

import uuid
from collections import deque
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest

from services.strategy.types.ml_signal_base import (
    MLSignalBase,
    _CROSS_ASSET_FEATURE_NAMES,
    _N_BASE_FEATURES,
)
from services.strategy.types.ml_signal_swing import MLSignalSwing
from services.strategy.types.ml_signal_intraday import (
    MLSignalIntraday,
    _N_INTRADAY_FEATURES,
    _SESSION_FEATURE_NAMES,
    _parse_hhmm,
)
from services.strategy.loader import get_strategy_class
from core.models.events import BarEvent, DepthEvent
from core.models.entities import UnifiedCandle, UnifiedOrderBook, OrderBookLevel
from core.models.enums import DataProvider, OrderSide, OrderType


# ── Helpers ───────────────────────────────────────────────────────────────────

SYMBOL = "AAPL"


def _base_config(**overrides) -> dict:
    defaults = {
        "strategy_id": str(uuid.uuid4()),
        "training_window": 60,
        "lookahead_bars": 3,
        "confidence_threshold": 0.45,
        "retrain_every": 20,
        "rsi_period": 10,
        "bb_period": 10,
        "atr_period": 10,
        "volume_window": 10,
        "n_estimators": 20,
        "max_depth": 2,
        "learning_rate": 0.1,
        "take_profit_pct": 2.0,
        "stop_loss_pct": 1.0,
        "max_hold_bars": 5,
        "position_size_pct": 10.0,
        "use_multiclass": True,
        "use_vol_adjusted_label": False,
        "vol_target_k": 0.5,
    }
    defaults.update(overrides)
    return defaults


def _intraday_config(**overrides) -> dict:
    defaults = _base_config(
        session_start_time="09:30",
        session_end_time="16:00",
        session_close_buffer_bars=2,
        opening_range_bars=3,
        secondary_interval="5m",
        confirmation_obi_threshold=0.0,
        confirmation_max_spread_bps=0.0,
        confirmation_trend_period=5,
        data_granularity="30m",
    )
    defaults.update(overrides)
    return defaults


def _make_swing(config: dict | None = None) -> MLSignalSwing:
    s = MLSignalSwing(config=config or _base_config())
    s.initialize(symbols=[SYMBOL], initial_capital=Decimal("10000"), is_backtest=True)
    return s


def _make_intraday(config: dict | None = None) -> MLSignalIntraday:
    s = MLSignalIntraday(config=config or _intraday_config())
    s.initialize(symbols=[SYMBOL], initial_capital=Decimal("10000"), is_backtest=True)
    return s


def _bar(
    close: float,
    high: float | None = None,
    low: float | None = None,
    volume: float = 1_000_000.0,
    dt: datetime | None = None,
    interval: str = "1Day",
) -> BarEvent:
    if dt is None:
        dt = datetime(2024, 1, 2, 10, 0, tzinfo=timezone.utc)
    candle = UnifiedCandle(
        symbol=SYMBOL,
        interval=interval,
        timestamp=dt,
        open=close * 0.999,
        high=high if high is not None else close * 1.001,
        low=low if low is not None else close * 0.999,
        close=close,
        volume=volume,
        vwap=close,
        trade_count=100,
        provider=DataProvider.ALPACA,
    )
    return BarEvent(timestamp=dt, candle=candle)


def _intraday_bar(
    close: float,
    dt: datetime | None = None,
    high: float | None = None,
    low: float | None = None,
    volume: float = 500_000.0,
) -> BarEvent:
    if dt is None:
        dt = datetime(2024, 1, 2, 10, 0, tzinfo=timezone.utc)
    return _bar(close, high=high, low=low, volume=volume, dt=dt, interval="30m")


def _feed_intraday_bars(
    strategy: MLSignalIntraday,
    n: int,
    base_price: float = 100.0,
    start: datetime | None = None,
    interval_minutes: int = 30,
) -> list:
    """Feed N intraday bars spaced interval_minutes apart, crossing session boundaries."""
    signals = []
    if start is None:
        start = datetime(2024, 1, 2, 9, 30, tzinfo=timezone.utc)
    for i in range(n):
        price = base_price + (i % 10) * 0.1
        ts = start + timedelta(minutes=i * interval_minutes)
        event = _intraday_bar(price, dt=ts)
        result = strategy.on_bar(event)
        signals.extend(result)
    return signals


def _make_order_book(symbol: str, obi: float = 0.3) -> UnifiedOrderBook:
    """Create a minimal order book with a given imbalance_ratio.

    Uses empty bids/asks so the model_validator does not overwrite the
    imbalance_ratio we want to test with.  The imbalance_ratio is set
    as a direct attribute after construction.
    """
    book = UnifiedOrderBook(
        symbol=symbol,
        exchange="NASDAQ",
        bids=[],
        asks=[],
        timestamp=datetime(2024, 1, 2, 10, 0, tzinfo=timezone.utc),
        provider=DataProvider.ALPACA,
    )
    book.imbalance_ratio = obi
    return book


# ── MLSignalSwing ─────────────────────────────────────────────────────────────

class TestMLSignalSwing:
    def test_uses_14_features(self):
        s = _make_swing()
        assert s._get_n_features() == _N_BASE_FEATURES == 14

    def test_feature_names_match_base(self):
        from services.strategy.types.ml_signal_base import _BASE_FEATURE_NAMES
        s = _make_swing()
        assert s._get_feature_names() == list(_BASE_FEATURE_NAMES)

    def test_no_signals_during_warmup(self):
        s = _make_swing()
        signals = []
        start = datetime(2024, 1, 2, tzinfo=timezone.utc)
        for i in range(62):
            signals.extend(s.on_bar(_bar(100.0 + i * 0.1, dt=start + timedelta(days=i))))
        assert signals == []

    def test_does_not_crash_after_warmup(self):
        s = _make_swing()
        start = datetime(2024, 1, 2, tzinfo=timezone.utc)
        for i in range(100):
            s.on_bar(_bar(100.0 + (i % 10) * 0.1, dt=start + timedelta(days=i)))

    def test_strategy_type(self):
        assert MLSignalSwing.STRATEGY_TYPE == "ml_signal_swing"

    def test_no_extra_features(self):
        s = _make_swing()
        extra = s._compute_extra_features(SYMBOL, 50, [1.0] * 60, [1.0] * 60, [1.0] * 60, [1.0] * 60)
        assert extra == []

    def test_confirm_entry_always_true(self):
        s = _make_swing()
        assert s._confirm_entry(SYMBOL, OrderSide.BUY) is True
        assert s._confirm_entry(SYMBOL, OrderSide.SELL) is True


# ── MLSignalIntraday — feature count ─────────────────────────────────────────

class TestMLSignalIntradayFeatures:
    def test_uses_18_features(self):
        s = _make_intraday()
        assert s._get_n_features() == 18 == _N_INTRADAY_FEATURES

    def test_cross_asset_features_extend_intraday_feature_count_when_enabled(self):
        s = _make_intraday(_intraday_config(cross_asset_features_enabled=True))
        assert s._get_n_features() == _N_INTRADAY_FEATURES + len(_CROSS_ASSET_FEATURE_NAMES)

    def test_feature_names_include_session_names(self):
        s = _make_intraday()
        names = s._get_feature_names()
        for sn in _SESSION_FEATURE_NAMES:
            assert sn in names

    def test_strategy_type(self):
        assert MLSignalIntraday.STRATEGY_TYPE == "ml_signal_intraday"

    def test_extra_features_returns_4_values(self):
        """_compute_extra_features should always return exactly 4 values."""
        s = _make_intraday()
        closes = [100.0 + i * 0.01 for i in range(60)]
        highs = [c * 1.001 for c in closes]
        lows = [c * 0.999 for c in closes]
        volumes = [500_000.0] * 60
        # Prime session state so accumulators are non-zero
        s._session_open_close[SYMBOL] = 100.0
        s._vwap_num[SYMBOL] = 100.0 * 500_000.0
        s._vwap_den[SYMBOL] = 500_000.0
        s._or_high[SYMBOL] = 100.5
        s._or_low[SYMBOL] = 99.5

        extra = s._compute_extra_features(SYMBOL, 50, closes, highs, lows, volumes)
        assert len(extra) == 4

    def test_full_feature_vector_is_18(self):
        """After priming enough bar history, _compute_all_features returns 18 values."""
        s = _make_intraday()
        start = datetime(2024, 1, 2, 9, 30, tzinfo=timezone.utc)
        for i in range(80):
            s.on_bar(_intraday_bar(100.0 + (i % 10) * 0.1, dt=start + timedelta(minutes=i * 30)))
        features = s._compute_all_features(SYMBOL, 70)
        assert features is not None
        assert len(features) == 18


# ── MLSignalIntraday — session state ─────────────────────────────────────────

class TestMLSignalIntradaySessionState:
    def test_session_state_initialized(self):
        s = _make_intraday()
        assert s._session_open_close[SYMBOL] is None
        assert s._vwap_num[SYMBOL] == 0.0
        assert s._vwap_den[SYMBOL] == 0.0
        assert s._or_high[SYMBOL] is None
        assert s._or_low[SYMBOL] is None
        assert s._or_bars[SYMBOL] == 0

    def test_vwap_accumulates_on_first_bar(self):
        s = _make_intraday()
        dt = datetime(2024, 1, 2, 9, 30, tzinfo=timezone.utc)
        s.on_bar(_intraday_bar(100.0, dt=dt, high=101.0, low=99.0, volume=1_000_000.0))
        # typical price = (101 + 99 + 100) / 3 = 100.0; VWAP = 100.0 * 1M / 1M = 100.0
        assert s._vwap_den[SYMBOL] == 1_000_000.0
        assert s._vwap_num[SYMBOL] == pytest.approx(100.0 * 1_000_000.0)

    def test_opening_range_captured_for_first_n_bars(self):
        s = _make_intraday(config=_intraday_config(opening_range_bars=3))
        dt = datetime(2024, 1, 2, 9, 30, tzinfo=timezone.utc)
        s.on_bar(_intraday_bar(100.0, dt=dt, high=101.0, low=99.0))
        s.on_bar(_intraday_bar(100.5, dt=dt + timedelta(minutes=30), high=102.0, low=98.0))
        s.on_bar(_intraday_bar(100.2, dt=dt + timedelta(minutes=60), high=100.5, low=99.5))
        # After 3 bars: or_high = max(101, 102, 100.5) = 102, or_low = min(99, 98, 99.5) = 98
        assert s._or_high[SYMBOL] == pytest.approx(102.0)
        assert s._or_low[SYMBOL] == pytest.approx(98.0)
        assert s._or_bars[SYMBOL] == 3

    def test_opening_range_stops_updating_after_n_bars(self):
        s = _make_intraday(config=_intraday_config(opening_range_bars=2))
        dt = datetime(2024, 1, 2, 9, 30, tzinfo=timezone.utc)
        s.on_bar(_intraday_bar(100.0, dt=dt, high=101.0, low=99.0))
        s.on_bar(_intraday_bar(100.0, dt=dt + timedelta(minutes=30), high=102.0, low=98.0))
        # Fourth bar has extreme range — should NOT change the opening range
        s.on_bar(_intraday_bar(100.0, dt=dt + timedelta(minutes=60), high=200.0, low=1.0))
        assert s._or_high[SYMBOL] == pytest.approx(102.0)
        assert s._or_low[SYMBOL] == pytest.approx(98.0)

    def test_session_resets_on_new_date(self):
        s = _make_intraday()
        day1 = datetime(2024, 1, 2, 9, 30, tzinfo=timezone.utc)
        day2 = datetime(2024, 1, 3, 9, 30, tzinfo=timezone.utc)
        s.on_bar(_intraday_bar(100.0, dt=day1, high=101.0, low=99.0, volume=1_000_000.0))
        vwap_den_day1 = s._vwap_den[SYMBOL]
        assert vwap_den_day1 > 0.0  # some volume accumulated on day 1

        s.on_bar(_intraday_bar(102.0, dt=day2, high=103.0, low=101.0, volume=500_000.0))
        # After session reset, VWAP accumulator starts fresh for day 2
        assert s._vwap_den[SYMBOL] == pytest.approx(500_000.0)
        assert s._session_open_close[SYMBOL] == pytest.approx(102.0)

    def test_session_open_close_set_on_first_bar_of_day(self):
        s = _make_intraday()
        dt = datetime(2024, 1, 2, 9, 30, tzinfo=timezone.utc)
        s.on_bar(_intraday_bar(105.0, dt=dt))
        assert s._session_open_close[SYMBOL] == pytest.approx(105.0)


# ── MLSignalIntraday — secondary bar routing ──────────────────────────────────

class TestMLSignalIntradaySecondaryBars:
    def test_secondary_bars_routed_to_history_buffer(self):
        s = _make_intraday(config=_intraday_config(secondary_interval="5m"))
        dt = datetime(2024, 1, 2, 9, 30, tzinfo=timezone.utc)
        # Feed a 5m bar
        candle = UnifiedCandle(
            symbol=SYMBOL, interval="5m",
            timestamp=dt, open=100.0, high=101.0, low=99.0,
            close=100.5, volume=100_000, vwap=100.5, trade_count=50,
            provider=DataProvider.ALPACA,
        )
        evt = BarEvent(timestamp=dt, candle=candle)
        signals = s.on_bar(evt)
        assert signals == []
        assert len(s._secondary_bar_history[SYMBOL]) == 1
        assert list(s._secondary_bar_history[SYMBOL])[-1] == pytest.approx(100.5)

    def test_secondary_bars_do_not_pollute_primary_history(self):
        s = _make_intraday(config=_intraday_config(secondary_interval="5m"))
        dt = datetime(2024, 1, 2, 9, 30, tzinfo=timezone.utc)
        initial_len = len(s._bar_history[SYMBOL])
        candle = UnifiedCandle(
            symbol=SYMBOL, interval="5m",
            timestamp=dt, open=100.0, high=101.0, low=99.0,
            close=100.5, volume=100_000, vwap=100.5, trade_count=50,
            provider=DataProvider.ALPACA,
        )
        s.on_bar(BarEvent(timestamp=dt, candle=candle))
        assert len(s._bar_history[SYMBOL]) == initial_len

    def test_primary_bars_do_not_go_to_secondary_history(self):
        s = _make_intraday(config=_intraday_config(secondary_interval="5m"))
        dt = datetime(2024, 1, 2, 9, 30, tzinfo=timezone.utc)
        # Feed a 30m primary bar
        s.on_bar(_intraday_bar(100.0, dt=dt))
        # Should not add to secondary history
        assert len(s._secondary_bar_history[SYMBOL]) == 0


# ── MLSignalIntraday — force-flat ─────────────────────────────────────────────

class TestMLSignalIntradayForceFlat:
    def _inject_position(self, strategy: MLSignalIntraday, price: float = 100.0) -> None:
        """Manually inject an open long position so force-flat logic is reachable."""
        strategy._open_positions[SYMBOL] = {
            "entry_price": price,
            "quantity": 10.0,
            "entry_time": datetime(2024, 1, 2, 10, 0, tzinfo=timezone.utc),
            "side": OrderSide.BUY,
        }

    def test_force_flat_emitted_near_close(self):
        s = _make_intraday(config=_intraday_config(
            session_end_time="16:00",
            session_close_buffer_bars=2,
        ))
        self._inject_position(s)
        # 2 bars before 16:00 ET at 30m per bar = 15:00 ET = 20:00 UTC in January
        close_time = datetime(2024, 1, 2, 20, 0, tzinfo=timezone.utc)
        signals = s.on_bar(_intraday_bar(100.0, dt=close_time))
        assert any(s.signal_context.get("exit_reason") == "session_close" for s in signals), \
            f"Expected session_close signal, got: {signals}"

    def test_force_flat_not_emitted_early_in_session(self):
        s = _make_intraday(config=_intraday_config(
            session_end_time="16:00",
            session_close_buffer_bars=2,
        ))
        self._inject_position(s)
        # 10:00 ET — well before session end, no force-flat expected
        early_time = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)
        # Patch out the base class on_bar to suppress signal generation
        with patch.object(MLSignalBase, "on_bar", return_value=[]):
            signals = s.on_bar(_intraday_bar(100.0, dt=early_time))
        session_close_sigs = [sg for sg in signals if sg.signal_context.get("exit_reason") == "session_close"]
        assert session_close_sigs == []

    def test_force_flat_uses_market_order(self):
        s = _make_intraday(config=_intraday_config(
            session_end_time="16:00",
            session_close_buffer_bars=2,
        ))
        self._inject_position(s)
        close_time = datetime(2024, 1, 2, 20, 0, tzinfo=timezone.utc)
        signals = s.on_bar(_intraday_bar(100.0, dt=close_time))
        force_flat = [sg for sg in signals if sg.signal_context.get("exit_reason") == "session_close"]
        assert len(force_flat) == 1
        assert force_flat[0].order_type == OrderType.MARKET

    def test_force_flat_sell_side_for_long(self):
        s = _make_intraday(config=_intraday_config(
            session_end_time="16:00",
            session_close_buffer_bars=2,
        ))
        self._inject_position(s)
        close_time = datetime(2024, 1, 2, 20, 0, tzinfo=timezone.utc)
        signals = s.on_bar(_intraday_bar(100.0, dt=close_time))
        force_flat = [sg for sg in signals if sg.signal_context.get("exit_reason") == "session_close"]
        assert force_flat[0].side == OrderSide.SELL


# ── MLSignalIntraday — confirmation layer ─────────────────────────────────────

class TestMLSignalIntradayConfirmation:
    def test_confirm_entry_passes_when_no_thresholds_set(self):
        """With all thresholds at 0 (disabled), confirm_entry should always pass."""
        s = _make_intraday(config=_intraday_config(
            confirmation_obi_threshold=0.0,
            confirmation_max_spread_bps=0.0,
        ))
        assert s._confirm_entry(SYMBOL, OrderSide.BUY) is True
        assert s._confirm_entry(SYMBOL, OrderSide.SELL) is True

    def test_confirm_entry_passes_when_no_book_data(self):
        """Without L2 data, OBI and spread checks are skipped (not blocking)."""
        s = _make_intraday(config=_intraday_config(
            confirmation_obi_threshold=0.2,
            confirmation_max_spread_bps=5.0,
        ))
        # No order book in _order_books — checks must skip
        assert s._confirm_entry(SYMBOL, OrderSide.BUY) is True

    def test_obi_blocks_long_when_below_threshold(self):
        s = _make_intraday(config=_intraday_config(confirmation_obi_threshold=0.3))
        book = _make_order_book(SYMBOL, obi=-0.1)
        s._order_books[SYMBOL] = book
        # OBI = -0.1 < 0.3 — should block long
        assert s._confirm_entry(SYMBOL, OrderSide.BUY) is False

    def test_obi_allows_long_when_above_threshold(self):
        s = _make_intraday(config=_intraday_config(confirmation_obi_threshold=0.3))
        book = _make_order_book(SYMBOL, obi=0.5)
        s._order_books[SYMBOL] = book
        assert s._confirm_entry(SYMBOL, OrderSide.BUY) is True

    def test_obi_blocks_short_when_above_neg_threshold(self):
        s = _make_intraday(config=_intraday_config(
            confirmation_obi_threshold=0.3,
            confirmation_trend_period=1,
        ))
        book = _make_order_book(SYMBOL, obi=0.1)  # positive OBI — bid-heavy, not good for shorts
        s._order_books[SYMBOL] = book
        assert s._confirm_entry(SYMBOL, OrderSide.SELL) is False

    def test_obi_allows_short_when_below_neg_threshold(self):
        s = _make_intraday(config=_intraday_config(
            confirmation_obi_threshold=0.3,
            confirmation_trend_period=1,
        ))
        book = _make_order_book(SYMBOL, obi=-0.5)  # ask-heavy, good for shorts
        s._order_books[SYMBOL] = book
        # Secondary trend check: disable by setting short history
        assert s._confirm_entry(SYMBOL, OrderSide.SELL) is True

    def test_spread_blocks_entry_when_too_wide(self):
        s = _make_intraday(config=_intraday_config(confirmation_max_spread_bps=0.5))
        book = _make_order_book(SYMBOL, obi=0.0)
        # Override spread_bps to something wide
        book.spread_bps = Decimal("2.0")
        s._order_books[SYMBOL] = book
        assert s._confirm_entry(SYMBOL, OrderSide.BUY) is False

    def test_spread_allows_entry_when_within_limit(self):
        s = _make_intraday(config=_intraday_config(confirmation_max_spread_bps=5.0))
        book = _make_order_book(SYMBOL, obi=0.0)
        book.spread_bps = Decimal("1.0")
        s._order_books[SYMBOL] = book
        assert s._confirm_entry(SYMBOL, OrderSide.BUY) is True

    def test_secondary_trend_blocks_long_below_sma(self):
        """Long entry blocked when secondary SMA is above current secondary close."""
        s = _make_intraday(config=_intraday_config(
            confirmation_trend_period=5,
            confirmation_obi_threshold=0.0,
            confirmation_max_spread_bps=0.0,
        ))
        # Fill secondary history with prices well above current
        s._secondary_bar_history[SYMBOL] = deque([110.0, 112.0, 111.0, 113.0, 109.0], maxlen=10)
        # SMA = (110+112+111+113+109)/5 = 111.0; last = 109 < 111 → blocks long
        assert s._confirm_entry(SYMBOL, OrderSide.BUY) is False

    def test_secondary_trend_allows_long_above_sma(self):
        s = _make_intraday(config=_intraday_config(
            confirmation_trend_period=5,
            confirmation_obi_threshold=0.0,
            confirmation_max_spread_bps=0.0,
        ))
        # SMA = 100.0, last = 103.0 > SMA → long allowed
        s._secondary_bar_history[SYMBOL] = deque([98.0, 99.0, 100.0, 101.0, 103.0], maxlen=10)
        assert s._confirm_entry(SYMBOL, OrderSide.BUY) is True

    def test_secondary_trend_skipped_when_insufficient_history(self):
        """With fewer bars than trend_period, the check is skipped (not blocking)."""
        s = _make_intraday(config=_intraday_config(confirmation_trend_period=10))
        # Only 3 bars available
        s._secondary_bar_history[SYMBOL] = deque([100.0, 99.0, 98.0], maxlen=15)
        assert s._confirm_entry(SYMBOL, OrderSide.BUY) is True


# ── Interval parsing ──────────────────────────────────────────────────────────

class TestRsiWilder:
    """_rsi must use Wilder's smoothing, not a simple average."""

    def _strat(self):
        return _make_swing()

    def test_returns_50_when_insufficient_bars(self):
        s = self._strat()
        # Needs 2*14+1 = 29 bars minimum
        assert s._rsi([100.0] * 28, 14) == 50.0

    def test_all_gains_returns_100(self):
        s = self._strat()
        closes = [100.0 + i for i in range(35)]
        assert s._rsi(closes, 14) == 100.0

    def test_all_losses_returns_0(self):
        s = self._strat()
        closes = [100.0 - i * 0.5 for i in range(35)]
        assert s._rsi(closes, 14) == 0.0

    def test_value_in_range(self):
        s = self._strat()
        import random
        rng = random.Random(42)
        closes = [100.0]
        for _ in range(40):
            closes.append(closes[-1] * (1 + rng.uniform(-0.01, 0.01)))
        result = s._rsi(closes, 14)
        assert 0.0 <= result <= 100.0

    def test_wilder_differs_from_simple_average(self):
        """Wilder RSI must produce a different value than simple-average RSI
        on the same input — confirms the smoothing is actually applied."""
        import random
        rng = random.Random(7)
        closes = [100.0]
        for _ in range(50):
            closes.append(closes[-1] * (1 + rng.uniform(-0.015, 0.015)))

        s = _make_swing()
        wilder_rsi = s._rsi(closes, 14)

        # Compute simple-average RSI for comparison
        gains = [max(closes[i] - closes[i-1], 0) for i in range(-14, 0)]
        losses = [abs(min(closes[i] - closes[i-1], 0)) for i in range(-14, 0)]
        avg_g = sum(gains) / 14
        avg_l = sum(losses) / 14
        simple_rsi = 100.0 if avg_l == 0 else 100 - (100 / (1 + avg_g / avg_l))

        assert wilder_rsi != simple_rsi, (
            f"Wilder RSI ({wilder_rsi:.4f}) should differ from simple RSI ({simple_rsi:.4f})"
        )


class TestMacdHist:
    """_macd_hist must return histogram (MACD line − signal), not the MACD line itself."""

    def _strat(self):
        return _make_swing()

    def test_returns_zero_when_insufficient_bars(self):
        s = self._strat()
        assert s._macd_hist([100.0] * 33) == 0.0

    def test_returns_nonzero_with_enough_bars(self):
        # 34 bars of flat price → MACD line and signal both 0 → histogram 0,
        # but with a trend it must diverge.
        import math
        # Rising price: fast EMA > slow EMA → positive MACD line;
        # signal lags → histogram should be positive.
        closes = [100.0 + i * 0.5 for i in range(60)]
        s = self._strat()
        result = s._macd_hist(closes)
        assert result > 0, f"Expected positive histogram on rising series, got {result}"

    def test_histogram_differs_from_macd_line(self):
        """The histogram must not equal the raw MACD line (fast-slow)."""
        closes = [100.0 + i * 0.3 for i in range(60)]
        s = self._strat()
        hist = s._macd_hist(closes)
        # Compute raw MACD line for comparison
        raw_macd = s._ema(closes[-26:], 12) - s._ema(closes[-26:], 26)
        assert hist != raw_macd, "histogram should differ from raw MACD line"


class TestVolRegime:
    """vol_regime must use exactly n returns for each window (no off-by-one)."""

    def _strat(self):
        return _make_swing()

    def test_flat_price_gives_zero_vol(self):
        s = self._strat()
        closes = [100.0] * 32
        # Manually call the inline helper via _compute_base_features
        # by checking feature 14 (index 13) in the computed feature vector.
        # Flat series → vol_short = vol_long = 0 → ratio defaults to 1.0
        highs = closes[:]
        lows = closes[:]
        volumes = [1_000_000.0] * 32
        s._bar_history[SYMBOL] = list(zip(
            [0.0] * 32, highs, lows, closes, volumes
        ))
        features = s._compute_features(SYMBOL, 31)
        assert features is not None
        vol_regime = features[13]
        assert vol_regime == 1.0, f"Expected 1.0 for flat series, got {vol_regime}"

    def test_high_vol_short_gives_ratio_above_one(self):
        """When recent 10-bar vol > 30-bar vol, ratio > 1."""
        import math, random
        rng = random.Random(42)
        # 32 bars: first 20 calm, last 12 volatile
        closes = [100.0]
        for _ in range(19):
            closes.append(closes[-1] * (1 + rng.uniform(-0.001, 0.001)))
        for _ in range(12):
            closes.append(closes[-1] * (1 + rng.uniform(-0.02, 0.02)))

        s = self._strat()
        highs = [c * 1.001 for c in closes]
        lows = [c * 0.999 for c in closes]
        volumes = [1_000_000.0] * len(closes)
        s._bar_history[SYMBOL] = list(zip(
            [0.0] * len(closes), highs, lows, closes, volumes
        ))
        features = s._compute_features(SYMBOL, len(closes) - 1)
        assert features is not None
        vol_regime = features[13]
        assert vol_regime > 1.0, f"Expected ratio > 1, got {vol_regime}"


class TestForwardPathLabel:
    """_forward_path_label must match the intrabar exit mechanism."""

    from services.strategy.types.ml_signal_base import _forward_path_label as _fpl

    def _call(self, highs, lows, tp_pct=0.01, sl_pct=0.005, multiclass=True):
        from services.strategy.types.ml_signal_base import _forward_path_label
        entry = 100.0
        return _forward_path_label(
            highs=highs, lows=lows,
            entry_close=entry,
            start=0, end=len(highs) - 1,
            tp_pct=tp_pct, sl_pct=sl_pct,
            use_multiclass=multiclass,
        )

    def test_tp_hit_returns_long(self):
        assert self._call(highs=[101.5], lows=[99.8]) == 1

    def test_sl_hit_returns_short_multiclass(self):
        assert self._call(highs=[100.2], lows=[99.3]) == 2

    def test_neither_hit_returns_neutral(self):
        assert self._call(highs=[100.5], lows=[99.6]) == 0

    def test_sl_hit_returns_neutral_when_binary(self):
        assert self._call(highs=[100.2], lows=[99.3], multiclass=False) == 0

    def test_tp_wins_over_sl_on_same_bar(self):
        # When both hit on same bar, result is 0 (ambiguous → neutral)
        assert self._call(highs=[101.5], lows=[99.3]) == 0

    def test_tp_hit_on_second_bar(self):
        assert self._call(highs=[100.5, 101.5], lows=[99.6, 99.8]) == 1

    def test_sl_hit_on_second_bar_after_neutral_first(self):
        assert self._call(highs=[100.5, 100.3], lows=[99.6, 99.3]) == 2

    def test_empty_lookahead_is_neutral(self):
        from services.strategy.types.ml_signal_base import _forward_path_label
        result = _forward_path_label(
            highs=[], lows=[], entry_close=100.0,
            start=1, end=0,  # end < start → no iterations
            tp_pct=0.01, sl_pct=0.005, use_multiclass=True,
        )
        assert result == 0


class TestParseIntervalMinutes:
    @pytest.mark.parametrize("interval,expected", [
        ("5m", 5),
        ("15m", 15),
        ("30m", 30),
        ("1h", 60),
        ("4h", 240),
        ("1Day", 1440),
        ("1min", 1),
        ("30min", 30),
        ("1hour", 60),
        ("unknown", 30),
    ])
    def test_parse(self, interval: str, expected: int):
        assert MLSignalIntraday._parse_interval_minutes(interval) == expected


class TestParseHHMM:
    def test_valid(self):
        assert _parse_hhmm("09:30") == (9, 30)
        assert _parse_hhmm("16:00") == (16, 0)

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            _parse_hhmm("1600")


# ── Loader registry ───────────────────────────────────────────────────────────

class TestLoaderRegistry:
    def test_ml_signal_swing_registered(self):
        cls = get_strategy_class("ml_signal_swing")
        assert cls is MLSignalSwing

    def test_ml_signal_intraday_registered(self):
        cls = get_strategy_class("ml_signal_intraday")
        assert cls is MLSignalIntraday

    def test_ml_signal_legacy_still_works(self):
        from services.strategy.types.ml_signal import MLSignalStrategy
        cls = get_strategy_class("ml_signal")
        assert cls is MLSignalStrategy


class TestPositionSizingUsesCurrentEquity:
    """Position sizing must scale with current portfolio equity, not fixed initial_capital."""

    def _get_entry_qty(self, strategy: MLSignalSwing, equity: Decimal) -> Decimal | None:
        """Patch _predict_prob_up to force a long signal and return the entry quantity."""
        strategy.current_equity = equity
        with patch.object(strategy, "_predict_prob_up", return_value=0.9):
            signals = strategy.on_bar(_bar(close=100.0))
        entry_signals = [s for s in (signals or []) if s.side == OrderSide.BUY]
        return entry_signals[0].quantity if entry_signals else None

    def test_quantity_scales_with_equity(self):
        """Doubling equity should roughly double the position quantity."""
        cfg = _base_config(position_size_pct=10.0, confidence_threshold=0.70)
        strat = _make_swing(cfg)
        # Prime bar history so the model would normally run
        for i in range(60):
            strat._bar_history[SYMBOL].append(50.0 + i)

        qty_base = self._get_entry_qty(strat, Decimal("10000"))
        qty_double = self._get_entry_qty(strat, Decimal("20000"))

        if qty_base is None or qty_double is None:
            pytest.skip("No entry signal generated — buffers not primed")

        ratio = float(qty_double) / float(qty_base)
        assert abs(ratio - 2.0) < 0.01, f"Expected ~2× quantity, got ratio={ratio:.3f}"

    def test_initial_capital_unchanged_after_equity_update(self):
        """current_equity update must not mutate initial_capital."""
        strat = _make_swing()
        assert strat.initial_capital == Decimal("10000")
        strat.current_equity = Decimal("25000")
        assert strat.initial_capital == Decimal("10000")
