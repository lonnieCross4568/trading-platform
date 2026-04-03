"""
MLSignalIntraday — ML Signal strategy for intraday timeframes (15M / 30M / 1H).

Extends MLSignalBase with four session-aware features and a multi-layer
entry confirmation gate.  Designed for intraday trading sessions (equity
regular hours or 24-hour crypto).

Additional features (18 total = 14 base + 4 session):
  time_of_day     — fraction of the configured session that has elapsed [0, 1]
  session_return  — return from the session open bar's close to current close
  vwap_dist       — (close - VWAP) / VWAP; negative = below VWAP
  open_range_pos  — close position within the opening-range high-low band

Entry confirmation gate (all three must pass):
  1. L2 Order Book Imbalance (OBI) — requires signed imbalance above threshold
     in the direction of the trade.  Skipped when L2 is unavailable.
  2. Spread check — rejects entry when bid-ask spread exceeds
     ``confirmation_max_spread_bps`` basis points.  Skipped when no book.
  3. Secondary-timeframe trend alignment — requires the secondary bar SMA
     (``confirmation_trend_period`` bars) to be above/below current close
     for long/short entries.  Secondary bars arrive on on_bar() calls whose
     candle.interval matches ``secondary_interval``.

Force-flat before session close:
  ``session_close_buffer_bars`` bars before ``session_end_time``, any open
  position is closed at market to avoid overnight holding.

Session config keys:
  session_start_time   str  "09:30"  HH:MM UTC (or exchange local — use UTC)
  session_end_time     str  "16:00"
  session_close_buffer_bars  int  2    bars before end to start forcing flat
  opening_range_bars   int  3         first N bars define the opening range
  secondary_interval   str  "5m"      interval label for confirmation bars

Confirmation config keys:
  confirmation_obi_threshold    float  0.0   min signed OBI to enter long;
                                             negative of this for short.
                                             0.0 = disabled (any OBI passes).
  confirmation_max_spread_bps   float  0.0   max spread in bps; 0 = disabled.
  confirmation_trend_period     int    10    secondary SMA period.

Minimum training window guard:
  For 5M bars the strategy enforces ``min(training_window, 500)`` so that
  very short windows don't produce degenerate label distributions.  A warning
  is logged when training_window < 200 on a sub-15M interval.
"""
from __future__ import annotations

import logging
from collections import deque
from datetime import datetime, timezone
from typing import Any

from core.models.enums import OrderSide, OrderType
from core.models.events import BarEvent, SignalEvent

from .ml_signal_base import MLSignalBase, _BASE_FEATURE_NAMES, _N_BASE_FEATURES

logger = logging.getLogger(__name__)

# 4 session features appended after the 14-base set
_SESSION_FEATURE_NAMES: list[str] = [
    "time_of_day",      # [0, 1] fraction of session elapsed
    "session_return",   # return from session open close to current close
    "vwap_dist",        # (close - VWAP) / VWAP
    "open_range_pos",   # close position within opening-range band
]

_INTRADAY_FEATURE_NAMES: list[str] = list(_BASE_FEATURE_NAMES) + _SESSION_FEATURE_NAMES
_N_INTRADAY_FEATURES: int = len(_INTRADAY_FEATURE_NAMES)  # 18


def _parse_hhmm(s: str) -> tuple[int, int]:
    """Parse "HH:MM" into (hour, minute).  Raises ValueError on bad format."""
    parts = s.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected HH:MM, got {s!r}")
    return int(parts[0]), int(parts[1])


def _minutes_since_midnight_utc(dt: datetime) -> int:
    """Return minutes elapsed since midnight UTC for a timezone-aware datetime."""
    utc = dt.astimezone(timezone.utc)
    return utc.hour * 60 + utc.minute


class MLSignalIntraday(MLSignalBase):
    """
    ML Signal strategy for intraday timeframes (15M / 30M / 1H).

    Adds four session features, an entry confirmation layer, and a
    force-flat mechanism before session close.
    """

    STRATEGY_TYPE = "ml_signal_intraday"
    DISPLAY_NAME = "ML Signal — Intraday (Gradient Boosting)"

    # ── Feature registry ─────────────────────────────────────────────────

    def _get_feature_names(self) -> list[str]:
        return list(_INTRADAY_FEATURE_NAMES)

    # ── Session state ─────────────────────────────────────────────────────

    def _setup_indicators(self, symbol: str) -> None:
        super()._setup_indicators(symbol)

        # Per-symbol session state — reset each new session
        if not hasattr(self, "_session_open_close"):
            # close price of the first bar in the current session
            self._session_open_close: dict[str, float | None] = {}
            # VWAP: accumulated (typical_price × volume) and volume
            self._vwap_num: dict[str, float] = {}
            self._vwap_den: dict[str, float] = {}
            # Opening-range high/low (first N bars of the session)
            self._or_high: dict[str, float | None] = {}
            self._or_low: dict[str, float | None] = {}
            self._or_bars: dict[str, int] = {}
            # Current session date (UTC date string) to detect new sessions
            self._session_date: dict[str, str] = {}
            # Secondary timeframe bar history for confirmation trend
            self._secondary_bar_history: dict[str, deque[float]] = {}

        self._session_open_close[symbol] = None
        self._vwap_num[symbol] = 0.0
        self._vwap_den[symbol] = 0.0
        self._or_high[symbol] = None
        self._or_low[symbol] = None
        self._or_bars[symbol] = 0
        self._session_date[symbol] = ""
        trend_period = int(self.config.get("confirmation_trend_period", 10))
        self._secondary_bar_history[symbol] = deque(maxlen=trend_period + 5)

    def _reset_session_state(self, symbol: str, bar_close: float) -> None:
        """Reset all session accumulators for a new trading day."""
        self._session_open_close[symbol] = bar_close
        self._vwap_num[symbol] = 0.0
        self._vwap_den[symbol] = 0.0
        self._or_high[symbol] = None
        self._or_low[symbol] = None
        self._or_bars[symbol] = 0

    def _update_session_state(
        self,
        symbol: str,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> None:
        """Accumulate VWAP and opening-range state for the current bar."""
        typical = (high + low + close) / 3.0
        self._vwap_num[symbol] += typical * volume
        self._vwap_den[symbol] += volume

        opening_range_bars = int(self.config.get("opening_range_bars", 3))
        if self._or_bars[symbol] < opening_range_bars:
            cur_high = self._or_high[symbol]
            cur_low = self._or_low[symbol]
            self._or_high[symbol] = high if cur_high is None else max(cur_high, high)
            self._or_low[symbol] = low if cur_low is None else min(cur_low, low)
            self._or_bars[symbol] += 1

    # ── Warm-up and bar routing ───────────────────────────────────────────

    def _update_indicators(self, event: BarEvent) -> None:
        """Accumulate primary and secondary bar histories during warm-up."""
        candle = event.candle
        secondary_interval = self.config.get("secondary_interval", "5m")
        if candle.interval == secondary_interval:
            self._secondary_bar_history[candle.symbol].append(float(candle.close))
        else:
            self._append_bar(candle)

    # ── Bar handler ───────────────────────────────────────────────────────

    def on_bar(self, event: BarEvent) -> list[SignalEvent]:
        candle = event.candle
        sym = candle.symbol
        secondary_interval = self.config.get("secondary_interval", "5m")

        # Route secondary timeframe bars to the confirmation history buffer
        # without generating signals.
        if candle.interval == secondary_interval:
            self._secondary_bar_history[sym].append(float(candle.close))
            return []

        # ── Detect new session ────────────────────────────────────────────
        session_start = self.config.get("session_start_time", "09:30")
        session_end = self.config.get("session_end_time", "16:00")
        ts = event.timestamp

        try:
            start_h, start_m = _parse_hhmm(session_start)
            end_h, end_m = _parse_hhmm(session_end)
        except ValueError:
            start_h, start_m = 9, 30
            end_h, end_m = 16, 0

        utc = ts.astimezone(timezone.utc)
        date_str = utc.strftime("%Y-%m-%d")

        if date_str != self._session_date.get(sym, ""):
            self._session_date[sym] = date_str
            self._reset_session_state(sym, float(candle.close))

        self._update_session_state(
            sym,
            float(candle.high),
            float(candle.low),
            float(candle.close),
            float(candle.volume),
        )

        # ── Force-flat before session close ───────────────────────────────
        close_buffer = int(self.config.get("session_close_buffer_bars", 2))
        session_end_minutes = end_h * 60 + end_m
        current_minutes = _minutes_since_midnight_utc(ts)

        # Estimate bar duration in minutes from the interval string.
        # Fallback to 30 if the interval cannot be parsed.
        bar_minutes = self._parse_interval_minutes(candle.interval)
        bars_until_close = max(0, (session_end_minutes - current_minutes) // bar_minutes)

        if sym in self._open_positions and bars_until_close <= close_buffer:
            pos = self._open_positions[sym]
            pos_side = pos.get("side", OrderSide.BUY)
            exit_side = OrderSide.SELL if pos_side == OrderSide.BUY else OrderSide.BUY
            self._position_bars_held[sym] = 0
            return [self._make_exit_signal(
                symbol=sym,
                quantity=from_pos_qty(pos),
                timestamp=event.timestamp,
                side=exit_side,
                order_type=OrderType.MARKET,
                reason="session_close",
            )]

        # Delegate to base class on_bar for all other logic
        return super().on_bar(event)

    # ── Session features ─────────────────────────────────────────────────

    def _compute_extra_features(
        self,
        symbol: str,
        idx: int,
        closes: list[float],
        highs: list[float],
        lows: list[float],
        volumes: list[float],
    ) -> list[float]:
        """Compute the 4 session features for bar at ``idx``."""
        features: list[float] = []

        # ── 1. time_of_day ────────────────────────────────────────────────
        # We cannot recover the original timestamp from the history buffer, so
        # use the proportion of bars in the current day's slice as a proxy.
        # This is a reasonable approximation for fixed-interval intraday bars.
        session_start = self.config.get("session_start_time", "09:30")
        session_end = self.config.get("session_end_time", "16:00")
        try:
            sh, sm = _parse_hhmm(session_start)
            eh, em = _parse_hhmm(session_end)
        except ValueError:
            sh, sm, eh, em = 9, 30, 16, 0

        session_total_minutes = (eh * 60 + em) - (sh * 60 + sm)
        if session_total_minutes <= 0:
            session_total_minutes = 390  # default: 6.5-hour equity session

        bar_minutes = self._parse_interval_minutes(
            self.config.get("data_granularity", "30m")
        )
        bars_per_session = max(1, session_total_minutes // bar_minutes)

        # Estimate which bar within the session bar idx represents
        bar_in_session = idx % bars_per_session
        features.append(min(bar_in_session / bars_per_session, 1.0))

        # ── 2. session_return ─────────────────────────────────────────────
        session_open_close = self._session_open_close.get(symbol)
        if session_open_close and session_open_close != 0:
            features.append(closes[-1] / session_open_close - 1)
        else:
            features.append(0.0)

        # ── 3. vwap_dist ─────────────────────────────────────────────────
        vwap_den = self._vwap_den.get(symbol, 0.0)
        vwap_num = self._vwap_num.get(symbol, 0.0)
        if vwap_den > 0:
            vwap = vwap_num / vwap_den
            features.append((closes[-1] - vwap) / (vwap + 1e-10))
        else:
            features.append(0.0)

        # ── 4. open_range_pos ─────────────────────────────────────────────
        or_high = self._or_high.get(symbol)
        or_low = self._or_low.get(symbol)
        if or_high is not None and or_low is not None and or_high != or_low:
            features.append((closes[-1] - or_low) / (or_high - or_low + 1e-10))
        else:
            features.append(0.5)

        return features

    # ── Entry confirmation layer ──────────────────────────────────────────

    def _confirm_entry(self, symbol: str, side: OrderSide) -> bool:
        """Gate entry on L2 OBI, spread, and secondary-timeframe trend.

        Any check that is disabled (threshold = 0) or lacks data passes
        transparently so the strategy still generates signals during warm-up
        or when L2 is unavailable.
        """
        # 1. L2 Order Book Imbalance
        obi_threshold = float(self.config.get("confirmation_obi_threshold", 0.0))
        if obi_threshold > 0:
            obi = self._get_obi(symbol)
            if obi is not None:
                if side == OrderSide.BUY and obi < obi_threshold:
                    logger.debug(
                        "%s confirmation: OBI %.3f below long threshold %.3f — blocked",
                        symbol, obi, obi_threshold,
                    )
                    return False
                if side == OrderSide.SELL and obi > -obi_threshold:
                    logger.debug(
                        "%s confirmation: OBI %.3f above short threshold %.3f — blocked",
                        symbol, obi, -obi_threshold,
                    )
                    return False

        # 2. Spread check
        max_spread_bps = float(self.config.get("confirmation_max_spread_bps", 0.0))
        if max_spread_bps > 0:
            book = self._order_books.get(symbol)
            if book is not None and float(book.spread_bps) > max_spread_bps:
                logger.debug(
                    "%s confirmation: spread %.1f bps > max %.1f bps — blocked",
                    symbol, float(book.spread_bps), max_spread_bps,
                )
                return False

        # 3. Secondary-timeframe trend alignment
        trend_period = int(self.config.get("confirmation_trend_period", 10))
        secondary_closes = list(self._secondary_bar_history.get(symbol, []))
        if len(secondary_closes) >= trend_period:
            trend_sma = sum(secondary_closes[-trend_period:]) / trend_period
            last_secondary = secondary_closes[-1]
            if side == OrderSide.BUY and last_secondary < trend_sma:
                logger.debug(
                    "%s confirmation: secondary close %.4f below SMA %.4f — blocked long",
                    symbol, last_secondary, trend_sma,
                )
                return False
            if side == OrderSide.SELL and last_secondary > trend_sma:
                logger.debug(
                    "%s confirmation: secondary close %.4f above SMA %.4f — blocked short",
                    symbol, last_secondary, trend_sma,
                )
                return False

        return True

    # ── Utility ───────────────────────────────────────────────────────────

    @staticmethod
    def _parse_interval_minutes(interval: str) -> int:
        """Convert an interval string to minutes.  Returns 30 on unknown formats."""
        s = interval.strip().lower()
        try:
            if s.endswith("m") and not s.endswith("mo"):
                return int(s[:-1])
            if s.endswith("h"):
                return int(s[:-1]) * 60
            if s.endswith("d") or s in ("1day", "day"):
                return 1440
            # Alpaca-style: "1min", "5min", "30min"
            if s.endswith("min"):
                return int(s[:-3])
            # Alpaca-style: "1hour", "4hour"
            if s.endswith("hour"):
                return int(s[:-4]) * 60
        except (ValueError, IndexError):
            pass
        return 30  # safe default


def from_pos_qty(pos: dict) -> "Decimal":  # noqa: F821
    from decimal import Decimal
    return Decimal(str(pos["quantity"]))
