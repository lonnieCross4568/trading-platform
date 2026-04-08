"""
Donchian Channel Breakout Strategy.

Entry: close breaks above the N-bar high (long) or below the N-bar low (short).
Stop:  ATR-based stop placed below/above the breakout bar.
TP:    Fixed ATR multiple above/below entry.
Exit:  TP hit, SL hit, or time exit (max_hold_bars).

Parameters (all configurable from UI / optimizer):
  breakout_period    (int)   : Lookback bars for channel high/low. Default: 20
  atr_period         (int)   : ATR period for stop sizing. Default: 14
  atr_stop_mult      (float) : Stop = entry ± ATR × multiplier. Default: 1.5
  atr_tp_mult        (float) : TP = entry ± ATR × multiplier. Default: 3.0
  max_hold_bars      (int)   : Force-exit after N bars. Default: 40
  allow_short        (bool)  : Enable short entries. Default: False
  position_size_pct  (float) : % of equity per trade. Default: 5.0
  min_atr_pct        (float) : Minimum ATR/price % to filter low-vol bars. Default: 0.0
  require_close_above (bool) : Require candle *close* above high, not just touch. Default: True
"""
from __future__ import annotations

from collections import deque
from decimal import Decimal
from typing import Any

from ..base import BaseStrategy
from core.models.events import BarEvent, SignalEvent
from core.models.enums import OrderSide, OrderType


class BreakoutStrategy(BaseStrategy):
    """
    Strategy type: breakout
    Donchian channel breakout with ATR-based stops and take-profit.
    """

    STRATEGY_TYPE = "breakout"
    DISPLAY_NAME = "Donchian Channel Breakout"

    # ── Initialization ────────────────────────────────────────────────────

    def _setup_indicators(self, symbol: str) -> None:
        if not hasattr(self, "_highs"):
            self._highs: dict[str, deque[float]] = {}
            self._lows: dict[str, deque[float]] = {}
            self._closes: dict[str, deque[float]] = {}
            self._atr_highs: dict[str, deque[float]] = {}
            self._atr_lows: dict[str, deque[float]] = {}
            self._atr_closes: dict[str, deque[float]] = {}
            # Separate metadata dict — never used to gate entries.
            # Entry/exit gating uses base class _open_positions (fill-driven).
            self._pos_meta: dict[str, dict] = {}

        period = int(self.config.get("breakout_period", 20))
        atr_period = int(self.config.get("atr_period", 14))
        buf = max(period, atr_period) + 5

        self._highs[symbol] = deque(maxlen=buf)
        self._lows[symbol] = deque(maxlen=buf)
        self._closes[symbol] = deque(maxlen=buf)
        self._atr_highs[symbol] = deque(maxlen=atr_period + 2)
        self._atr_lows[symbol] = deque(maxlen=atr_period + 2)
        self._atr_closes[symbol] = deque(maxlen=atr_period + 2)

    def _update_indicators(self, event: BarEvent) -> None:
        self._push_bar(event.candle)

    def _push_bar(self, candle: Any) -> None:
        sym = candle.symbol
        if sym not in self._highs:
            return
        self._record_entry_filter_bar(candle)
        self._highs[sym].append(float(candle.high))
        self._lows[sym].append(float(candle.low))
        self._closes[sym].append(float(candle.close))
        self._atr_highs[sym].append(float(candle.high))
        self._atr_lows[sym].append(float(candle.low))
        self._atr_closes[sym].append(float(candle.close))

    # ── ATR ───────────────────────────────────────────────────────────────

    def _atr(self, symbol: str) -> float:
        period = int(self.config.get("atr_period", 14))
        highs = list(self._atr_highs[symbol])
        lows = list(self._atr_lows[symbol])
        closes = list(self._atr_closes[symbol])
        if len(closes) < period + 1:
            return 0.0
        trs = [
            max(highs[i] - lows[i],
                abs(highs[i] - closes[i - 1]),
                abs(lows[i] - closes[i - 1]))
            for i in range(-period, 0)
        ]
        return sum(trs) / period

    # ── Channel ───────────────────────────────────────────────────────────

    def _channel(self, symbol: str) -> tuple[float, float] | None:
        """Return (channel_high, channel_low) over breakout_period bars,
        excluding the most recent bar (to avoid look-ahead)."""
        period = int(self.config.get("breakout_period", 20))
        highs = list(self._highs[symbol])
        lows = list(self._lows[symbol])
        # Need period + 1 bars: last bar is current, prior period bars are the channel
        if len(highs) < period + 1:
            return None
        channel_highs = highs[-(period + 1):-1]
        channel_lows = lows[-(period + 1):-1]
        return max(channel_highs), min(channel_lows)

    # ── Main bar handler ──────────────────────────────────────────────────

    def on_bar(self, event: BarEvent) -> list[SignalEvent]:
        self._push_bar(event.candle)
        candle = event.candle
        sym = candle.symbol
        signals: list[SignalEvent] = []

        close = float(candle.close)
        bar_high = float(candle.high)
        bar_low = float(candle.low)

        atr = self._atr(sym)
        channel = self._channel(sym)
        if channel is None or atr == 0.0:
            return []

        channel_high, channel_low = channel

        atr_stop_mult = float(self.config.get("atr_stop_mult", 1.5))
        atr_tp_mult = float(self.config.get("atr_tp_mult", 3.0))
        max_hold = int(self.config.get("max_hold_bars", 40))
        allow_short = bool(self.config.get("allow_short", False))
        require_close_above = bool(self.config.get("require_close_above", True))
        min_atr_pct = float(self.config.get("min_atr_pct", 0.0))
        position_size_pct = float(self.config.get("position_size_pct", 5.0)) / 100

        # ── Exit logic ────────────────────────────────────────────────────
        # Gate on base-class _open_positions which is updated via on_fill callbacks.
        # This avoids the race condition where manually deleting the position
        # before the fill arrives causes immediate re-entry.
        if sym in self._open_positions:
            meta = self._pos_meta.get(sym, {})
            meta["bars_held"] = meta.get("bars_held", 0) + 1
            self._pos_meta[sym] = meta

            position = self._open_positions[sym]
            pos_side = position.get("side", OrderSide.BUY)
            managed_scale_out = bool(position.get("scale_out_enabled"))

            if managed_scale_out and not self.is_backtest:
                managed_signals = self._check_managed_protection_exits(sym, candle, event.timestamp)
                if managed_signals:
                    return managed_signals

            # Use TP/SL prices frozen at entry time (stored in meta).
            # If not available (legacy), fall back to computing from current ATR.
            tp_price = meta.get("tp_price", float("inf") if pos_side == OrderSide.BUY else 0.0)
            sl_price = meta.get("sl_price", 0.0 if pos_side == OrderSide.BUY else float("inf"))
            bars_held = meta["bars_held"]

            exit_reason = None
            exit_order_type = OrderType.MARKET
            exit_price = None

            if pos_side == OrderSide.BUY:
                if not managed_scale_out and bar_high >= tp_price:
                    exit_reason = "take_profit"
                    exit_order_type = OrderType.LIMIT
                    exit_price = Decimal(str(round(tp_price, 8)))
                elif not managed_scale_out and bar_low <= sl_price:
                    exit_reason = "stop_loss"
                    exit_order_type = OrderType.STOP
                    exit_price = Decimal(str(round(sl_price, 8)))
                elif bars_held >= max_hold:
                    exit_reason = "time_exit"
            else:
                if not managed_scale_out and bar_low <= tp_price:
                    exit_reason = "take_profit"
                    exit_order_type = OrderType.LIMIT
                    exit_price = Decimal(str(round(tp_price, 8)))
                elif not managed_scale_out and bar_high >= sl_price:
                    exit_reason = "stop_loss"
                    exit_order_type = OrderType.STOP
                    exit_price = Decimal(str(round(sl_price, 8)))
                elif bars_held >= max_hold:
                    exit_reason = "time_exit"

            if exit_reason:
                qty = Decimal(str(position.get("quantity", 0)))
                exit_side = OrderSide.SELL if pos_side == OrderSide.BUY else OrderSide.BUY
                signals.append(self._make_exit_signal(
                    symbol=sym,
                    quantity=qty,
                    timestamp=event.timestamp,
                    side=exit_side,
                    order_type=exit_order_type,
                    limit_price=exit_price,
                    reason=exit_reason,
                ))
                # DO NOT delete _open_positions[sym] here.
                # The base class on_fill will clean it up when the fill arrives.
                # Mark as exiting so we don't emit duplicate exits next bar.
                self._pos_meta[sym]["exiting"] = True
            return signals  # always return — no new entry while in a position

        # ── Entry logic ───────────────────────────────────────────────────
        # Minimum volatility filter
        if min_atr_pct > 0 and close > 0 and (atr / close) < (min_atr_pct / 100):
            return []

        qty = self._position_size(sym, close, position_size_pct)
        if qty <= 0:
            return []

        # Long breakout: close (or high) breaks above channel high
        breakout_trigger = close if require_close_above else bar_high
        if breakout_trigger > channel_high:
            tp_price = close + atr * atr_tp_mult
            sl_price = close - atr * atr_stop_mult
            entry_signal_quality = max(
                0.0,
                min(1.0, (breakout_trigger - channel_high) / atr),
            ) if atr > 0 else 0.0
            self._pos_meta[sym] = {
                "bars_held": 0,
                "tp_price": tp_price,
                "sl_price": sl_price,
                "exiting": False,
            }
            signals.append(self._make_entry_signal(
                symbol=sym,
                quantity=Decimal(str(qty)),
                timestamp=event.timestamp,
                side=OrderSide.BUY,
                context={
                    "channel_high": round(channel_high, 4),
                    "channel_low": round(channel_low, 4),
                    "atr": round(atr, 4),
                    "entry_reason": "breakout_long",
                    "entry_signal_quality": round(entry_signal_quality, 4),
                    "tp_price": round(tp_price, 4),
                    "sl_price": round(sl_price, 4),
                },
            ))

        # Short breakout: close (or low) breaks below channel low
        elif allow_short and (close if require_close_above else bar_low) < channel_low:
            tp_price = close - atr * atr_tp_mult
            sl_price = close + atr * atr_stop_mult
            entry_signal_quality = max(
                0.0,
                min(1.0, (channel_low - (close if require_close_above else bar_low)) / atr),
            ) if atr > 0 else 0.0
            self._pos_meta[sym] = {
                "bars_held": 0,
                "tp_price": tp_price,
                "sl_price": sl_price,
                "exiting": False,
            }
            signals.append(self._make_entry_signal(
                symbol=sym,
                quantity=Decimal(str(qty)),
                timestamp=event.timestamp,
                side=OrderSide.SELL,
                context={
                    "channel_high": round(channel_high, 4),
                    "channel_low": round(channel_low, 4),
                    "atr": round(atr, 4),
                    "entry_reason": "breakout_short",
                    "entry_signal_quality": round(entry_signal_quality, 4),
                    "tp_price": round(tp_price, 4),
                    "sl_price": round(sl_price, 4),
                },
            ))

        return self._filter_entry_signals(signals, event.timestamp)

    # ── Position sizing ───────────────────────────────────────────────────

    def _position_size(self, symbol: str, price: float, size_pct: float) -> float:
        budget = float(self.current_equity) * size_pct
        if price <= 0:
            return 0.0
        qty = budget / price
        # For crypto (symbol contains '/') keep 8 decimal places, equities round to int
        if "/" in symbol:
            qty = round(qty, 8)
        else:
            qty = int(qty)
        return qty if qty >= (0.00001 if "/" in symbol else 1) else 0.0
