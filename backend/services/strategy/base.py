"""
BaseStrategy — Abstract base class for all trading strategies.

All strategies inherit from this class. The engine calls these methods:
  on_bar()    → receives UnifiedCandle events
  on_tick()   → receives TickData events
  on_quote()  → receives UnifiedQuote events
  on_depth()  → receives UnifiedOrderBook events
  on_news()   → receives NewsEvent
  on_fill()   → receives FillEvent (order executed)
  on_heartbeat() → periodic time signal

Strategies return a list of SignalEvent objects or an empty list.
They should NEVER access future data or external state beyond what is passed in.
"""
from __future__ import annotations

import asyncio
import abc
import logging
from collections import defaultdict, deque
from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_DOWN
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from core.models.entities import PortfolioSnapshot, UnifiedCandle, UnifiedOrderBook, UnifiedQuote
from core.alerts import dispatch_alert
from core.models.enums import OrderSide, OrderType, TimeInForce
from core.models.events import (
    BarEvent,
    DepthEvent,
    FillEvent,
    HeartbeatEvent,
    NewsEvent,
    QuoteEvent,
    SignalEvent,
    TickEvent,
)

logger = logging.getLogger(__name__)


class Indicator:
    """Base class for simple rolling indicators stored per-strategy."""
    pass


class SMA(Indicator):
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> None:
        self._values.append(value)

    @property
    def value(self) -> float | None:
        if len(self._values) < self.period:
            return None
        return sum(self._values) / len(self._values)

    @property
    def ready(self) -> bool:
        return len(self._values) >= self.period


class EMA(Indicator):
    def __init__(self, period: int) -> None:
        self.period = period
        self._k = 2 / (period + 1)
        self._ema: float | None = None
        self._count = 0

    def update(self, value: float) -> None:
        self._count += 1
        if self._ema is None:
            self._ema = value
        else:
            self._ema = value * self._k + self._ema * (1 - self._k)

    @property
    def value(self) -> float | None:
        return self._ema if self._count >= self.period else None

    @property
    def ready(self) -> bool:
        return self._count >= self.period


class RSI(Indicator):
    def __init__(self, period: int = 14) -> None:
        self.period = period
        self._gains: deque[float] = deque(maxlen=period)
        self._losses: deque[float] = deque(maxlen=period)
        self._prev_close: float | None = None
        self._count = 0

    def update(self, close: float) -> None:
        if self._prev_close is not None:
            change = close - self._prev_close
            self._gains.append(max(change, 0))
            self._losses.append(abs(min(change, 0)))
            self._count += 1
        self._prev_close = close

    @property
    def value(self) -> float | None:
        if not self.ready:
            return None
        avg_gain = sum(self._gains) / len(self._gains)
        avg_loss = sum(self._losses) / len(self._losses)
        if avg_gain == 0 and avg_loss == 0:
            return 50.0
        if avg_loss == 0:
            return 100.0
        if avg_gain == 0:
            return 0.0
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    @property
    def ready(self) -> bool:
        return self._count >= self.period - 1


class ATR(Indicator):
    def __init__(self, period: int = 14) -> None:
        self.period = period
        self._trs: deque[float] = deque(maxlen=period)
        self._prev_close: float | None = None
        self._atr: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._trs.append(tr)
        if len(self._trs) == self.period:
            if self._atr is None:
                self._atr = sum(self._trs) / self.period
            else:
                self._atr = (self._atr * (self.period - 1) + tr) / self.period
        self._prev_close = close

    @property
    def value(self) -> float | None:
        return self._atr

    @property
    def ready(self) -> bool:
        return self._atr is not None


class BaseStrategy(abc.ABC):
    """
    Abstract base for all trading strategies.
    Subclasses implement on_bar() at minimum; other handlers are optional.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.strategy_id: str = config.get("strategy_id", "unknown")
        self.symbols: list[str] = []
        self.is_backtest: bool = True
        self.initial_capital: Decimal = Decimal("10000")
        self.current_equity: Decimal = Decimal("10000")

        # Per-symbol indicator storage — initialized in initialize()
        self._indicators: dict[str, dict[str, Indicator]] = defaultdict(dict)

        # Per-symbol order book state
        self._order_books: dict[str, UnifiedOrderBook] = {}

        # Per-symbol sentiment scores
        self._sentiment: dict[str, float] = defaultdict(float)

        # Tracked open positions (symbol → entry info)
        self._open_positions: dict[str, dict[str, Any]] = {}

        # Optional risk engine — wire this in for live trading so on_fill
        # reports realized P&L and keeps daily loss limit tracking accurate.
        self.risk_engine: Any = None

        # Live runtimes can drain these after entry fills to submit broker-native
        # protective orders without forcing every strategy subtype to duplicate
        # trailing-stop staging logic.
        self._post_fill_signals: list[SignalEvent] = []
        self._config_warning_keys: set[str] = set()
        self._entry_filter_bar_history: dict[str, deque[tuple[datetime, float]]] = {}
        self._entry_filter_interval_minutes: dict[str, int | None] = {}
        execution_quality_window = max(int(config.get("execution_quality_window", 50)), 1)
        self._execution_quality_samples: deque[dict[str, Any]] = deque(maxlen=execution_quality_window)
        self._execution_quality_state: dict[str, Any] = {
            "window": execution_quality_window,
            "sample_count": 0,
            "average_actual_slippage_bps": 0.0,
            "average_expected_slippage_bps": 0.0,
            "alert_active": False,
        }

    def initialize(
        self,
        symbols: list[str],
        initial_capital: Decimal,
        is_backtest: bool = True,
    ) -> None:
        """Called by the engine before processing any events."""
        self.symbols = symbols
        self.initial_capital = initial_capital
        self.current_equity = initial_capital
        self.is_backtest = is_backtest
        for symbol in symbols:
            self._entry_filter_bar_history[symbol] = deque(maxlen=self._entry_filter_history_maxlen())
            self._entry_filter_interval_minutes[symbol] = None
            self._setup_indicators(symbol)
        self.on_start()

    def on_start(self) -> None:
        """Override to perform custom initialization after symbols are set."""
        pass

    @abc.abstractmethod
    def _setup_indicators(self, symbol: str) -> None:
        """Initialize per-symbol indicators. Called once per symbol on start."""
        pass

    def _update_indicators(self, event: BarEvent) -> None:
        """Update indicators without triggering signals (used during warm-up)."""
        self._update_bar_indicators(event.candle)

    def _update_bar_indicators(self, candle: UnifiedCandle) -> None:
        """Update all bar-based indicators for a symbol. Called before on_bar()."""
        self._record_entry_filter_bar(candle)

    # ── Event Handlers (override in subclasses) ───────────────────────────

    def on_bar(self, event: BarEvent) -> list[SignalEvent]:
        """Called on each new OHLCV bar. Return signals or empty list."""
        self._update_bar_indicators(event.candle)
        return []

    def on_context_bar(self, event: BarEvent) -> None:
        """Called for non-tradable market-context bars loaded for feature engineering."""
        return None

    def on_tick(self, event: TickEvent) -> list[SignalEvent]:
        return []

    def on_quote(self, event: QuoteEvent) -> list[SignalEvent]:
        return []

    def on_depth(self, event: DepthEvent) -> list[SignalEvent]:
        self._order_books[event.book.symbol] = event.book
        return []

    def on_news(self, event: NewsEvent) -> list[SignalEvent]:
        for symbol in event.symbols:
            # Simple EMA of sentiment score
            prev = self._sentiment.get(symbol, 0.0)
            self._sentiment[symbol] = prev * 0.9 + event.sentiment_score * 0.1
        return []

    def get_context_symbols(self, trading_symbols: list[str]) -> list[str]:
        """Return extra non-tradable symbols required for context features."""
        return []

    @staticmethod
    def _coerce_percent_value(value: Any) -> float | None:
        if value is None:
            return None
        try:
            pct = float(value)
        except (TypeError, ValueError):
            return None
        if pct <= 0:
            return None
        return pct

    @staticmethod
    def _coerce_time_in_force(value: Any, default: TimeInForce = TimeInForce.GTC) -> TimeInForce:
        if isinstance(value, TimeInForce):
            return value
        if value is None:
            return default
        try:
            return TimeInForce(str(value).strip().lower())
        except ValueError:
            return default

    @staticmethod
    def _coerce_positive_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if number <= 0:
            return None
        return number

    @staticmethod
    def _coerce_non_negative_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if number < 0:
            return None
        return number

    def _iter_exit_rule_configs(self) -> list[dict[str, Any]]:
        exit_rule_configs: list[dict[str, Any]] = []
        for key in ("exit_rules", "exitRules"):
            node = self.config.get(key)
            if isinstance(node, dict):
                exit_rule_configs.append(node)
        return exit_rule_configs

    @staticmethod
    def _minimum_trade_quantity(symbol: str) -> Decimal:
        return Decimal("0.00000001") if "/" in symbol else Decimal("1")

    @staticmethod
    def _compute_partial_exit_quantity(
        symbol: str,
        quantity: float,
        fraction: float,
    ) -> float | None:
        if quantity <= 0 or fraction <= 0:
            return None

        total = Decimal(str(quantity))
        clipped_fraction = min(max(fraction, 0.0), 1.0)
        raw_partial = total * Decimal(str(clipped_fraction))
        step = BaseStrategy._minimum_trade_quantity(symbol)
        partial = raw_partial.quantize(step, rounding=ROUND_DOWN)

        if partial <= 0:
            return None

        remaining = total - partial
        if remaining < step:
            return None
        return float(partial)

    @staticmethod
    def _compute_pct_price(
        *,
        entry_price: float,
        pct_points: float,
        is_short: bool,
        favorable: bool,
    ) -> float | None:
        if entry_price <= 0 or pct_points <= 0:
            return None
        pct = pct_points / 100.0
        if favorable:
            multiplier = 1.0 - pct if is_short else 1.0 + pct
        else:
            multiplier = 1.0 + pct if is_short else 1.0 - pct
        return entry_price * multiplier

    @staticmethod
    def _resolve_signal_price(signal_context: dict[str, Any], *keys: str) -> float | None:
        for key in keys:
            price = BaseStrategy._coerce_positive_float(signal_context.get(key))
            if price is not None:
                return price
        return None

    @staticmethod
    def _position_uses_scale_out(position: dict[str, Any]) -> bool:
        return bool(position.get("scale_out_enabled"))

    @staticmethod
    def _position_scale_out_taken(position: dict[str, Any]) -> bool:
        return bool(position.get("scale_out_taken"))

    def _derive_runner_trailing_pct(self, position: dict[str, Any]) -> float | None:
        trailing_pct = self._coerce_percent_value(position.get("trailing_stop_pct"))
        if trailing_pct is not None:
            return trailing_pct

        entry_price = self._coerce_positive_float(position.get("entry_price"))
        stop_price = self._coerce_positive_float(
            position.get("initial_stop_loss_price") or position.get("stop_loss_price")
        )
        if entry_price is None or stop_price is None:
            return None

        stop_distance_pct = abs(entry_price - stop_price) / entry_price * 100.0
        return stop_distance_pct if stop_distance_pct > 0 else None

    def _activate_scale_out_runner(
        self,
        position: dict[str, Any],
        *,
        fill_price: float,
    ) -> None:
        position["scale_out_taken"] = True
        position["take_profit_price"] = None

        if position.get("move_stop_to_breakeven", True):
            entry_price = self._coerce_positive_float(position.get("entry_price"))
            if entry_price is not None:
                position["stop_loss_price"] = entry_price

        trailing_pct = self._derive_runner_trailing_pct(position)
        if trailing_pct is None:
            position["trailing_stop_active"] = False
            position["trailing_stop_anchor_price"] = None
            position["trailing_stop_price"] = None
            return

        position["trailing_stop_pct"] = trailing_pct
        position["trailing_stop_activation_pct"] = 0.0
        position["trailing_stop_active"] = True
        position["trailing_stop_anchor_price"] = fill_price
        trailing_price = self._compute_pct_price(
            entry_price=fill_price,
            pct_points=trailing_pct,
            is_short=position.get("side") == OrderSide.SELL,
            favorable=False,
        )
        position["trailing_stop_price"] = trailing_price
        position["trailing_stop_broker_managed"] = False

    def _apply_entry_protection_state(
        self,
        position: dict[str, Any],
        signal_context: dict[str, Any],
        fill_price: float,
        *,
        overwrite_existing: bool,
    ) -> None:
        protection = signal_context.get("position_protection", {})
        if not isinstance(protection, dict):
            protection = {}

        is_short = position.get("side") == OrderSide.SELL
        explicit_stop = self._resolve_signal_price(signal_context, "sl_price", "stop_loss_price")
        explicit_tp = self._resolve_signal_price(signal_context, "tp_price", "take_profit_price")
        stop_pct = self._coerce_percent_value(protection.get("stop_loss_pct"))
        take_profit_pct = self._coerce_percent_value(protection.get("take_profit_pct"))
        trailing_stop_pct = self._coerce_percent_value(protection.get("trailing_stop_pct"))
        trailing_activation_pct = self._coerce_percent_value(protection.get("trailing_activation_pct")) or 0.0

        if overwrite_existing or position.get("stop_loss_price") is None:
            position["stop_loss_price"] = explicit_stop or (
                self._compute_pct_price(
                    entry_price=fill_price,
                    pct_points=stop_pct,
                    is_short=is_short,
                    favorable=False,
                ) if stop_pct is not None else None
            )

        if overwrite_existing or position.get("take_profit_price") is None:
            position["take_profit_price"] = explicit_tp or (
                self._compute_pct_price(
                    entry_price=fill_price,
                    pct_points=take_profit_pct,
                    is_short=is_short,
                    favorable=True,
                ) if take_profit_pct is not None else None
            )

        if overwrite_existing or position.get("initial_stop_loss_price") is None:
            position["initial_stop_loss_price"] = position.get("stop_loss_price")

        scale_out_enabled = bool(protection.get("scale_out_enabled"))
        if scale_out_enabled and not position.get("take_profit_price"):
            scale_out_enabled = False
        if overwrite_existing or "scale_out_enabled" not in position:
            position["scale_out_enabled"] = scale_out_enabled
        if overwrite_existing or "scale_out_fraction" not in position:
            position["scale_out_fraction"] = min(
                max(float(protection.get("scale_out_fraction", 0.5)), 0.0),
                1.0,
            )
        if overwrite_existing or "scale_out_taken" not in position:
            position["scale_out_taken"] = False
        if overwrite_existing or "move_stop_to_breakeven" not in position:
            position["move_stop_to_breakeven"] = bool(
                protection.get("move_stop_to_breakeven", True)
            )
        if overwrite_existing or "trailing_stop_broker_managed" not in position:
            position["trailing_stop_broker_managed"] = False

        if trailing_stop_pct is not None and trailing_stop_pct > 0:
            if overwrite_existing or position.get("trailing_stop_pct") is None:
                position["trailing_stop_pct"] = trailing_stop_pct
            if overwrite_existing or position.get("trailing_stop_activation_pct") is None:
                position["trailing_stop_activation_pct"] = max(trailing_activation_pct, 0.0)
            if overwrite_existing or position.get("trailing_stop_anchor_price") is None:
                position["trailing_stop_anchor_price"] = fill_price

            if position.get("scale_out_enabled"):
                position["trailing_stop_active"] = bool(
                    position.get("scale_out_taken") and not position.get("trailing_stop_broker_managed")
                )
                if not position["trailing_stop_active"]:
                    position["trailing_stop_price"] = None
            elif overwrite_existing:
                if position["trailing_stop_activation_pct"] > 0:
                    position["trailing_stop_active"] = False
                    position["trailing_stop_price"] = None
                else:
                    position["trailing_stop_active"] = True
                    position["trailing_stop_price"] = self._compute_pct_price(
                        entry_price=fill_price,
                        pct_points=position["trailing_stop_pct"],
                        is_short=is_short,
                        favorable=False,
                    )

    def _update_trailing_stop_state(
        self,
        position: dict[str, Any],
        *,
        high: float,
        low: float,
    ) -> None:
        trailing_pct = self._coerce_percent_value(position.get("trailing_stop_pct"))
        if trailing_pct is None:
            return
        if self._position_uses_scale_out(position) and not self._position_scale_out_taken(position):
            return
        if position.get("trailing_stop_broker_managed"):
            return

        is_short = position.get("side") == OrderSide.SELL
        activation_pct = self._coerce_percent_value(position.get("trailing_stop_activation_pct")) or 0.0
        if not position.get("trailing_stop_active", False):
            entry_price = self._coerce_positive_float(position.get("entry_price"))
            if entry_price is None:
                return
            activation_price = self._compute_pct_price(
                entry_price=entry_price,
                pct_points=activation_pct,
                is_short=is_short,
                favorable=True,
            )
            if activation_price is None:
                return
            if is_short:
                if low <= activation_price:
                    position["trailing_stop_active"] = True
                    position["trailing_stop_anchor_price"] = min(
                        position.get("trailing_stop_anchor_price") or entry_price,
                        low,
                    )
            elif high >= activation_price:
                position["trailing_stop_active"] = True
                position["trailing_stop_anchor_price"] = max(
                    position.get("trailing_stop_anchor_price") or entry_price,
                    high,
                )
        else:
            entry_price = self._coerce_positive_float(position.get("entry_price")) or 0.0
            if is_short:
                position["trailing_stop_anchor_price"] = min(
                    position.get("trailing_stop_anchor_price") or entry_price,
                    low,
                )
            else:
                position["trailing_stop_anchor_price"] = max(
                    position.get("trailing_stop_anchor_price") or entry_price,
                    high,
                )

        if position.get("trailing_stop_active") and position.get("trailing_stop_anchor_price") is not None:
            position["trailing_stop_price"] = self._compute_pct_price(
                entry_price=float(position["trailing_stop_anchor_price"]),
                pct_points=trailing_pct,
                is_short=is_short,
                favorable=False,
            )

    def _check_managed_protection_exits(
        self,
        symbol: str,
        candle: UnifiedCandle,
        timestamp: datetime,
    ) -> list[SignalEvent]:
        position = self._open_positions.get(symbol)
        if position is None:
            return []

        trailing_price = (
            position.get("trailing_stop_price")
            if position.get("trailing_stop_active") and not position.get("trailing_stop_broker_managed")
            else None
        )
        stop_price = position.get("stop_loss_price")
        take_profit_price = position.get("take_profit_price")
        is_short = position.get("side") == OrderSide.SELL
        bar_high = float(candle.high)
        bar_low = float(candle.low)
        quantity = Decimal(str(position.get("quantity", 0.0)))
        exit_side = OrderSide.BUY if is_short else OrderSide.SELL

        if not is_short:
            stop_hit = stop_price is not None and bar_low <= float(stop_price)
            trailing_hit = trailing_price is not None and bar_low <= float(trailing_price)
            tp_hit = take_profit_price is not None and bar_high >= float(take_profit_price)
        else:
            stop_hit = stop_price is not None and bar_high >= float(stop_price)
            trailing_hit = trailing_price is not None and bar_high >= float(trailing_price)
            tp_hit = take_profit_price is not None and bar_low <= float(take_profit_price)

        if stop_hit:
            stop_decimal = Decimal(str(round(float(stop_price), 8)))
            return [self._make_exit_signal(
                symbol=symbol,
                quantity=quantity,
                timestamp=timestamp,
                side=exit_side,
                order_type=OrderType.STOP,
                limit_price=stop_decimal,
                stop_price=stop_decimal,
                reason="stop_loss",
            )]

        if trailing_hit:
            trailing_decimal = Decimal(str(round(float(trailing_price), 8)))
            return [self._make_exit_signal(
                symbol=symbol,
                quantity=quantity,
                timestamp=timestamp,
                side=exit_side,
                order_type=OrderType.STOP,
                limit_price=trailing_decimal,
                stop_price=trailing_decimal,
                reason="trailing_stop",
            )]

        if tp_hit and take_profit_price is not None:
            tp_decimal = Decimal(str(round(float(take_profit_price), 8)))
            if self._position_uses_scale_out(position) and not self._position_scale_out_taken(position):
                partial_qty = self._compute_partial_exit_quantity(
                    symbol,
                    float(position.get("quantity", 0.0)),
                    float(position.get("scale_out_fraction", 0.5)),
                )
                if partial_qty is not None:
                    return [self._make_exit_signal(
                        symbol=symbol,
                        quantity=Decimal(str(partial_qty)),
                        timestamp=timestamp,
                        side=exit_side,
                        order_type=OrderType.LIMIT,
                        limit_price=tp_decimal,
                        reason="take_profit",
                        context={
                            "scale_out_exit": True,
                            "scale_out_stage": "tp1",
                        },
                    )]
            return [self._make_exit_signal(
                symbol=symbol,
                quantity=quantity,
                timestamp=timestamp,
                side=exit_side,
                order_type=OrderType.LIMIT,
                limit_price=tp_decimal,
                reason="take_profit",
            )]

        self._update_trailing_stop_state(position, high=bar_high, low=bar_low)
        return []

    def _get_entry_protection(self) -> dict[str, Any]:
        protection: dict[str, Any] = {}

        tp_pct = self._coerce_percent_value(self.config.get("take_profit_pct"))
        if tp_pct is not None:
            protection["take_profit_pct"] = tp_pct

        sl_pct = self._coerce_percent_value(self.config.get("stop_loss_pct"))
        if sl_pct is not None:
            protection["stop_loss_pct"] = sl_pct

        trailing_pct = self._coerce_percent_value(self.config.get("trailing_stop_pct"))
        if trailing_pct is not None:
            protection["trailing_stop_pct"] = trailing_pct

        top_level_scale_out = self.config.get("scale_out")
        if isinstance(top_level_scale_out, dict):
            scale_enabled = top_level_scale_out.get("enabled")
            if scale_enabled is not False:
                protection["scale_out_enabled"] = True
                protection["scale_out_fraction"] = min(
                    max(float(
                        top_level_scale_out.get("fraction")
                        or top_level_scale_out.get("size_fraction")
                        or ((self._coerce_percent_value(
                            top_level_scale_out.get("percent")
                            or top_level_scale_out.get("value")
                            or top_level_scale_out.get("sizePercent")
                            or top_level_scale_out.get("quantityPercent")
                        ) or 50.0) / 100.0)
                    ), 0.0),
                    1.0,
                )
                protection["move_stop_to_breakeven"] = bool(
                    top_level_scale_out.get("move_stop_to_breakeven", True)
                )

        for exit_rules in self._iter_exit_rule_configs():
            tp_cfg = exit_rules.get("take_profit") or exit_rules.get("takeProfit") or {}
            if isinstance(tp_cfg, dict):
                tp_type = str(tp_cfg.get("type", "percent")).strip().lower()
                nested_tp = None
                if tp_type in {"", "percent", "percentage"}:
                    nested_tp = (
                        tp_cfg.get("value")
                        or tp_cfg.get("percent")
                        or tp_cfg.get("takeProfitPercent")
                        or tp_cfg.get("take_profit_percent")
                    )
                tp_pct = self._coerce_percent_value(nested_tp)
                if tp_pct is not None and "take_profit_pct" not in protection:
                    protection["take_profit_pct"] = tp_pct

            stop_cfg = exit_rules.get("stop_loss") or exit_rules.get("stopLoss") or {}
            if isinstance(stop_cfg, dict):
                stop_type = str(stop_cfg.get("type", "percent")).strip().lower()
                if stop_type not in {"atr_based", "atr", "atr-based"}:
                    nested_sl = (
                        stop_cfg.get("value")
                        or stop_cfg.get("percent")
                        or stop_cfg.get("minStopPercent")
                        or stop_cfg.get("min_stop_percent")
                    )
                    sl_pct = self._coerce_percent_value(nested_sl)
                    if sl_pct is not None and "stop_loss_pct" not in protection:
                        protection["stop_loss_pct"] = sl_pct

            trailing_cfg = exit_rules.get("trailing_stop") or exit_rules.get("trailingStop") or {}
            if isinstance(trailing_cfg, dict):
                enabled = trailing_cfg.get("enabled")
                if enabled is not False:
                    nested_trail = (
                        trailing_cfg.get("trailPercent")
                        or trailing_cfg.get("trail_percent")
                        or trailing_cfg.get("value")
                        or trailing_cfg.get("percent")
                    )
                    trailing_pct = self._coerce_percent_value(nested_trail)
                    if trailing_pct is not None:
                        protection["trailing_stop_pct"] = trailing_pct
                    activation_pct = self._coerce_percent_value(
                        trailing_cfg.get("activationPercent")
                        or trailing_cfg.get("activation_percent")
                        or trailing_cfg.get("activation_pct")
                    )
                    if activation_pct is not None:
                        protection["trailing_activation_pct"] = activation_pct

            scale_out_cfg = exit_rules.get("scale_out") or exit_rules.get("scaleOut") or {}
            if isinstance(scale_out_cfg, dict) and scale_out_cfg:
                enabled = scale_out_cfg.get("enabled")
                if enabled is not False:
                    protection["scale_out_enabled"] = True
                    scale_fraction = scale_out_cfg.get("fraction") or scale_out_cfg.get("size_fraction")
                    if scale_fraction is None:
                        scale_percent = self._coerce_percent_value(
                            scale_out_cfg.get("percent")
                            or scale_out_cfg.get("value")
                            or scale_out_cfg.get("sizePercent")
                            or scale_out_cfg.get("quantityPercent")
                            or 50.0
                        )
                        scale_fraction = (scale_percent or 50.0) / 100.0
                    protection["scale_out_fraction"] = min(max(float(scale_fraction), 0.0), 1.0)
                    protection["move_stop_to_breakeven"] = bool(
                        scale_out_cfg.get("move_stop_to_breakeven")
                        if scale_out_cfg.get("move_stop_to_breakeven") is not None
                        else scale_out_cfg.get("moveStopToBreakeven", True)
                    )
        return protection

    def _get_live_trailing_stop_settings(self) -> dict[str, Any]:
        trailing_cfg: dict[str, Any] = {}
        for exit_rules in self._iter_exit_rule_configs():
            candidate = exit_rules.get("trailing_stop") or exit_rules.get("trailingStop")
            if isinstance(candidate, dict):
                trailing_cfg = candidate
                break

        pct = self._coerce_percent_value(
            trailing_cfg.get("trailPercent")
            or trailing_cfg.get("trail_percent")
            or trailing_cfg.get("value")
            or trailing_cfg.get("percent")
            or self.config.get("trailing_stop_pct")
        )
        enabled = trailing_cfg.get("enabled")
        if enabled is False or pct is None:
            return {}

        order_mode = str(
            trailing_cfg.get("order_mode")
            or trailing_cfg.get("orderMode")
            or self.config.get("trailing_stop_order_mode", "local")
        ).strip().lower()
        if order_mode not in {"broker", "native", "alpaca"}:
            return {}

        tif = self._coerce_time_in_force(
            trailing_cfg.get("time_in_force")
            or trailing_cfg.get("timeInForce")
            or self.config.get("trailing_stop_time_in_force"),
            default=TimeInForce.GTC,
        )
        return {
            "trail_percent": pct,
            "time_in_force": tif,
        }

    def _queue_live_trailing_stop(
        self,
        *,
        symbol: str,
        quantity: float,
        side: OrderSide,
        timestamp: datetime,
    ) -> None:
        trailing_cfg = self._get_live_trailing_stop_settings()
        if self.is_backtest or not trailing_cfg or quantity <= 0:
            return

        exit_side = OrderSide.SELL if side == OrderSide.BUY else OrderSide.BUY
        self._post_fill_signals.append(
            SignalEvent(
                timestamp=timestamp,
                symbol=symbol,
                side=exit_side,
                order_type=OrderType.TRAILING_STOP,
                quantity=Decimal(str(quantity)),
                stop_price=Decimal(str(trailing_cfg["trail_percent"])),
                time_in_force=trailing_cfg["time_in_force"],
                strategy_id=self.strategy_id,
                signal_id=f"{self.strategy_id}_{symbol}_trail_{timestamp.timestamp()}",
                signal_context={
                    "protective_order": "trailing_stop",
                    "trail_percent": trailing_cfg["trail_percent"],
                },
            )
        )

    def drain_post_fill_signals(self) -> list[SignalEvent]:
        signals = list(self._post_fill_signals)
        self._post_fill_signals.clear()
        return signals

    def _should_queue_live_trailing_on_entry_fill(self, position: dict[str, Any]) -> bool:
        if self.is_backtest:
            return False
        if self._position_uses_scale_out(position):
            return False
        return self._get_live_trailing_stop_settings() != {}

    def on_fill(self, event: FillEvent) -> None:
        """Called when an order is filled. Update open position tracking."""
        symbol = event.symbol
        existing = self._open_positions.get(symbol)
        queue_trailing = False
        queue_trailing_qty: float | None = None
        queue_trailing_side: OrderSide | None = None
        is_scale_out_fill = bool(event.signal_context.get("scale_out_exit"))

        if event.side == OrderSide.BUY:
            if existing and existing.get("side") == OrderSide.SELL:
                # Reduce or close a short position
                fill_qty = min(float(event.quantity), existing["quantity"])
                net_pnl = (existing["entry_price"] - float(event.price)) * fill_qty
                remaining = existing["quantity"] - fill_qty
                if remaining <= 1e-8:
                    del self._open_positions[symbol]
                else:
                    existing["quantity"] = remaining
                    if is_scale_out_fill and self._position_uses_scale_out(existing):
                        self._activate_scale_out_runner(existing, fill_price=float(event.price))
                        if self._get_live_trailing_stop_settings():
                            existing["trailing_stop_broker_managed"] = True
                            existing["trailing_stop_active"] = False
                            existing["trailing_stop_price"] = None
                            queue_trailing = True
                            queue_trailing_qty = remaining
                            queue_trailing_side = existing.get("side", OrderSide.SELL)
                if self.risk_engine is not None:
                    self.risk_engine.update_daily_pnl(Decimal(str(net_pnl)), event.timestamp)
            else:
                # Opening or adding to a long
                if existing and existing.get("side") == OrderSide.BUY:
                    prev_qty = float(existing["quantity"])
                    fill_qty = float(event.quantity)
                    new_qty = prev_qty + fill_qty
                    if new_qty > 0:
                        existing["entry_price"] = (
                            existing["entry_price"] * prev_qty + float(event.price) * fill_qty
                        ) / new_qty
                    existing["quantity"] = new_qty
                    self._apply_entry_protection_state(
                        existing,
                        event.signal_context,
                        float(event.price),
                        overwrite_existing=False,
                    )
                else:
                    self._open_positions[symbol] = {
                        "entry_price": float(event.price),
                        "quantity": float(event.quantity),
                        "entry_time": event.timestamp,
                        "side": OrderSide.BUY,
                    }
                    self._apply_entry_protection_state(
                        self._open_positions[symbol],
                        event.signal_context,
                        float(event.price),
                        overwrite_existing=True,
                    )
                current_pos = self._open_positions.get(symbol)
                if current_pos is not None and self._should_queue_live_trailing_on_entry_fill(current_pos):
                    queue_trailing = True
                    queue_trailing_qty = float(current_pos.get("quantity", 0.0))
                    queue_trailing_side = current_pos.get("side", OrderSide.BUY)
        elif event.side == OrderSide.SELL:
            if existing and existing.get("side") == OrderSide.BUY:
                # Reduce or close a long position
                fill_qty = min(float(event.quantity), existing["quantity"])
                net_pnl = (float(event.price) - existing["entry_price"]) * fill_qty
                remaining = existing["quantity"] - fill_qty
                if remaining <= 1e-8:
                    del self._open_positions[symbol]
                else:
                    existing["quantity"] = remaining
                    if is_scale_out_fill and self._position_uses_scale_out(existing):
                        self._activate_scale_out_runner(existing, fill_price=float(event.price))
                        if self._get_live_trailing_stop_settings():
                            existing["trailing_stop_broker_managed"] = True
                            existing["trailing_stop_active"] = False
                            existing["trailing_stop_price"] = None
                            queue_trailing = True
                            queue_trailing_qty = remaining
                            queue_trailing_side = existing.get("side", OrderSide.BUY)
                if self.risk_engine is not None:
                    self.risk_engine.update_daily_pnl(Decimal(str(net_pnl)), event.timestamp)
            else:
                # Opening or adding to a short
                if existing and existing.get("side") == OrderSide.SELL:
                    prev_qty = float(existing["quantity"])
                    fill_qty = float(event.quantity)
                    new_qty = prev_qty + fill_qty
                    if new_qty > 0:
                        existing["entry_price"] = (
                            existing["entry_price"] * prev_qty + float(event.price) * fill_qty
                        ) / new_qty
                    existing["quantity"] = new_qty
                    self._apply_entry_protection_state(
                        existing,
                        event.signal_context,
                        float(event.price),
                        overwrite_existing=False,
                    )
                else:
                    self._open_positions[symbol] = {
                        "entry_price": float(event.price),
                        "quantity": float(event.quantity),
                        "entry_time": event.timestamp,
                        "side": OrderSide.SELL,
                    }
                    self._apply_entry_protection_state(
                        self._open_positions[symbol],
                        event.signal_context,
                        float(event.price),
                        overwrite_existing=True,
                    )
                current_pos = self._open_positions.get(symbol)
                if current_pos is not None and self._should_queue_live_trailing_on_entry_fill(current_pos):
                    queue_trailing = True
                    queue_trailing_qty = float(current_pos.get("quantity", 0.0))
                    queue_trailing_side = current_pos.get("side", OrderSide.SELL)

        if queue_trailing and queue_trailing_qty is not None and queue_trailing_side is not None:
            if queue_trailing_qty > 0:
                self._queue_live_trailing_stop(
                    symbol=symbol,
                    quantity=queue_trailing_qty,
                    side=queue_trailing_side,
                    timestamp=event.timestamp,
                )

        self._record_execution_quality_fill(event)

    def on_heartbeat(self, event: HeartbeatEvent) -> list[SignalEvent]:
        return []

    @staticmethod
    def _compute_adverse_fill_slippage_bps(
        *,
        fill_side: OrderSide,
        expected_fill_price: float,
        actual_fill_price: float,
    ) -> float | None:
        if expected_fill_price <= 0 or actual_fill_price <= 0:
            return None
        if fill_side == OrderSide.BUY:
            adverse_move = max(0.0, actual_fill_price - expected_fill_price)
        else:
            adverse_move = max(0.0, expected_fill_price - actual_fill_price)
        return (adverse_move / expected_fill_price) * 10000.0

    def _execution_quality_enabled(self) -> bool:
        return bool(self.config.get("execution_quality_monitoring_enabled", True))

    def _extract_execution_quality_sample(self, event: FillEvent) -> dict[str, Any] | None:
        if not self._execution_quality_enabled():
            return None

        signal_context = event.signal_context if isinstance(event.signal_context, dict) else {}
        expected_slippage_bps = self._coerce_non_negative_float(
            signal_context.get("expected_model_slippage_bps")
        )
        actual_slippage_bps = self._coerce_non_negative_float(
            signal_context.get("actual_fill_slippage_bps")
        )
        if actual_slippage_bps is None:
            actual_slippage_bps = self._coerce_non_negative_float(
                signal_context.get("fill_slippage_bps")
            )

        expected_fill_price = self._coerce_positive_float(signal_context.get("expected_fill_price"))
        actual_fill_price = self._coerce_positive_float(
            signal_context.get("actual_fill_price") or event.price
        )
        if actual_slippage_bps is None and expected_fill_price is not None and actual_fill_price is not None:
            actual_slippage_bps = self._compute_adverse_fill_slippage_bps(
                fill_side=event.side,
                expected_fill_price=expected_fill_price,
                actual_fill_price=actual_fill_price,
            )

        if expected_slippage_bps is None:
            expected_slippage_bps = self._coerce_non_negative_float(signal_context.get("fill_slippage_bps"))

        if expected_slippage_bps is None or actual_slippage_bps is None:
            return None

        return {
            "timestamp": event.timestamp,
            "symbol": event.symbol,
            "side": event.side.value,
            "expected_slippage_bps": expected_slippage_bps,
            "actual_slippage_bps": actual_slippage_bps,
            "fill_model": signal_context.get("fill_model"),
            "fill_reference_source": signal_context.get("fill_reference_source"),
        }

    def _record_execution_quality_fill(self, event: FillEvent) -> None:
        sample = self._extract_execution_quality_sample(event)
        if sample is None:
            return

        self._execution_quality_samples.append(sample)
        samples = list(self._execution_quality_samples)
        sample_count = len(samples)
        avg_expected = sum(item["expected_slippage_bps"] for item in samples) / sample_count
        avg_actual = sum(item["actual_slippage_bps"] for item in samples) / sample_count

        state = self._execution_quality_state
        state["sample_count"] = sample_count
        state["average_expected_slippage_bps"] = avg_expected
        state["average_actual_slippage_bps"] = avg_actual

        window = int(state["window"])
        if sample_count < window:
            return

        multiplier = max(float(self.config.get("execution_quality_alert_multiplier", 1.5)), 1.0)
        min_excess_bps = max(float(self.config.get("execution_quality_min_excess_bps", 1.0)), 0.0)
        if avg_expected <= 0:
            breached = avg_actual > min_excess_bps
        else:
            breached = avg_actual > avg_expected * multiplier and (avg_actual - avg_expected) > min_excess_bps

        if breached and not state.get("alert_active", False):
            state["alert_active"] = True
            self._emit_execution_quality_alert(
                average_actual_slippage_bps=avg_actual,
                average_expected_slippage_bps=avg_expected,
                sample_count=sample_count,
                multiplier=multiplier,
                latest_sample=sample,
            )
        elif not breached and state.get("alert_active", False):
            state["alert_active"] = False

    def _emit_execution_quality_alert(
        self,
        *,
        average_actual_slippage_bps: float,
        average_expected_slippage_bps: float,
        sample_count: int,
        multiplier: float,
        latest_sample: dict[str, Any],
    ) -> None:
        async def _dispatch() -> None:
            try:
                await dispatch_alert(
                    title="Execution quality degraded",
                    message=(
                        f"Rolling execution slippage for strategy {self.strategy_id} averaged "
                        f"{average_actual_slippage_bps:.2f}bps vs model "
                        f"{average_expected_slippage_bps:.2f}bps over {sample_count} fills"
                    ),
                    severity="warning",
                    service="strategy-execution",
                    details={
                        "strategy_id": self.strategy_id,
                        "window": sample_count,
                        "average_actual_slippage_bps": round(average_actual_slippage_bps, 4),
                        "average_expected_slippage_bps": round(average_expected_slippage_bps, 4),
                        "alert_multiplier": multiplier,
                        "latest_fill": latest_sample,
                    },
                    dedupe_key=f"execution_quality:{self.strategy_id}",
                )
            except Exception as exc:
                logger.warning(
                    "Failed to dispatch execution quality alert for %s: %s",
                    self.strategy_id,
                    exc,
                )

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(_dispatch())
        else:
            loop.create_task(_dispatch())

    @staticmethod
    def _parse_hhmm(value: str) -> tuple[int, int]:
        parts = value.strip().split(":")
        if len(parts) != 2:
            raise ValueError(f"Expected HH:MM, got {value!r}")
        return int(parts[0]), int(parts[1])

    @staticmethod
    def _parse_interval_minutes(interval: str | None) -> int | None:
        if not interval:
            return None

        s = interval.strip().lower()
        try:
            if s.endswith("m") and not s.endswith("mo"):
                return int(s[:-1])
            if s.endswith("min"):
                return int(s[:-3])
            if s.endswith("h"):
                return int(s[:-1]) * 60
            if s.endswith("hour"):
                return int(s[:-4]) * 60
            if s.endswith("d") or s in {"day", "1day"}:
                return 1440
        except (ValueError, IndexError):
            return None
        return None

    @staticmethod
    def _coerce_utc(dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    def _warn_config_once(self, key: str, message: str, *args: Any) -> None:
        if key in self._config_warning_keys:
            return
        self._config_warning_keys.add(key)
        logger.warning(message, *args)

    def _session_timezone(self) -> timezone | ZoneInfo:
        tz_name = self.config.get("session_timezone", "America/New_York")
        try:
            return ZoneInfo(str(tz_name))
        except ZoneInfoNotFoundError:
            self._warn_config_once(
                "session_timezone",
                "Unknown session_timezone %r for strategy %s; falling back to UTC",
                tz_name,
                self.strategy_id,
            )
            return timezone.utc

    def _entry_time_filter_enabled(self) -> bool:
        if "allowed_entry_windows" in self.config:
            return True
        interval_minutes = self._parse_interval_minutes(self.config.get("data_granularity"))
        return interval_minutes is not None and interval_minutes < 1440

    def _entry_filter_history_maxlen(self) -> int:
        period = self._resolved_higher_tf_sma_period()
        multiple = self._resolved_higher_tf_multiple()
        minimum = max(period * multiple + multiple * 8, 64)
        return minimum

    def _record_entry_filter_bar(self, candle: UnifiedCandle) -> None:
        history = self._entry_filter_bar_history.get(candle.symbol)
        if history is None:
            history = deque(maxlen=self._entry_filter_history_maxlen())
            self._entry_filter_bar_history[candle.symbol] = history

        history.append((self._coerce_utc(candle.timestamp), float(candle.close)))
        interval_minutes = self._parse_interval_minutes(
            getattr(candle, "interval", None) or self.config.get("data_granularity")
        )
        if interval_minutes is not None:
            self._entry_filter_interval_minutes[candle.symbol] = interval_minutes

    def _resolved_higher_tf_sma_period(self) -> int:
        raw_period = self.config.get("higher_tf_sma_period")
        if raw_period is None and hasattr(self, "_secondary_bar_history"):
            raw_period = self.config.get("confirmation_trend_period")
        if raw_period is None:
            return 0
        try:
            period = int(raw_period)
        except (TypeError, ValueError):
            self._warn_config_once(
                "higher_tf_sma_period",
                "Invalid higher_tf_sma_period=%r for strategy %s; disabling multi-timeframe confirmation.",
                raw_period,
                self.strategy_id,
            )
            return 0
        return max(period, 0)

    def _resolved_higher_tf_multiple(self) -> int:
        raw_multiple = self.config.get("higher_tf_multiple")
        if raw_multiple is not None:
            try:
                multiple = int(raw_multiple)
            except (TypeError, ValueError):
                self._warn_config_once(
                    "higher_tf_multiple",
                    "Invalid higher_tf_multiple=%r for strategy %s; falling back to inferred/default multiple.",
                    raw_multiple,
                    self.strategy_id,
                )
            else:
                if multiple > 0:
                    return multiple
                self._warn_config_once(
                    "higher_tf_multiple_non_positive",
                    "Non-positive higher_tf_multiple=%r for strategy %s; falling back to inferred/default multiple.",
                    raw_multiple,
                    self.strategy_id,
                )

        primary_interval = self._parse_interval_minutes(self.config.get("data_granularity"))
        secondary_interval = self._parse_interval_minutes(self.config.get("secondary_interval"))
        if (
            primary_interval is not None
            and secondary_interval is not None
            and secondary_interval > primary_interval
            and secondary_interval % primary_interval == 0
        ):
            return max(secondary_interval // primary_interval, 1)
        return 4

    def _multi_timeframe_filter_enabled(self) -> bool:
        period = self._resolved_higher_tf_sma_period()
        if period <= 0:
            return False

        primary_interval = self._parse_interval_minutes(self.config.get("data_granularity"))
        if primary_interval is None:
            primary_interval = next(
                (
                    interval
                    for interval in self._entry_filter_interval_minutes.values()
                    if interval is not None
                ),
                None,
            )
        return primary_interval is not None and primary_interval < 1440

    def _aggregate_higher_tf_closes(self, symbol: str, multiple: int) -> list[float]:
        if multiple <= 0:
            return []

        history = list(self._entry_filter_bar_history.get(symbol, []))
        if not history:
            return []
        if multiple == 1:
            return [close for _, close in history]

        interval_minutes = self._entry_filter_interval_minutes.get(symbol)
        gap_threshold_minutes: float | None = None
        if interval_minutes is not None:
            gap_threshold_minutes = max(interval_minutes * 2.0, interval_minutes + 1.0)

        segments: list[list[tuple[datetime, float]]] = []
        current_segment: list[tuple[datetime, float]] = []
        previous_timestamp: datetime | None = None
        for timestamp, close in history:
            if (
                previous_timestamp is not None
                and gap_threshold_minutes is not None
                and (timestamp - previous_timestamp).total_seconds() / 60.0 > gap_threshold_minutes
            ):
                if current_segment:
                    segments.append(current_segment)
                current_segment = []
            current_segment.append((timestamp, close))
            previous_timestamp = timestamp
        if current_segment:
            segments.append(current_segment)

        aggregated: list[float] = []
        for segment in segments:
            segment_groups_reversed: list[float] = []
            current_group: list[float] = []
            for _, close in reversed(segment):
                current_group.append(close)
                if len(current_group) == multiple:
                    segment_groups_reversed.append(current_group[0])
                    current_group = []
            aggregated.extend(reversed(segment_groups_reversed))
        return aggregated

    def _resolve_higher_tf_closes(
        self,
        symbol: str,
        period: int,
    ) -> tuple[list[float] | None, str | None, int | None]:
        secondary_history = getattr(self, "_secondary_bar_history", None)
        if isinstance(secondary_history, dict) and self.config.get("secondary_interval"):
            secondary_closes = [float(value) for value in secondary_history.get(symbol, [])]
            if len(secondary_closes) >= period:
                return secondary_closes, "secondary_interval", self._resolved_higher_tf_multiple()
            return None, "secondary_interval", None

        multiple = self._resolved_higher_tf_multiple()
        aggregated = self._aggregate_higher_tf_closes(symbol, multiple)
        if len(aggregated) < period:
            return None, "aggregated_primary", multiple
        return aggregated, "aggregated_primary", multiple

    def _multi_timeframe_confirmation_state(
        self,
        symbol: str,
        side: OrderSide,
    ) -> dict[str, Any] | None:
        if not self._multi_timeframe_filter_enabled():
            return None

        period = self._resolved_higher_tf_sma_period()
        closes, source, multiple = self._resolve_higher_tf_closes(symbol, period)
        if closes is None or len(closes) < period:
            return None

        higher_tf_sma = sum(closes[-period:]) / period
        latest_close = closes[-1]
        aligned = latest_close >= higher_tf_sma if side == OrderSide.BUY else latest_close <= higher_tf_sma
        return {
            "enabled": True,
            "source": source,
            "higher_tf_multiple": multiple,
            "higher_tf_sma_period": period,
            "higher_tf_close": latest_close,
            "higher_tf_sma": higher_tf_sma,
            "aligned": aligned,
        }

    def _session_window_bounds_minutes(self) -> tuple[int, int]:
        session_start = str(self.config.get("session_start_time", "09:30"))
        session_end = str(self.config.get("session_end_time", "16:00"))
        try:
            start_h, start_m = self._parse_hhmm(session_start)
            end_h, end_m = self._parse_hhmm(session_end)
        except ValueError:
            self._warn_config_once(
                "session_bounds",
                "Invalid session_start_time/session_end_time for strategy %s; "
                "falling back to 09:30-16:00 session bounds",
                self.strategy_id,
            )
            start_h, start_m = 9, 30
            end_h, end_m = 16, 0
        return start_h * 60 + start_m, end_h * 60 + end_m

    @staticmethod
    def _minutes_in_window(
        minute_of_day: int,
        start_minute: int,
        end_minute: int,
    ) -> bool:
        if start_minute == end_minute:
            return False
        if start_minute < end_minute:
            return start_minute <= minute_of_day < end_minute
        return minute_of_day >= start_minute or minute_of_day < end_minute

    def _default_allowed_entry_windows(self) -> list[tuple[int, int]]:
        start_minute, end_minute = self._session_window_bounds_minutes()
        buffer_minutes = 15
        session_duration = (end_minute - start_minute) % 1440
        if session_duration <= buffer_minutes * 2:
            self._warn_config_once(
                "allowed_entry_windows_default",
                "Session window for strategy %s is too short to apply the default "
                "15-minute open/close entry block; leaving entry-time filter disabled.",
                self.strategy_id,
            )
            return []
        return [
            (
                (start_minute + buffer_minutes) % 1440,
                (end_minute - buffer_minutes) % 1440,
            )
        ]

    def _parse_allowed_entry_windows(self) -> list[tuple[int, int]] | None:
        if not self._entry_time_filter_enabled():
            return None

        raw_windows = self.config.get("allowed_entry_windows")
        if raw_windows is None:
            default_windows = self._default_allowed_entry_windows()
            return default_windows or None

        items: list[Any]
        if isinstance(raw_windows, str):
            normalized = raw_windows.replace(";", ",")
            items = [part.strip() for part in normalized.split(",") if part.strip()]
        elif isinstance(raw_windows, list):
            items = list(raw_windows)
        else:
            items = [raw_windows]

        parsed: list[tuple[int, int]] = []
        invalid = False
        for item in items:
            if isinstance(item, str):
                if "-" not in item:
                    invalid = True
                    continue
                start_raw, end_raw = item.split("-", 1)
            elif isinstance(item, dict):
                start_raw = item.get("start") or item.get("from")
                end_raw = item.get("end") or item.get("to")
                if start_raw is None or end_raw is None:
                    invalid = True
                    continue
            else:
                invalid = True
                continue

            try:
                start_h, start_m = self._parse_hhmm(str(start_raw))
                end_h, end_m = self._parse_hhmm(str(end_raw))
            except ValueError:
                invalid = True
                continue

            parsed.append((start_h * 60 + start_m, end_h * 60 + end_m))

        if invalid:
            self._warn_config_once(
                "allowed_entry_windows_invalid",
                "Invalid allowed_entry_windows for strategy %s; only successfully "
                "parsed windows will be applied.",
                self.strategy_id,
            )
        if raw_windows is not None and not parsed:
            self._warn_config_once(
                "allowed_entry_windows_empty",
                "No valid allowed_entry_windows remain for strategy %s; new entries "
                "will be blocked until the config is corrected.",
                self.strategy_id,
            )
        return parsed

    def _entries_allowed_at(self, timestamp: datetime) -> bool:
        windows = self._parse_allowed_entry_windows()
        if windows is None:
            return True
        local_time = self._coerce_utc(timestamp).astimezone(self._session_timezone())
        minute_of_day = local_time.hour * 60 + local_time.minute
        return any(
            self._minutes_in_window(minute_of_day, start_minute, end_minute)
            for start_minute, end_minute in windows
        )

    def _filter_entry_signals(
        self,
        signals: list[SignalEvent],
        timestamp: datetime,
    ) -> list[SignalEvent]:
        if not signals:
            return signals
        filtered: list[SignalEvent] = []
        entries_allowed = self._entries_allowed_at(timestamp)
        for signal in signals:
            if signal.signal_context.get("exit_reason") or signal.strategy_id == "risk_stop":
                filtered.append(signal)
                continue
            if not entries_allowed:
                logger.debug(
                    "Blocking entry signal for %s at %s due to allowed_entry_windows",
                    signal.symbol,
                    timestamp,
                )
                continue

            higher_tf_state = self._multi_timeframe_confirmation_state(signal.symbol, signal.side)
            if higher_tf_state is not None:
                signal.signal_context.setdefault(
                    "higher_tf_confirmation",
                    {
                        "source": higher_tf_state["source"],
                        "higher_tf_multiple": higher_tf_state["higher_tf_multiple"],
                        "higher_tf_sma_period": higher_tf_state["higher_tf_sma_period"],
                        "higher_tf_close": round(higher_tf_state["higher_tf_close"], 6),
                        "higher_tf_sma": round(higher_tf_state["higher_tf_sma"], 6),
                        "aligned": higher_tf_state["aligned"],
                    },
                )
                if not higher_tf_state["aligned"]:
                    logger.debug(
                        "Blocking entry signal for %s at %s due to higher-timeframe trend mismatch "
                        "(close=%.6f sma=%.6f source=%s)",
                        signal.symbol,
                        timestamp,
                        higher_tf_state["higher_tf_close"],
                        higher_tf_state["higher_tf_sma"],
                        higher_tf_state["source"],
                    )
                    continue
            filtered.append(signal)
        return filtered

    def _intraday_force_close_enabled(self) -> bool:
        explicit = self.config.get("force_eod_close")
        if explicit is not None:
            return bool(explicit)
        if self.config.get("allow_overnight_positions", False):
            return False
        interval_minutes = self._parse_interval_minutes(self.config.get("data_granularity"))
        return interval_minutes is not None and interval_minutes < 1440

    def get_intraday_force_close_at(self, session_date: date) -> datetime | None:
        if not self._intraday_force_close_enabled():
            return None

        force_close_time = str(
            self.config.get(
                "force_close_time",
                "15:50" if self._force_close_time_in_force("") == TimeInForce.MOC else "15:55",
            )
        )
        try:
            hour, minute = self._parse_hhmm(force_close_time)
        except ValueError:
            hour, minute = (15, 50) if self._force_close_time_in_force("") == TimeInForce.MOC else (15, 55)

        if self._force_close_time_in_force("") == TimeInForce.MOC and (hour, minute) > (15, 50):
            logger.warning(
                "force_close_time %02d:%02d is later than the safe MOC submission cutoff; clamping to 15:50 ET",
                hour,
                minute,
            )
            hour, minute = 15, 50

        tz = self._session_timezone()
        local_cutoff = datetime(
            session_date.year,
            session_date.month,
            session_date.day,
            hour,
            minute,
            tzinfo=tz,
        )
        if local_cutoff.weekday() >= 5:
            return None
        return local_cutoff.astimezone(timezone.utc)

    def _should_force_close_symbol(self, symbol: str) -> bool:
        if not self._intraday_force_close_enabled():
            return False
        if "/" in symbol and not self.config.get("force_crypto_eod_close", False):
            return False
        return True

    def _make_portfolio_exit_signal(
        self,
        symbol: str,
        portfolio: Any,
        timestamp: datetime,
        pos_info: dict[str, Any] | None = None,
        reason: str = "",
        time_in_force: TimeInForce = TimeInForce.DAY,
    ) -> SignalEvent | None:
        portfolio_pos = portfolio.open_positions.get(symbol)
        if portfolio_pos is None:
            return None

        qty_raw = getattr(portfolio_pos, "quantity", None)
        if qty_raw is None and pos_info is not None:
            qty_raw = pos_info.get("quantity")
        if qty_raw is None:
            return None

        quantity = Decimal(str(qty_raw))
        if quantity == 0:
            return None

        is_short_attr = getattr(portfolio_pos, "is_short", None)
        is_short = is_short_attr is True
        if pos_info is not None and pos_info.get("side") == OrderSide.SELL:
            is_short = True
        elif quantity < 0:
            is_short = True

        exit_side = OrderSide.BUY if is_short else OrderSide.SELL
        return self._make_exit_signal(
            symbol=symbol,
            quantity=abs(quantity),
            timestamp=timestamp,
            side=exit_side,
            reason=reason,
            time_in_force=time_in_force,
        )

    def _force_close_time_in_force(self, symbol: str) -> TimeInForce:
        if self.is_backtest:
            return TimeInForce.DAY
        order_mode = str(self.config.get("force_close_order_type", "market")).strip().lower()
        if order_mode in {"moc", "market_on_close", "session_close"} and "/" not in symbol:
            return TimeInForce.MOC
        return TimeInForce.DAY

    def check_time_exits(
        self,
        current_time: datetime,
        portfolio: Any,
    ) -> list[SignalEvent]:
        """Check if any open positions have exceeded max hold time."""
        signals: list[SignalEvent] = []
        max_hold_minutes = self.config.get("exit_rules", {}).get(
            "time_exit", {}
        ).get("max_hold_minutes")
        if max_hold_minutes:
            for symbol, pos_info in list(self._open_positions.items()):
                entry_time = pos_info.get("entry_time")
                if entry_time and (current_time - entry_time).total_seconds() / 60 >= max_hold_minutes:
                    exit_signal = self._make_portfolio_exit_signal(
                        symbol=symbol,
                        portfolio=portfolio,
                        timestamp=current_time,
                        pos_info=pos_info,
                        reason="time_exit",
                    )
                    if exit_signal is not None:
                        signals.append(exit_signal)

        current_utc = self._coerce_utc(current_time)
        cutoff = self.get_intraday_force_close_at(
            current_utc.astimezone(self._session_timezone()).date()
        )
        if cutoff is not None and current_utc >= cutoff:
            for symbol, pos_info in list(self._open_positions.items()):
                if not self._should_force_close_symbol(symbol):
                    continue
                exit_signal = self._make_portfolio_exit_signal(
                    symbol=symbol,
                    portfolio=portfolio,
                    timestamp=current_time,
                    pos_info=pos_info,
                    reason="eod_force_close",
                    time_in_force=self._force_close_time_in_force(symbol),
                )
                if exit_signal is not None:
                    signals.append(exit_signal)
        return signals

    # ── Signal Helpers ────────────────────────────────────────────────────

    def _make_entry_signal(
        self,
        symbol: str,
        quantity: Decimal,
        timestamp: datetime,
        side: OrderSide = OrderSide.BUY,
        order_type: OrderType = OrderType.MARKET,
        time_in_force: TimeInForce = TimeInForce.DAY,
        limit_price: Decimal | None = None,
        stop_price: Decimal | None = None,
        context: dict[str, Any] | None = None,
    ) -> SignalEvent:
        signal_context = dict(context or {})
        protection = self._get_entry_protection()
        existing_protection = signal_context.get("position_protection")
        if isinstance(existing_protection, dict):
            protection = {**protection, **existing_protection}
        if protection:
            signal_context["position_protection"] = protection
        return SignalEvent(
            timestamp=timestamp,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            time_in_force=time_in_force,
            limit_price=limit_price,
            stop_price=stop_price,
            strategy_id=self.strategy_id,
            signal_id=f"{self.strategy_id}_{symbol}_{timestamp.timestamp()}",
            signal_context=signal_context,
        )

    def _make_exit_signal(
        self,
        symbol: str,
        quantity: Decimal,
        timestamp: datetime,
        side: OrderSide = OrderSide.SELL,
        order_type: OrderType = OrderType.MARKET,
        time_in_force: TimeInForce = TimeInForce.DAY,
        limit_price: Decimal | None = None,
        stop_price: Decimal | None = None,
        reason: str = "",
        context: dict[str, Any] | None = None,
    ) -> SignalEvent:
        signal_context = {"exit_reason": reason}
        if context:
            signal_context.update(context)
        return SignalEvent(
            timestamp=timestamp,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            time_in_force=time_in_force,
            limit_price=limit_price,
            stop_price=stop_price,
            strategy_id=self.strategy_id,
            signal_id=f"{self.strategy_id}_{symbol}_exit_{timestamp.timestamp()}",
            signal_context=signal_context,
        )

    def _get_news_filter_score(self, symbol: str) -> float:
        """Return -1.0 to +1.0 news sentiment score for a symbol."""
        return self._sentiment.get(symbol, 0.0)

    def _get_obi(self, symbol: str) -> float | None:
        """Return order book imbalance ratio for a symbol, or None if no book."""
        book = self._order_books.get(symbol)
        return book.imbalance_ratio if book else None
