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

import abc
from collections import defaultdict, deque
from datetime import datetime
from decimal import Decimal
from typing import Any

from core.models.entities import PortfolioSnapshot, UnifiedCandle, UnifiedOrderBook, UnifiedQuote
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
        self._avg_gain: float = 0.0
        self._avg_loss: float = 0.0
        self._count = 0

    def update(self, close: float) -> None:
        if self._prev_close is not None:
            change = close - self._prev_close
            gain = max(change, 0)
            loss = abs(min(change, 0))
            self._count += 1
            if self._count <= self.period:
                self._gains.append(gain)
                self._losses.append(loss)
                if self._count == self.period:
                    self._avg_gain = sum(self._gains) / self.period
                    self._avg_loss = sum(self._losses) / self.period
            else:
                self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
                self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
        self._prev_close = close

    @property
    def value(self) -> float | None:
        if self._count < self.period:
            return None
        if self._avg_loss == 0:
            return 100.0
        rs = self._avg_gain / self._avg_loss
        return 100 - (100 / (1 + rs))

    @property
    def ready(self) -> bool:
        return self._count >= self.period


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
        pass

    # ── Event Handlers (override in subclasses) ───────────────────────────

    def on_bar(self, event: BarEvent) -> list[SignalEvent]:
        """Called on each new OHLCV bar. Return signals or empty list."""
        self._update_bar_indicators(event.candle)
        return []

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

    def on_fill(self, event: FillEvent) -> None:
        """Called when an order is filled. Update open position tracking."""
        symbol = event.symbol
        existing = self._open_positions.get(symbol)
        if event.side == OrderSide.BUY:
            if existing and existing.get("side") == OrderSide.SELL:
                # Covering a short — position is now closed
                del self._open_positions[symbol]
            else:
                # Opening or adding to a long
                self._open_positions[symbol] = {
                    "entry_price": float(event.price),
                    "quantity": float(event.quantity),
                    "entry_time": event.timestamp,
                    "side": OrderSide.BUY,
                }
        elif event.side == OrderSide.SELL:
            if existing and existing.get("side") == OrderSide.BUY:
                # Closing a long — position is now closed
                del self._open_positions[symbol]
            else:
                # Opening a short
                self._open_positions[symbol] = {
                    "entry_price": float(event.price),
                    "quantity": float(event.quantity),
                    "entry_time": event.timestamp,
                    "side": OrderSide.SELL,
                }

    def on_heartbeat(self, event: HeartbeatEvent) -> list[SignalEvent]:
        return []

    def check_time_exits(
        self,
        current_time: datetime,
        portfolio: Any,
    ) -> list[SignalEvent]:
        """Check if any open positions have exceeded max hold time."""
        max_hold_minutes = self.config.get("exit_rules", {}).get(
            "time_exit", {}
        ).get("max_hold_minutes")
        if not max_hold_minutes:
            return []

        signals = []
        for symbol, pos_info in list(self._open_positions.items()):
            entry_time = pos_info.get("entry_time")
            if entry_time and (current_time - entry_time).total_seconds() / 60 >= max_hold_minutes:
                qty = portfolio.open_positions.get(symbol)
                if qty:
                    signals.append(self._make_exit_signal(
                        symbol=symbol,
                        quantity=Decimal(str(qty.quantity)),
                        timestamp=current_time,
                        reason="time_exit",
                    ))
        return signals

    # ── Signal Helpers ────────────────────────────────────────────────────

    def _make_entry_signal(
        self,
        symbol: str,
        quantity: Decimal,
        timestamp: datetime,
        side: OrderSide = OrderSide.BUY,
        order_type: OrderType = OrderType.MARKET,
        limit_price: Decimal | None = None,
        context: dict[str, Any] | None = None,
    ) -> SignalEvent:
        return SignalEvent(
            timestamp=timestamp,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            limit_price=limit_price,
            strategy_id=self.strategy_id,
            signal_id=f"{self.strategy_id}_{symbol}_{timestamp.timestamp()}",
            signal_context=context or {},
        )

    def _make_exit_signal(
        self,
        symbol: str,
        quantity: Decimal,
        timestamp: datetime,
        side: OrderSide = OrderSide.SELL,
        order_type: OrderType = OrderType.MARKET,
        limit_price: Decimal | None = None,
        reason: str = "",
    ) -> SignalEvent:
        return SignalEvent(
            timestamp=timestamp,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            limit_price=limit_price,
            strategy_id=self.strategy_id,
            signal_id=f"{self.strategy_id}_{symbol}_exit_{timestamp.timestamp()}",
            signal_context={"exit_reason": reason},
        )

    def _get_news_filter_score(self, symbol: str) -> float:
        """Return -1.0 to +1.0 news sentiment score for a symbol."""
        return self._sentiment.get(symbol, 0.0)

    def _get_obi(self, symbol: str) -> float | None:
        """Return order book imbalance ratio for a symbol, or None if no book."""
        book = self._order_books.get(symbol)
        return book.imbalance_ratio if book else None
