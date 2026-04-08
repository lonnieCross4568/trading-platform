"""
AlgoTrade AI — Event-Driven Backtest Engine

Design principles:
  - Strict time ordering via a min-heap event queue
  - No look-ahead bias: strategy only sees data up to current event timestamp
  - Pluggable execution model (slippage, fees, partial fills)
  - Realistic portfolio simulation (cash, margin, commissions)
  - All strategy state is scoped to the backtest run (no shared state)
"""
from __future__ import annotations

import dataclasses
import heapq
import logging
import math
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from decimal import ROUND_DOWN, Decimal
from typing import TYPE_CHECKING, Any

from core.audit import make_audit_entry
from core.models.entities import (
    AuditLogEntry,
    BacktestConfig,
    BacktestJob,
    BacktestResult,
    BacktestStatus,
    TradeRecord,
)
from core.models.events import (
    BarEvent,
    BaseEvent,
    DepthEvent,
    EventType,
    FillEvent,
    HeartbeatEvent,
    NewsEvent,
    QuoteEvent,
    SignalEvent,
    TickEvent,
)
from core.models.enums import OrderSide, OrderType, TimeInForce
from .execution_model import ExecutionModel, ExecutionModelConfig
from .metrics import MetricsCalculator
from .portfolio import BacktestPortfolio
from ..risk.engine import RiskEngine, get_scaling_tier
from ..strategy.base import BaseStrategy

if TYPE_CHECKING:
    from ..strategy.base import BaseStrategy

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class _PendingTwapOrder:
    symbol: str
    side: OrderSide
    strategy_id: str
    time_in_force: TimeInForce
    parent_signal_id: str
    total_quantity: Decimal
    remaining_quantity: Decimal
    total_slices: int
    next_slice_index: int
    created_at: datetime
    signal_context: dict[str, Any]

    @property
    def dispatched_slices(self) -> int:
        return self.next_slice_index - 1

    @property
    def slices_remaining_to_dispatch(self) -> int:
        return max(self.total_slices - self.dispatched_slices, 0)


class BacktestEngine:
    """
    Orchestrates a complete backtest run:
      1. Loads historical data from feeds
      2. Pushes events into a time-ordered queue
      3. Routes events to strategy + execution model
      4. Tracks portfolio state
      5. Computes final performance metrics
    """

    def __init__(
        self,
        strategy: "BaseStrategy",
        config: BacktestConfig,
        execution_config: ExecutionModelConfig | None = None,
        preloaded_bars: "dict[str, list] | None" = None,
        risk_engine: "RiskEngine | None" = None,
        initialize_strategy: bool = True,
    ) -> None:
        self.strategy = strategy
        self.config = config
        self.execution_model = ExecutionModel(
            execution_config or self._build_execution_config(config)
        )
        self.portfolio = BacktestPortfolio(
            initial_cash=config.initial_capital,
        )
        self.risk_engine = risk_engine
        self._initialize_strategy = initialize_strategy
        self.metrics_calc = MetricsCalculator()
        # Heap entries are (timestamp, seq, event) — seq prevents cross-type comparisons
        self._event_queue: list[tuple] = []
        self._seq = 0
        self._bar_count = 0
        self._warm_up_done = False
        self._warm_up_target = config.warm_up_periods
        self._all_bars: dict[str, list[UnifiedCandle]] = {}  # symbol → sorted bars (noqa)
        strategy_config = getattr(strategy, "config", {})
        if not isinstance(strategy_config, dict):
            strategy_config = {}
        self._context_symbols = self._resolve_context_symbols()
        self._context_symbol_set = set(self._context_symbols)
        corr_window = int(strategy_config.get("correlation_window", 60))
        self._correlation_window = max(corr_window, 5)
        self._close_history: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=self._correlation_window + 1)
        )
        self._preloaded_bars = preloaded_bars
        self._strategy_error_count: int = 0
        self.audit_log: list[AuditLogEntry] = []
        self._audit_user_id = None
        self._pending_twap_orders: dict[str, _PendingTwapOrder] = {}
        # Most-recent bar event per symbol — used so signals for symbol A that
        # are generated on symbol B's bar event are still filled at A's price.
        self._last_bar_event: dict[str, BarEvent] = {}
        # Abort the run if the strategy raises this many consecutive exceptions.
        # Prevents silently producing a zero-trade result when the strategy is broken.
        self._strategy_error_limit: int = 10

    # ── Public API ─────────────────────────────────────────────────────────

    async def run(self, job: BacktestJob) -> BacktestResult:
        """Execute the full backtest and return results."""
        logger.info("Starting backtest %s for strategy version %s", job.id, job.strategy_version_id)
        start_time = datetime.now(timezone.utc)
        self._audit_user_id = job.user_id

        try:
            # 1. Load all data feeds and populate the event queue
            await self._load_data()

            # 2. Initialize strategy with backtest context unless this engine
            # is resuming from a pre-primed strategy state (walk-forward OOS fold).
            if self._initialize_strategy:
                self.strategy.initialize(
                    symbols=self.config.symbols,
                    initial_capital=self.config.initial_capital,
                    is_backtest=True,
                )
            # Wire risk engine into the strategy so realized P&L from fills
            # flows back to the risk engine's daily_pnl tracker (RISK-03).
            if self.risk_engine is not None:
                self.strategy.risk_engine = self.risk_engine

            # 3. Process events in chronological order
            heapq.heapify(self._event_queue)
            warm_up_count: dict[str, int] = {sym: 0 for sym in self.config.symbols}

            while self._event_queue:
                _, _, event = heapq.heappop(self._event_queue)
                await self._process_event(event, warm_up_count)

                # Snapshot portfolio on bar events
                if (
                    event.event_type == EventType.BAR
                    and event.candle.symbol not in self._context_symbol_set  # type: ignore[attr-defined]
                ):
                    self.portfolio.take_snapshot(event.timestamp)

            # 4. Close any open positions at last price
            self._cancel_all_pending_twap_orders(
                reason="backtest_end",
                timestamp=datetime.now(timezone.utc).replace(tzinfo=None),
            )
            self._close_all_open_positions()

            # 5. Compute metrics
            result = self.metrics_calc.compute(
                job=job,
                portfolio=self.portfolio,
                config=self.config,
            )

            logger.info(
                "Backtest %s completed: %.1f%% return, Sharpe %.2f, %d trades",
                job.id,
                result.metrics.total_return_pct,
                result.metrics.sharpe_ratio,
                result.metrics.total_trades,
            )
            return result

        except Exception as exc:
            logger.exception("Backtest %s failed", job.id)
            raise

    # ── Event Loading ─────────────────────────────────────────────────────

    async def _load_data(self) -> None:
        """
        Load historical data from configured feeds and push to event queue.
        When preloaded_bars is provided (optimizer path), skip Alpaca I/O.
        All timestamps are strictly UTC to prevent look-ahead.
        """
        if self.config.use_level2:
            logger.warning(
                "use_level2=True has no effect in backtests — order book snapshots "
                "are not available from historical feeds. L2 confirmation gates will "
                "never fire and all entries will be treated as confirmed. "
                "Set use_level2=False to suppress this warning."
            )
        if self._preloaded_bars is not None:
            missing_trading_symbols = [
                symbol for symbol in self.config.symbols if symbol not in self._preloaded_bars
            ]
            if missing_trading_symbols:
                raise ValueError(
                    f"Missing preloaded bars for symbol(s): {', '.join(missing_trading_symbols)}"
                )

            empty_symbols = [s for s in self.config.symbols if not self._preloaded_bars.get(s)]
            if empty_symbols:
                raise ValueError(
                    f"Zero bars returned for symbol(s): {', '.join(empty_symbols)}. "
                    "Check symbol names, date range, and data provider."
                )
            missing_context_symbols = [
                symbol for symbol in self._context_symbols if symbol not in self._preloaded_bars
            ]
            if missing_context_symbols:
                logger.warning(
                    "Cross-asset context symbols missing from preloaded bars; "
                    "features will fall back to neutral values for: %s",
                    ", ".join(missing_context_symbols),
                )

            for symbol in self._ordered_loaded_symbols(self._preloaded_bars):
                bars = self._preloaded_bars.get(symbol, [])
                if not bars:
                    continue
                logger.info("Using %d preloaded bars for %s", len(bars), symbol)
                for bar in bars:
                    e = BarEvent(timestamp=bar.timestamp, candle=bar)
                    heapq.heappush(self._event_queue, (e.timestamp, self._seq, e))
                    self._seq += 1
            trading_bars = {
                symbol: self._preloaded_bars[symbol]
                for symbol in self.config.symbols
                if symbol in self._preloaded_bars
            }
            self._schedule_intraday_force_close_heartbeats(trading_bars)
            return

        from .data_feeds.alpaca_feed import AlpacaHistoricalFeed

        feed = AlpacaHistoricalFeed()
        start = datetime.fromisoformat(f"{self.config.start_date}T00:00:00+00:00")
        end = datetime.fromisoformat(f"{self.config.end_date}T23:59:59+00:00")

        loaded: dict[str, list] = {}
        for symbol in self._ordered_loaded_symbols():
            bars = await feed.get_bars(
                symbol=symbol,
                timeframe=self.config.data_granularity,
                start=start,
                end=end,
            )
            loaded[symbol] = bars
            logger.info("Loaded %d bars for %s", len(bars), symbol)

        empty_symbols = [s for s in self.config.symbols if not loaded.get(s)]
        if empty_symbols:
            raise ValueError(
                f"Zero bars returned for symbol(s): {', '.join(empty_symbols)}. "
                "Check symbol names, date range, and data provider."
            )

        for symbol in self._ordered_loaded_symbols(loaded):
            bars = loaded.get(symbol, [])
            if not bars:
                if symbol in self._context_symbol_set:
                    logger.warning(
                        "No historical bars found for cross-asset context symbol %s; "
                        "context features will fall back to neutral values",
                        symbol,
                    )
                continue
            for bar in bars:
                e = BarEvent(timestamp=bar.timestamp, candle=bar)
                heapq.heappush(self._event_queue, (e.timestamp, self._seq, e))
                self._seq += 1

            if self.config.use_level2 and symbol not in self._context_symbol_set:
                depth_snapshots = await feed.get_orderbook_snapshots(symbol, start, end)
                for snap in depth_snapshots:
                    e = DepthEvent(timestamp=snap.timestamp, book=snap)
                    heapq.heappush(self._event_queue, (e.timestamp, self._seq, e))
                    self._seq += 1

        # Add heartbeats for time-based exit checking (once per bar interval)
        # Force-close cutoffs need deterministic time events even when there is
        # no bar exactly at the liquidation timestamp (e.g. 30m bars vs 15:55 ET).
        trading_bars = {symbol: loaded[symbol] for symbol in self.config.symbols if symbol in loaded}
        self._schedule_intraday_force_close_heartbeats(trading_bars)

    def _resolve_context_symbols(self) -> list[str]:
        resolver = getattr(self.strategy, "get_context_symbols", None)
        if not callable(resolver):
            return []

        resolved = resolver(list(self.config.symbols))
        if not isinstance(resolved, list):
            return []

        seen: set[str] = set()
        context_symbols: list[str] = []
        trading_symbol_set = set(self.config.symbols)
        for raw_symbol in resolved:
            if not isinstance(raw_symbol, str):
                continue
            symbol = raw_symbol.strip()
            if not symbol or symbol in trading_symbol_set or symbol in seen:
                continue
            seen.add(symbol)
            context_symbols.append(symbol)
        return context_symbols

    def _ordered_loaded_symbols(self, loaded: dict[str, list] | None = None) -> list[str]:
        ordered_symbols = list(self._context_symbols) + list(self.config.symbols)
        if loaded is None:
            return ordered_symbols

        seen = set(ordered_symbols)
        for symbol in loaded:
            if symbol in seen:
                continue
            ordered_symbols.append(symbol)
            seen.add(symbol)
        return ordered_symbols

    def _schedule_intraday_force_close_heartbeats(self, bars_by_symbol: dict[str, list]) -> None:
        cutoff_resolver = getattr(type(self.strategy), "get_intraday_force_close_at", None)
        if not callable(cutoff_resolver):
            return

        scheduled: set[datetime] = set()
        for bars in bars_by_symbol.values():
            for bar in bars:
                cutoff_at = self.strategy.get_intraday_force_close_at(bar.timestamp.date())
                if cutoff_at is None:
                    continue
                if cutoff_at.tzinfo is not None:
                    cutoff_at = cutoff_at.astimezone(timezone.utc).replace(tzinfo=None)
                else:
                    cutoff_at = cutoff_at.replace(tzinfo=None)
                if cutoff_at in scheduled:
                    continue
                scheduled.add(cutoff_at)
                heartbeat = HeartbeatEvent(
                    timestamp=cutoff_at,
                    source="intraday_force_close",
                )
                heapq.heappush(self._event_queue, (heartbeat.timestamp, self._seq, heartbeat))
                self._seq += 1

    @staticmethod
    def _build_execution_config(config: BacktestConfig) -> ExecutionModelConfig:
        execution_config = ExecutionModelConfig()
        BacktestEngine._apply_commission_model_config(
            execution_config,
            getattr(config, "commission_model", execution_config.fee_model),
        )
        BacktestEngine._apply_slippage_model_config(
            execution_config,
            getattr(config, "slippage_model", execution_config.slippage_model),
        )
        execution_config.twap_enabled = bool(getattr(config, "twap_enabled", False))
        execution_config.twap_slices = max(2, int(getattr(config, "twap_slices", execution_config.twap_slices)))
        execution_config.twap_min_order_volume_pct = max(
            0.0,
            float(
                getattr(
                    config,
                    "twap_min_order_volume_pct",
                    execution_config.twap_min_order_volume_pct,
                )
            ),
        )
        return execution_config

    @staticmethod
    def _apply_commission_model_config(
        execution_config: ExecutionModelConfig,
        commission_model: Any,
    ) -> None:
        raw = str(commission_model or "").strip().lower()
        if not raw:
            return

        if raw == "zero":
            execution_config.fee_model = "zero"
            execution_config.fee_per_share = Decimal("0")
            execution_config.fee_min_per_order = Decimal("0")
            execution_config.maker_fee_bps = 0.0
            execution_config.taker_fee_bps = 0.0
            return

        if raw == "per_share":
            execution_config.fee_model = "per_share"
            execution_config.fee_per_share = Decimal("0.005")
            execution_config.fee_min_per_order = Decimal("0")
            return

        if raw.startswith("per_share_"):
            per_share_str = raw.partition("per_share_")[2]
            try:
                per_share = Decimal(per_share_str)
            except Exception:
                logger.warning(
                    "Unknown backtest commission_model=%r; falling back to %s",
                    commission_model,
                    execution_config.fee_model,
                )
                return
            if per_share < 0:
                logger.warning(
                    "Negative per-share commission %r is invalid; keeping existing execution config",
                    commission_model,
                )
                return
            execution_config.fee_model = "per_share"
            execution_config.fee_per_share = per_share
            execution_config.fee_min_per_order = Decimal("0")
            return

        if raw == "percentage":
            execution_config.fee_model = "maker_taker"
            # Safest assumption: use a symmetric 10bps notional commission when
            # the UI requests a generic percentage model but does not provide a
            # specific rate.
            execution_config.maker_fee_bps = 10.0
            execution_config.taker_fee_bps = 10.0
            execution_config.fee_min_per_order = Decimal("0")
            return

        if raw.startswith("percentage_") and raw.endswith("bps"):
            bps_str = raw[len("percentage_"):-3]
            try:
                bps = float(bps_str)
            except ValueError:
                logger.warning(
                    "Unknown backtest commission_model=%r; falling back to %s",
                    commission_model,
                    execution_config.fee_model,
                )
                return
            if bps < 0:
                logger.warning(
                    "Negative percentage commission %r is invalid; keeping existing execution config",
                    commission_model,
                )
                return
            execution_config.fee_model = "maker_taker"
            execution_config.maker_fee_bps = bps
            execution_config.taker_fee_bps = bps
            execution_config.fee_min_per_order = Decimal("0")
            return

        logger.warning(
            "Unknown backtest commission_model=%r; falling back to %s",
            commission_model,
            execution_config.fee_model,
        )

    @staticmethod
    def _apply_slippage_model_config(
        execution_config: ExecutionModelConfig,
        slippage_model: Any,
    ) -> None:
        raw = str(slippage_model or "").strip().lower()
        if not raw:
            return

        if raw == "zero":
            execution_config.slippage_model = "fixed_bps"
            execution_config.slippage_fixed_bps = 0.0
            execution_config.equity_slippage_bps = 0.0
            execution_config.crypto_slippage_bps = 0.0
            execution_config.equity_half_spread_bps = 0.0
            execution_config.crypto_half_spread_bps = 0.0
            return

        if raw in {"fixed_bps", "fixed"}:
            execution_config.slippage_model = "fixed_bps"
            return

        if raw.startswith("fixed_") and raw.endswith("bps"):
            bps_str = raw[len("fixed_"):-3]
            try:
                bps = float(bps_str)
            except ValueError:
                logger.warning(
                    "Unknown backtest slippage_model=%r; falling back to %s",
                    slippage_model,
                    execution_config.slippage_model,
                )
                return
            if bps < 0:
                logger.warning(
                    "Negative fixed slippage %r is invalid; keeping existing execution config",
                    slippage_model,
                )
                return
            execution_config.slippage_model = "fixed_bps"
            execution_config.slippage_fixed_bps = bps
            execution_config.equity_slippage_bps = bps
            execution_config.crypto_slippage_bps = bps
            return

        if raw in {"market_impact", "volume_impact"}:
            execution_config.slippage_model = "volume_impact"
            return

        if raw in {"atr", "atr_based"}:
            execution_config.slippage_model = "atr_based"
            return

        logger.warning(
            "Unknown backtest slippage_model=%r; falling back to %s",
            slippage_model,
            execution_config.slippage_model,
        )

    @staticmethod
    def _minimum_order_quantity(symbol: str) -> Decimal:
        return Decimal("0.00000001") if "/" in symbol else Decimal("1")

    @classmethod
    def _quantize_order_quantity(cls, symbol: str, quantity: Decimal) -> Decimal:
        return quantity.quantize(cls._minimum_order_quantity(symbol), rounding=ROUND_DOWN)

    @staticmethod
    def _sum_fill_quantities(fills: list[FillEvent]) -> Decimal:
        total = Decimal("0")
        for fill in fills:
            total += fill.quantity
        return total

    @staticmethod
    def _is_exit_signal(signal: SignalEvent) -> bool:
        return bool(signal.signal_context.get("exit_reason")) or signal.strategy_id == "risk_stop"

    @staticmethod
    def _is_twap_child_signal(signal: SignalEvent) -> bool:
        return bool(signal.signal_context.get("twap_child"))

    def _is_twap_eligible_signal(self, signal: SignalEvent, event: BaseEvent) -> bool:
        if not self.execution_model.cfg.twap_enabled:
            return False
        if event.event_type != EventType.BAR:
            return False
        if signal.order_type != OrderType.MARKET:
            return False
        if self._is_exit_signal(signal) or self._is_twap_child_signal(signal):
            return False
        if signal.symbol in self._pending_twap_orders:
            return False

        order_quantity = self._quantize_order_quantity(signal.symbol, signal.quantity)
        if order_quantity <= 0:
            return False

        bar_event: BarEvent = event  # type: ignore[assignment]
        bar_volume = float(bar_event.candle.volume)
        if bar_volume <= 0:
            return False

        order_volume_pct = float(order_quantity) / bar_volume * 100.0
        if order_volume_pct < self.execution_model.cfg.twap_min_order_volume_pct:
            return False

        minimum_quantity = self._minimum_order_quantity(signal.symbol)
        max_slices_by_size = int(order_quantity / minimum_quantity)
        if max_slices_by_size < 2:
            return False
        return True

    def _register_twap_parent(self, signal: SignalEvent) -> bool:
        if signal.symbol in self._pending_twap_orders:
            return False

        order_quantity = self._quantize_order_quantity(signal.symbol, signal.quantity)
        minimum_quantity = self._minimum_order_quantity(signal.symbol)
        max_slices_by_size = int(order_quantity / minimum_quantity)
        total_slices = min(self.execution_model.cfg.twap_slices, max_slices_by_size)
        if order_quantity <= 0 or total_slices < 2:
            return False

        parent_signal_id = signal.signal_id or f"{signal.strategy_id}_{signal.symbol}_{signal.timestamp.timestamp()}"
        parent_context = dict(signal.signal_context)
        parent_context.setdefault("execution_algorithm", "twap")
        parent_context.setdefault("twap_parent_signal_id", parent_signal_id)
        self._pending_twap_orders[signal.symbol] = _PendingTwapOrder(
            symbol=signal.symbol,
            side=signal.side,
            strategy_id=signal.strategy_id,
            time_in_force=signal.time_in_force,
            parent_signal_id=parent_signal_id,
            total_quantity=order_quantity,
            remaining_quantity=order_quantity,
            total_slices=total_slices,
            next_slice_index=1,
            created_at=signal.timestamp,
            signal_context=parent_context,
        )
        self._append_audit_event(
            entity_type="order",
            entity_id=parent_signal_id,
            action="twap_registered",
            new_value={
                "symbol": signal.symbol,
                "side": signal.side.value,
                "quantity": float(order_quantity),
                "total_slices": total_slices,
                "strategy_id": signal.strategy_id,
            },
        )
        return True

    def _cancel_pending_twap_order(self, symbol: str, *, reason: str, timestamp: datetime) -> None:
        pending = self._pending_twap_orders.pop(symbol, None)
        if pending is None:
            return
        logger.debug(
            "Cancelled pending TWAP order for %s at %s: %s (remaining=%s, dispatched=%d/%d)",
            symbol,
            timestamp,
            reason,
            pending.remaining_quantity,
            pending.dispatched_slices,
            pending.total_slices,
        )
        self._append_audit_event(
            entity_type="order",
            entity_id=pending.parent_signal_id,
            action="twap_cancelled",
            new_value={
                "symbol": symbol,
                "reason": reason,
                "remaining_quantity": float(pending.remaining_quantity),
                "dispatched_slices": pending.dispatched_slices,
                "total_slices": pending.total_slices,
                "cancelled_at": timestamp.isoformat(),
            },
        )

    def _cancel_all_pending_twap_orders(self, *, reason: str, timestamp: datetime) -> None:
        for symbol in list(self._pending_twap_orders.keys()):
            self._cancel_pending_twap_order(symbol, reason=reason, timestamp=timestamp)

    def _cancel_pending_twap_orders_for_exit_signals(
        self,
        signals: list[SignalEvent],
        *,
        timestamp: datetime,
    ) -> None:
        for signal in signals:
            if not self._is_exit_signal(signal):
                continue
            if signal.symbol in self._pending_twap_orders:
                self._cancel_pending_twap_order(
                    signal.symbol,
                    reason="exit_signal",
                    timestamp=timestamp,
                )

    def _drop_duplicate_entry_signals_for_pending_twap(
        self,
        signals: list[SignalEvent],
    ) -> list[SignalEvent]:
        filtered: list[SignalEvent] = []
        for signal in signals:
            if (
                signal.symbol in self._pending_twap_orders
                and not self._is_exit_signal(signal)
                and not self._is_twap_child_signal(signal)
            ):
                logger.debug(
                    "Dropped new entry signal for %s while TWAP parent %s is still active",
                    signal.symbol,
                    self._pending_twap_orders[signal.symbol].parent_signal_id,
                )
                continue
            filtered.append(signal)
        return filtered

    def _compute_next_twap_slice_quantity(self, pending: _PendingTwapOrder) -> Decimal:
        if pending.remaining_quantity <= 0:
            return Decimal("0")

        slices_remaining = pending.slices_remaining_to_dispatch
        if slices_remaining <= 1:
            return self._quantize_order_quantity(pending.symbol, pending.remaining_quantity)

        raw_slice = pending.remaining_quantity / Decimal(str(slices_remaining))
        slice_qty = self._quantize_order_quantity(pending.symbol, raw_slice)
        minimum_quantity = self._minimum_order_quantity(pending.symbol)
        if slice_qty < minimum_quantity:
            return Decimal("0")
        return min(slice_qty, pending.remaining_quantity)

    def _build_pending_twap_slice_signals(
        self,
        event: BarEvent,
        signals: list[SignalEvent],
    ) -> list[SignalEvent]:
        pending = self._pending_twap_orders.get(event.candle.symbol)
        if pending is None:
            return []
        if pending.slices_remaining_to_dispatch <= 0 or pending.remaining_quantity <= 0:
            self._cancel_pending_twap_order(
                pending.symbol,
                reason="slices_exhausted",
                timestamp=event.timestamp,
            )
            return []
        if any(self._is_exit_signal(signal) for signal in signals if signal.symbol == pending.symbol):
            return []

        slice_quantity = self._compute_next_twap_slice_quantity(pending)
        if slice_quantity <= 0:
            self._cancel_pending_twap_order(
                pending.symbol,
                reason="insufficient_remaining_quantity",
                timestamp=event.timestamp,
            )
            return []

        slice_index = pending.next_slice_index
        pending.next_slice_index += 1
        child_context = dict(pending.signal_context)
        child_context.update(
            {
                "execution_algorithm": "twap",
                "twap_child": True,
                "twap_parent_signal_id": pending.parent_signal_id,
                "twap_total_quantity": float(pending.total_quantity),
                "twap_total_slices": pending.total_slices,
                "twap_slice_index": slice_index,
                "twap_slice_quantity": float(slice_quantity),
                "twap_remaining_quantity_before_slice": float(pending.remaining_quantity),
            }
        )
        return [
            SignalEvent(
                timestamp=event.timestamp,
                symbol=pending.symbol,
                side=pending.side,
                order_type=OrderType.MARKET,
                quantity=slice_quantity,
                time_in_force=pending.time_in_force,
                strategy_id=pending.strategy_id,
                signal_id=f"{pending.parent_signal_id}_slice_{slice_index}",
                signal_context=child_context,
            )
        ]

    def _reconcile_twap_child_signal(
        self,
        signal: SignalEvent,
        fills: list[FillEvent],
        *,
        timestamp: datetime,
    ) -> None:
        parent_id = str(signal.signal_context.get("twap_parent_signal_id") or "")
        if not parent_id:
            return

        pending = self._pending_twap_orders.get(signal.symbol)
        if pending is None or pending.parent_signal_id != parent_id:
            return

        filled_quantity = self._sum_fill_quantities(fills)
        if filled_quantity > 0:
            pending.remaining_quantity = max(
                Decimal("0"),
                pending.remaining_quantity - filled_quantity,
            )

        minimum_quantity = self._minimum_order_quantity(pending.symbol)
        if pending.remaining_quantity < minimum_quantity:
            pending.remaining_quantity = Decimal("0")
            self._pending_twap_orders.pop(pending.symbol, None)
            return

        if pending.slices_remaining_to_dispatch <= 0:
            self._cancel_pending_twap_order(
                pending.symbol,
                reason="slices_exhausted",
                timestamp=timestamp,
            )

    # ── Event Processing ──────────────────────────────────────────────────

    async def _process_event(
        self,
        event: BaseEvent,
        warm_up_count: dict[str, int],
    ) -> None:
        """Route event to appropriate handlers."""

        if event.event_type == EventType.FILL:
            fill_event: FillEvent = event  # type: ignore
            self.portfolio.apply_fill(fill_event)
            self.strategy.on_fill(fill_event)
            self._append_audit_event(
                entity_type="fill",
                entity_id=str(fill_event.fill.id) if fill_event.fill else str(fill_event.order_id),
                action="fill_received",
                new_value={
                    "symbol": fill_event.symbol,
                    "side": fill_event.side,
                    "quantity": fill_event.quantity,
                    "price": fill_event.price,
                    "commission": fill_event.commission,
                    "exit_reason": fill_event.signal_context.get("exit_reason"),
                    "order_id": fill_event.order_id,
                },
            )
            return

        # Update portfolio mark-to-market
        if event.event_type == EventType.BAR:
            bar_event: BarEvent = event  # type: ignore
            sym = bar_event.candle.symbol
            if sym in self._context_symbol_set:
                self._close_history[sym].append(float(bar_event.candle.close))
                await self._safe_call(self.strategy.on_context_bar, bar_event)
                return

            self.portfolio.update_price(sym, bar_event.candle.close, bar_event.timestamp)
            self.strategy.current_equity = self.portfolio.equity
            self._close_history[sym].append(float(bar_event.candle.close))
            self._last_bar_event[sym] = bar_event

            # Track warm-up
            warm_up_count[sym] = warm_up_count.get(sym, 0) + 1
            if not self._warm_up_done:
                if all(v >= self._warm_up_target for v in warm_up_count.values()):
                    self._warm_up_done = True
                    logger.debug("Warm-up complete at %s", event.timestamp)
                else:
                    # Pass bar to strategy for indicator updates but don't allow signals
                    self.strategy._update_indicators(bar_event)
                    return

        # Route to strategy handlers
        signals: list[SignalEvent] = []
        if event.event_type == EventType.BAR:
            signals = await self._safe_call(self.strategy.on_bar, event)
        elif event.event_type == EventType.TICK:
            signals = await self._safe_call(self.strategy.on_tick, event)
        elif event.event_type == EventType.QUOTE:
            signals = await self._safe_call(self.strategy.on_quote, event)
        elif event.event_type == EventType.DEPTH:
            signals = await self._safe_call(self.strategy.on_depth, event)
        elif event.event_type == EventType.NEWS:
            signals = await self._safe_call(self.strategy.on_news, event)
        elif event.event_type == EventType.HEARTBEAT:
            signals = await self._safe_call(self.strategy.on_heartbeat, event)

        # Check for time-based exits from open positions
        time_exit_signals = self.strategy.check_time_exits(event.timestamp, self.portfolio)
        signals.extend(time_exit_signals)

        # Check for stop/take-profit triggers
        if event.event_type == EventType.BAR:
            stop_signals = self.portfolio.check_stop_triggers(
                bar_event.candle.symbol,
                bar_event.candle.high,
                bar_event.candle.low,
                bar_event.candle.close,
                event.timestamp,
            )
            signals.extend(stop_signals)

        # Deduplicate exit signals: strategy on_bar(), check_time_exits(), and
        # portfolio.check_stop_triggers() can all fire for the same bar.  If
        # more than one exit signal is emitted for the same symbol, processing
        # all of them queues multiple fills.  The first fill closes the
        # position; the second fill arrives to find no open position and
        # silently opens an unintended short (or long) via apply_fill's
        # "no existing position" branch.
        # Rule: strategy signals (which carry the correct LIMIT/STOP order
        # type) take priority.  Portfolio stop signals (strategy_id="risk_stop")
        # are kept only if the strategy produced no exit for that symbol.
        _seen_exit_symbols: set[str] = set()
        deduped: list[SignalEvent] = []
        for _sig in signals:
            if _sig.signal_context.get("exit_reason") or _sig.strategy_id == "risk_stop":
                if _sig.symbol in _seen_exit_symbols:
                    logger.debug(
                        "Dropping duplicate exit signal for %s (exit_reason=%r) on bar %s",
                        _sig.symbol,
                        _sig.signal_context.get("exit_reason"),
                        event.timestamp,
                    )
                    continue
                _seen_exit_symbols.add(_sig.symbol)
            deduped.append(_sig)
        signals = deduped

        # Shared intraday entry-window filter. This mirrors the strategy-level
        # helper so custom strategies that emit raw entry signals still respect
        # blocked open/close periods in backtests.
        if isinstance(self.strategy, BaseStrategy):
            signals = self.strategy._filter_entry_signals(signals, event.timestamp)

        self._cancel_pending_twap_orders_for_exit_signals(signals, timestamp=event.timestamp)
        if event.event_type == EventType.BAR:
            signals.extend(self._build_pending_twap_slice_signals(bar_event, signals))
        signals = self._drop_duplicate_entry_signals_for_pending_twap(signals)

        # Run signals through risk engine before execution (when wired in).
        # Build minimal market_data from the current bar so price-based checks
        # (min_notional, symbol_exposure) have a reference price.
        # Fields not available in backtests (sector, avg_daily_volume, spread_bps)
        # are intentionally omitted — each check gracefully skips when absent.
        if self.risk_engine is not None and signals:
            scaling_tier = get_scaling_tier(self.portfolio.equity)
            filtered: list[SignalEvent] = []
            for signal in signals:
                market_data = self._build_market_data(signal, event)
                result = self.risk_engine.check_signal(
                    signal=signal,
                    portfolio=self.portfolio,
                    market_data=market_data,
                    news_sentiment={},
                    scaling_tier=scaling_tier,
                )
                if not result.allowed:
                    if self._is_twap_child_signal(signal):
                        self._cancel_pending_twap_order(
                            signal.symbol,
                            reason="twap_slice_risk_blocked",
                            timestamp=event.timestamp,
                        )
                    self._append_audit_event(
                        entity_type="signal",
                        entity_id=signal.signal_id or f"{signal.symbol}:{event.timestamp.isoformat()}",
                        action="risk_blocked",
                        new_value={
                            "symbol": signal.symbol,
                            "side": signal.side,
                            "quantity": signal.quantity,
                            "order_type": signal.order_type,
                            "blocked_reason": result.blocked_reason,
                            "risk_event_type": result.risk_event_type,
                        },
                    )
                    logger.debug(
                        "Risk engine blocked signal for %s: %s",
                        signal.symbol,
                        result.blocked_reason,
                    )
                    continue
                if result.adjusted_quantity is not None:
                    # Replace signal with adjusted quantity (creates a shallow copy)
                    signal = dataclasses.replace(signal, quantity=result.adjusted_quantity)
                    if signal.quantity <= 0:
                        if self._is_twap_child_signal(signal):
                            self._cancel_pending_twap_order(
                                signal.symbol,
                                reason="twap_slice_zero_quantity",
                                timestamp=event.timestamp,
                            )
                        continue
                filtered.append(signal)
            signals = filtered

        # Process signals through execution model
        enriched_signals = [self._enrich_signal_for_event(signal, event) for signal in signals]
        pair_groups: dict[str, list[SignalEvent]] = defaultdict(list)
        for signal in enriched_signals:
            pair_group_key = self._pair_entry_group_key(signal)
            if pair_group_key:
                pair_groups[pair_group_key].append(signal)

        processed_pair_groups: set[str] = set()
        for signal in enriched_signals:
            pair_group_key = self._pair_entry_group_key(signal)
            if pair_group_key and len(pair_groups.get(pair_group_key, [])) >= 2:
                if pair_group_key in processed_pair_groups:
                    continue
                processed_pair_groups.add(pair_group_key)
                grouped_signals = pair_groups[pair_group_key]
                for grouped_signal in grouped_signals:
                    self._append_audit_event(
                        entity_type="order",
                        entity_id=grouped_signal.signal_id or f"{grouped_signal.symbol}:{event.timestamp.isoformat()}",
                        action="order_submitted",
                        new_value={
                            "symbol": grouped_signal.symbol,
                            "side": grouped_signal.side,
                            "quantity": grouped_signal.quantity,
                            "order_type": grouped_signal.order_type,
                            "limit_price": grouped_signal.limit_price,
                            "stop_price": grouped_signal.stop_price,
                            "time_in_force": grouped_signal.time_in_force,
                            "signal_context": grouped_signal.signal_context,
                        },
                    )
                fills = self.execution_model.process_pair_entry_signals(
                    signals=grouped_signals,
                    portfolio=self.portfolio,
                    current_bars={
                        grouped_signal.symbol: self._current_bar_for_signal(grouped_signal, event)
                        for grouped_signal in grouped_signals
                    },
                    timestamp=event.timestamp,
                )
                for fill in fills:
                    heapq.heappush(self._event_queue, (fill.timestamp, self._seq, fill))
                    self._seq += 1
                continue

            if self._is_twap_eligible_signal(signal, event):
                if self._register_twap_parent(signal):
                    continue
            self._append_audit_event(
                entity_type="order",
                entity_id=signal.signal_id or f"{signal.symbol}:{event.timestamp.isoformat()}",
                action="order_submitted",
                new_value={
                    "symbol": signal.symbol,
                    "side": signal.side,
                    "quantity": signal.quantity,
                    "order_type": signal.order_type,
                    "limit_price": signal.limit_price,
                    "stop_price": signal.stop_price,
                    "time_in_force": signal.time_in_force,
                    "signal_context": signal.signal_context,
                },
            )
            fills = self.execution_model.process_signal(
                signal=signal,
                portfolio=self.portfolio,
                current_bar=self._current_bar_for_signal(signal, event),
                timestamp=event.timestamp,
            )
            if self._is_twap_child_signal(signal):
                self._reconcile_twap_child_signal(signal, fills, timestamp=event.timestamp)
            for fill in fills:
                heapq.heappush(self._event_queue, (fill.timestamp, self._seq, fill))
                self._seq += 1

    def _enrich_signal_for_event(self, signal: SignalEvent, event: BaseEvent) -> SignalEvent:
        if event.event_type != EventType.BAR:
            return signal

        candle = event.candle  # type: ignore[attr-defined]
        signal_context = dict(signal.signal_context)
        signal_context.setdefault("trigger_bar_open", float(candle.open))
        signal_context.setdefault("trigger_bar_high", float(candle.high))
        signal_context.setdefault("trigger_bar_low", float(candle.low))
        signal_context.setdefault("trigger_bar_close", float(candle.close))
        signal_context.setdefault("trigger_bar_volume", float(candle.volume))
        return dataclasses.replace(signal, signal_context=signal_context)

    @staticmethod
    def _pair_entry_group_key(signal: SignalEvent) -> str | None:
        if signal.signal_context.get("exit_reason"):
            return None
        if signal.signal_context.get("pair_action") != "entry":
            return None
        pair_id = signal.signal_context.get("pair_id")
        if not isinstance(pair_id, str):
            return None
        pair_id = pair_id.strip()
        return pair_id or None

    def _current_bar_for_signal(self, signal: SignalEvent, event: BaseEvent) -> BarEvent | None:
        signal_bar = self._last_bar_event.get(signal.symbol)
        if (
            signal_bar is None
            and event.event_type == EventType.BAR
            and event.candle.symbol == signal.symbol  # type: ignore[attr-defined]
        ):
            signal_bar = event  # type: ignore[assignment]
        return signal_bar

    def _build_market_data(self, signal: SignalEvent, event: BaseEvent) -> dict[str, Any]:
        current_price = (
            float(event.candle.close)  # type: ignore[attr-defined]
            if event.event_type == EventType.BAR
            else float(self.portfolio.last_prices.get(signal.symbol, 0))
        )
        candidate_symbols = list(self.portfolio.open_positions.keys())
        if signal.symbol not in candidate_symbols:
            candidate_symbols.append(signal.symbol)
        pairwise_correlations = self._build_pairwise_correlations(candidate_symbols)
        return_history_by_symbol = self._build_return_history_by_symbol(candidate_symbols)
        return {
            "last_price": current_price,
            "pairwise_correlations": pairwise_correlations,
            "return_history_by_symbol": return_history_by_symbol,
        }

    def _build_pairwise_correlations(self, symbols: list[str]) -> dict[str, float]:
        correlations: dict[str, float] = {}
        for idx, left in enumerate(symbols):
            for right in symbols[idx + 1:]:
                corr = self._compute_pairwise_correlation(left, right)
                if corr is None:
                    continue
                correlations["|".join(sorted((left, right)))] = corr
        return correlations

    def _build_return_history_by_symbol(self, symbols: list[str]) -> dict[str, list[float]]:
        history: dict[str, list[float]] = {}
        for symbol in symbols:
            closes = list(self._close_history.get(symbol, []))
            if len(closes) < 2:
                continue
            history[symbol] = self._returns_from_closes(closes)[-252:]
        return history

    def _compute_pairwise_correlation(self, left: str, right: str) -> float | None:
        left_closes = list(self._close_history.get(left, []))
        right_closes = list(self._close_history.get(right, []))
        overlap = min(len(left_closes), len(right_closes))
        if overlap < 21:
            return None

        left_returns = self._returns_from_closes(left_closes[-overlap:])
        right_returns = self._returns_from_closes(right_closes[-overlap:])
        sample_count = min(len(left_returns), len(right_returns))
        if sample_count < 20:
            return None

        x = left_returns[-sample_count:]
        y = right_returns[-sample_count:]
        mean_x = sum(x) / sample_count
        mean_y = sum(y) / sample_count
        cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
        var_x = sum((a - mean_x) ** 2 for a in x)
        var_y = sum((b - mean_y) ** 2 for b in y)
        if var_x <= 0 or var_y <= 0:
            return None
        corr = cov / math.sqrt(var_x * var_y)
        return max(-1.0, min(1.0, corr))

    @staticmethod
    def _returns_from_closes(closes: list[float]) -> list[float]:
        returns: list[float] = []
        for prev, curr in zip(closes, closes[1:]):
            if prev > 0:
                returns.append(curr / prev - 1.0)
        return returns

    def _append_audit_event(
        self,
        *,
        entity_type: str,
        entity_id: str,
        action: str,
        old_value: dict[str, Any] | None = None,
        new_value: dict[str, Any] | None = None,
    ) -> None:
        self.audit_log.append(
            make_audit_entry(
                user_id=self._audit_user_id,
                entity_type=entity_type,
                entity_id=entity_id,
                action=action,
                old_value=old_value,
                new_value=new_value,
                service="backtest",
            )
        )

    async def _safe_call(self, method, event) -> list[SignalEvent]:
        """Call strategy method, tracking consecutive exceptions.

        A single bad bar is recoverable; ten in a row almost certainly means
        the strategy is broken (missing feature, divide-by-zero, etc.).  Raise
        RuntimeError so the run fails visibly rather than producing an empty
        result that looks like a legitimate zero-trade backtest.
        """
        try:
            result = method(event)
            self._strategy_error_count = 0  # reset on success
            if result is None:
                return []
            return result if isinstance(result, list) else [result]
        except Exception:
            self._strategy_error_count += 1
            logger.exception(
                "Strategy error on event %s at %s (consecutive errors: %d/%d)",
                event.event_type,
                event.timestamp,
                self._strategy_error_count,
                self._strategy_error_limit,
            )
            if self._strategy_error_count >= self._strategy_error_limit:
                raise RuntimeError(
                    f"Strategy raised {self._strategy_error_count} consecutive exceptions; "
                    "aborting backtest to prevent silent zero-trade result. "
                    f"Last error at event {event.event_type} @ {event.timestamp}"
                )
            return []

    def _close_all_open_positions(self) -> None:
        """Force-close all open positions at last known price at end of backtest."""
        # Use naive UTC to match timestamps stripped by BaseEvent.__post_init__
        last_timestamp = datetime.now(timezone.utc).replace(tzinfo=None)
        for symbol, position in list(self.portfolio.open_positions.items()):
            last_price = self.portfolio.last_prices.get(symbol, position.avg_cost)
            self.portfolio.close_position(symbol, last_price, last_timestamp, reason="backtest_end")


# ─────────────────────────────────────────────────────────────────────────────
# Backtest Job Manager
# ─────────────────────────────────────────────────────────────────────────────

class BacktestJobManager:
    """
    Manages the lifecycle of backtest jobs.
    In Azure, backtest jobs are submitted as Container Apps Jobs for isolation.
    """

    def __init__(self) -> None:
        self._running_jobs: dict[str, asyncio.Task] = {}  # noqa: F821

    async def submit(self, job: BacktestJob, strategy: "BaseStrategy") -> None:
        """Submit a backtest job for async execution."""
        import asyncio
        engine = BacktestEngine(strategy=strategy, config=job.config)
        task = asyncio.create_task(self._run_job(job, engine))
        self._running_jobs[str(job.id)] = task

    async def _run_job(self, job: BacktestJob, engine: BacktestEngine) -> BacktestResult:
        import asyncio
        try:
            return await engine.run(job)
        finally:
            self._running_jobs.pop(str(job.id), None)

    async def cancel(self, job_id: str) -> bool:
        task = self._running_jobs.get(job_id)
        if task:
            task.cancel()
            return True
        return False
