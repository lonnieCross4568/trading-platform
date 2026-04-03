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

import heapq
import logging
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from core.models.entities import (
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
from .execution_model import ExecutionModel, ExecutionModelConfig
from .metrics import MetricsCalculator
from .portfolio import BacktestPortfolio

if TYPE_CHECKING:
    from ..strategy.base import BaseStrategy

logger = logging.getLogger(__name__)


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
    ) -> None:
        self.strategy = strategy
        self.config = config
        self.execution_model = ExecutionModel(execution_config or ExecutionModelConfig())
        self.portfolio = BacktestPortfolio(
            initial_cash=config.initial_capital,
        )
        self.metrics_calc = MetricsCalculator()
        # Heap entries are (timestamp, seq, event) — seq prevents cross-type comparisons
        self._event_queue: list[tuple] = []
        self._seq = 0
        self._bar_count = 0
        self._warm_up_done = False
        self._warm_up_target = config.warm_up_periods
        self._all_bars: dict[str, list[UnifiedCandle]] = {}  # symbol → sorted bars (noqa)
        self._preloaded_bars = preloaded_bars

    # ── Public API ─────────────────────────────────────────────────────────

    async def run(self, job: BacktestJob) -> BacktestResult:
        """Execute the full backtest and return results."""
        logger.info("Starting backtest %s for strategy version %s", job.id, job.strategy_version_id)
        start_time = datetime.now(timezone.utc)

        try:
            # 1. Load all data feeds and populate the event queue
            await self._load_data()

            # 2. Initialize strategy with backtest context
            self.strategy.initialize(
                symbols=self.config.symbols,
                initial_capital=self.config.initial_capital,
                is_backtest=True,
            )

            # 3. Process events in chronological order
            heapq.heapify(self._event_queue)
            warm_up_count: dict[str, int] = {sym: 0 for sym in self.config.symbols}

            while self._event_queue:
                _, _, event = heapq.heappop(self._event_queue)
                await self._process_event(event, warm_up_count)

                # Snapshot portfolio on bar events
                if event.event_type == EventType.BAR:
                    self.portfolio.take_snapshot(event.timestamp)

            # 4. Close any open positions at last price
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
        if self._preloaded_bars is not None:
            for symbol, bars in self._preloaded_bars.items():
                if not bars:
                    logger.warning("No preloaded bars for %s", symbol)
                logger.info("Using %d preloaded bars for %s", len(bars), symbol)
                for bar in bars:
                    e = BarEvent(timestamp=bar.timestamp, candle=bar)
                    heapq.heappush(self._event_queue, (e.timestamp, self._seq, e))
                    self._seq += 1
            return

        from .data_feeds.alpaca_feed import AlpacaHistoricalFeed

        feed = AlpacaHistoricalFeed()
        start = datetime.fromisoformat(f"{self.config.start_date}T00:00:00+00:00")
        end = datetime.fromisoformat(f"{self.config.end_date}T23:59:59+00:00")

        for symbol in self.config.symbols:
            bars = await feed.get_bars(
                symbol=symbol,
                timeframe=self.config.data_granularity,
                start=start,
                end=end,
            )
            if not bars:
                logger.warning("No bars returned for %s — check symbol name and date range", symbol)
            logger.info("Loaded %d bars for %s", len(bars), symbol)
            for bar in bars:
                e = BarEvent(timestamp=bar.timestamp, candle=bar)
                heapq.heappush(self._event_queue, (e.timestamp, self._seq, e))
                self._seq += 1

            if self.config.use_level2:
                depth_snapshots = await feed.get_orderbook_snapshots(symbol, start, end)
                for snap in depth_snapshots:
                    e = DepthEvent(timestamp=snap.timestamp, book=snap)
                    heapq.heappush(self._event_queue, (e.timestamp, self._seq, e))
                    self._seq += 1

        # Add heartbeats for time-based exit checking (once per bar interval)
        # These are generated synthetically from the bar series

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
            return

        # Update portfolio mark-to-market
        if event.event_type == EventType.BAR:
            bar_event: BarEvent = event  # type: ignore
            sym = bar_event.candle.symbol
            self.portfolio.update_price(sym, bar_event.candle.close, bar_event.timestamp)
            self.strategy.current_equity = self.portfolio.equity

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

        # Process signals through execution model
        for signal in signals:
            fills = self.execution_model.process_signal(
                signal=signal,
                portfolio=self.portfolio,
                current_bar=event if event.event_type == EventType.BAR else None,
                timestamp=event.timestamp,
            )
            for fill in fills:
                heapq.heappush(self._event_queue, (fill.timestamp, self._seq, fill))
                self._seq += 1

    async def _safe_call(self, method, event) -> list[SignalEvent]:
        """Call strategy method, catching exceptions to avoid aborting the run."""
        try:
            result = method(event)
            if result is None:
                return []
            return result if isinstance(result, list) else [result]
        except Exception:
            logger.exception("Strategy error on event %s at %s", event.event_type, event.timestamp)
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
