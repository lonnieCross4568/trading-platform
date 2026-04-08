"""
Concrete cross-sectional momentum strategy.

Signal definition:
  - Rank the configured watchlist by trailing 12-1 style momentum:
      return = close[t-(skip+1)] / close[t-(lookback+skip+1)] - 1
  - Rebalance monthly on the first complete cross-sectional snapshot
  - Go long the top quantile of ranked symbols

Design notes:
  - Rankings only use fully closed months and explicitly skip the most recent
    closed month by default to avoid the short-term reversal window.
  - Rebalances require a complete same-timestamp snapshot across the watchlist.
    Incomplete snapshots are discarded rather than guessed.
  - When a rebalance needs exits and replacement entries, exits are sent first
    and replacement buys are deferred until the next complete snapshot in the
    same month. This avoids transient overexposure and keeps live/backtest
    behavior aligned with the risk engine.
"""
from __future__ import annotations

import math
from collections import deque
from datetime import datetime
from decimal import Decimal, ROUND_DOWN
from typing import Any

from ..base import BaseStrategy
from core.models.enums import OrderSide
from core.models.events import BarEvent, SignalEvent


MonthKey = tuple[int, int]


class MomentumStrategy(BaseStrategy):
    STRATEGY_TYPE = "momentum"
    DISPLAY_NAME = "12-1 Cross-Sectional Momentum"

    def on_start(self) -> None:
        history_len = self._required_closed_months() + 6
        self._monthly_closes: dict[str, deque[tuple[MonthKey, float]]] = {
            symbol: deque(maxlen=history_len) for symbol in self.symbols
        }
        self._snapshot_timestamp: datetime | None = None
        self._snapshot_prices: dict[str, float] = {}
        self._snapshot_complete = False
        self._last_rebalance_month: MonthKey | None = None
        self._pending_entry_plan: dict[str, Any] | None = None

    def _setup_indicators(self, symbol: str) -> None:
        return None

    def _update_bar_indicators(self, candle: Any) -> None:
        self._record_entry_filter_bar(candle)

    def on_bar(self, event: BarEvent) -> list[SignalEvent]:
        candle = event.candle
        self._update_bar_indicators(candle)
        self._record_monthly_close(candle)
        snapshot_prices = self._update_snapshot(candle)
        if snapshot_prices is None:
            return []

        month_key = self._month_key(event.timestamp)

        # Drop stale pending entries once a new rebalance month begins.
        if (
            self._pending_entry_plan is not None
            and self._pending_entry_plan.get("month_key") != month_key
        ):
            self._pending_entry_plan = None

        pending_signals = self._build_pending_entry_signals(
            snapshot_prices=snapshot_prices,
            timestamp=event.timestamp,
            month_key=month_key,
        )
        if pending_signals:
            return self._filter_entry_signals(pending_signals, event.timestamp)

        if self._last_rebalance_month == month_key:
            return []

        ranked = self._rank_snapshot(snapshot_prices=snapshot_prices, month_key=month_key)
        selected = self._select_top_quantile(ranked)
        self._last_rebalance_month = month_key
        if not selected:
            return []

        return self._build_rebalance_signals(
            selected=selected,
            snapshot_prices=snapshot_prices,
            timestamp=event.timestamp,
            month_key=month_key,
            ranked_universe_size=len(ranked),
        )

    def _cfg(self, *path: str, default: Any = None) -> Any:
        node: Any = self.config
        for key in path:
            if not isinstance(node, dict):
                return default
            node = node.get(key)
            if node is None:
                return default
        return node if node is not None else default

    def _month_key(self, timestamp: datetime) -> MonthKey:
        localized = self._coerce_utc(timestamp).astimezone(self._session_timezone())
        return localized.year, localized.month

    @staticmethod
    def _shift_month(month_key: MonthKey, months_back: int) -> MonthKey:
        total_months = month_key[0] * 12 + (month_key[1] - 1) - months_back
        year = total_months // 12
        month = total_months % 12 + 1
        return year, month

    def _resolved_lookback_months(self) -> int:
        raw = self.config.get("momentum_lookback_months", self.config.get("lookback_months", 12))
        try:
            value = int(raw)
        except (TypeError, ValueError):
            self._warn_config_once(
                "momentum_lookback_months",
                "Invalid momentum lookback_months=%r for strategy %s; defaulting to 12",
                raw,
                self.strategy_id,
            )
            return 12
        return max(value, 1)

    def _resolved_skip_recent_months(self) -> int:
        raw = self.config.get(
            "skip_recent_months",
            self.config.get("momentum_skip_recent_months", 1),
        )
        try:
            value = int(raw)
        except (TypeError, ValueError):
            self._warn_config_once(
                "momentum_skip_recent_months",
                "Invalid skip_recent_months=%r for strategy %s; defaulting to 1",
                raw,
                self.strategy_id,
            )
            return 1
        return max(value, 0)

    def _required_closed_months(self) -> int:
        return self._resolved_lookback_months() + self._resolved_skip_recent_months() + 1

    def _resolved_top_quantile(self) -> float:
        raw = self.config.get("top_quantile", self.config.get("momentum_top_quantile", 0.25))
        try:
            value = float(raw)
        except (TypeError, ValueError):
            self._warn_config_once(
                "momentum_top_quantile",
                "Invalid top_quantile=%r for strategy %s; defaulting to 0.25",
                raw,
                self.strategy_id,
            )
            return 0.25
        if value > 1.0:
            value /= 100.0
        if value <= 0:
            return 0.25
        return min(value, 1.0)

    def _resolved_min_universe_size(self) -> int:
        raw = self.config.get("min_universe_size", self.config.get("momentum_min_universe_size", 4))
        try:
            value = int(raw)
        except (TypeError, ValueError):
            self._warn_config_once(
                "momentum_min_universe_size",
                "Invalid min_universe_size=%r for strategy %s; defaulting to 4",
                raw,
                self.strategy_id,
            )
            return 4
        return max(value, 1)

    def _resolved_max_positions(self) -> int:
        risk_cap = self._cfg("risk", "maxOpenPositions", default=None)
        universe_cap = self._cfg("universe", "maxConcurrentSymbols", default=None)
        candidates: list[int] = []
        for raw in (risk_cap, universe_cap):
            if raw is None:
                continue
            try:
                value = int(raw)
            except (TypeError, ValueError):
                continue
            if value > 0:
                candidates.append(value)
        if not candidates:
            return max(len(self.symbols), 1)
        return max(min(candidates), 1)

    def _resolved_position_size_pct(self, selected_count: int) -> float:
        raw_top_level = self.config.get("position_size_pct")
        raw_nested = self._cfg("risk", "maxPositionPercentOfAccount", default=10.0)
        chosen = raw_top_level if raw_top_level is not None else raw_nested
        try:
            pct = float(chosen) / 100.0
        except (TypeError, ValueError):
            pct = 0.10
        pct = max(min(pct, 1.0), 0.0)

        capacity_cap = 1.0 / max(self._resolved_max_positions(), 1)
        sizing_method = str(self._cfg("risk", "sizingMethod", default="fixed_fractional")).strip().lower()
        if sizing_method == "equal_weight" and selected_count > 0:
            capacity_cap = min(capacity_cap, 1.0 / selected_count)
        return min(pct, capacity_cap)

    def _record_monthly_close(self, candle: Any) -> None:
        month_key = self._month_key(candle.timestamp)
        history = self._monthly_closes.setdefault(
            candle.symbol,
            deque(maxlen=self._required_closed_months() + 6),
        )
        close = float(candle.close)
        if history and history[-1][0] == month_key:
            history[-1] = (month_key, close)
        else:
            history.append((month_key, close))

    def _update_snapshot(self, candle: Any) -> dict[str, float] | None:
        timestamp = self._coerce_utc(candle.timestamp)
        if self._snapshot_timestamp != timestamp:
            self._snapshot_timestamp = timestamp
            self._snapshot_prices = {}
            self._snapshot_complete = False

        self._snapshot_prices[candle.symbol] = float(candle.close)
        if self._snapshot_complete or len(self._snapshot_prices) < len(self.symbols):
            return None

        self._snapshot_complete = True
        return dict(self._snapshot_prices)

    def _momentum_score(self, symbol: str, month_key: MonthKey) -> float | None:
        history = list(self._monthly_closes.get(symbol, ()))
        if history and history[-1][0] == month_key:
            history = history[:-1]

        required = self._required_closed_months()
        if len(history) < required:
            return None

        lookback = self._resolved_lookback_months()
        skip = self._resolved_skip_recent_months()
        end_idx = -(skip + 1)
        start_idx = -(skip + lookback + 1)
        end_month, end_price = history[end_idx]
        start_month, start_price = history[start_idx]
        expected_end_month = self._shift_month(month_key, skip + 1)
        expected_start_month = self._shift_month(month_key, skip + lookback + 1)
        if end_month != expected_end_month or start_month != expected_start_month:
            return None
        if start_price <= 0 or end_price <= 0:
            return None
        return end_price / start_price - 1.0

    def _rank_snapshot(
        self,
        *,
        snapshot_prices: dict[str, float],
        month_key: MonthKey,
    ) -> list[dict[str, Any]]:
        ranked: list[dict[str, Any]] = []
        for symbol in self.symbols:
            price = snapshot_prices.get(symbol)
            if price is None or price <= 0:
                continue
            score = self._momentum_score(symbol, month_key)
            if score is None:
                continue
            ranked.append(
                {
                    "symbol": symbol,
                    "score": score,
                    "price": price,
                }
            )
        ranked.sort(key=lambda item: (-item["score"], item["symbol"]))
        return ranked

    def _select_top_quantile(self, ranked: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(ranked) < self._resolved_min_universe_size():
            return []
        selection_count = max(1, math.ceil(len(ranked) * self._resolved_top_quantile()))
        selection_count = min(selection_count, self._resolved_max_positions(), len(ranked))
        return ranked[:selection_count]

    def _compute_target_quantity(self, symbol: str, price: float, selected_count: int) -> Decimal:
        if price <= 0 or self.current_equity <= 0:
            return Decimal("0")
        position_size_pct = self._resolved_position_size_pct(selected_count)
        if position_size_pct <= 0:
            return Decimal("0")

        budget = self.current_equity * Decimal(str(position_size_pct))
        raw_quantity = budget / Decimal(str(price))
        step = self._minimum_trade_quantity(symbol)
        quantity = raw_quantity.quantize(step, rounding=ROUND_DOWN)
        if quantity < step:
            return Decimal("0")
        return quantity

    def _build_entry_signal_context(
        self,
        *,
        symbol: str,
        score: float,
        rank: int,
        ranked_universe_size: int,
        selected_count: int,
        month_key: MonthKey,
    ) -> dict[str, Any]:
        if ranked_universe_size <= 1:
            entry_quality = 1.0
        else:
            entry_quality = 1.0 - ((rank - 1) / (ranked_universe_size - 1))
        return {
            "entry_reason": "momentum_top_quantile",
            "momentum_score": round(score, 6),
            "momentum_rank": rank,
            "momentum_universe_size": ranked_universe_size,
            "momentum_selected_count": selected_count,
            "momentum_lookback_months": self._resolved_lookback_months(),
            "momentum_skip_recent_months": self._resolved_skip_recent_months(),
            "rebalance_month": f"{month_key[0]:04d}-{month_key[1]:02d}",
            "entry_signal_quality": round(entry_quality, 4),
            "strategy_family": "cross_sectional_momentum",
            "signal_symbol": symbol,
        }

    def _build_pending_entry_signals(
        self,
        *,
        snapshot_prices: dict[str, float],
        timestamp: datetime,
        month_key: MonthKey,
    ) -> list[SignalEvent]:
        plan = self._pending_entry_plan
        if plan is None or plan.get("month_key") != month_key:
            return []

        required_flat_symbols = set(plan.get("required_flat_symbols", ()))
        if any(symbol in self._open_positions for symbol in required_flat_symbols):
            return []

        targets: list[dict[str, Any]] = plan.get("targets", [])
        selected_count = int(plan.get("selected_count", len(targets) or 1))
        ranked_universe_size = int(plan.get("ranked_universe_size", len(targets)))
        signals: list[SignalEvent] = []
        for target in targets:
            symbol = target["symbol"]
            if symbol in self._open_positions:
                continue
            price = snapshot_prices.get(symbol)
            if price is None or price <= 0:
                continue
            quantity = self._compute_target_quantity(symbol, price, selected_count)
            if quantity <= 0:
                continue
            signals.append(
                self._make_entry_signal(
                    symbol=symbol,
                    quantity=quantity,
                    timestamp=timestamp,
                    side=OrderSide.BUY,
                    context=self._build_entry_signal_context(
                        symbol=symbol,
                        score=float(target["score"]),
                        rank=int(target["rank"]),
                        ranked_universe_size=ranked_universe_size,
                        selected_count=selected_count,
                        month_key=month_key,
                    ),
                )
            )

        self._pending_entry_plan = None
        return signals

    def _build_rebalance_signals(
        self,
        *,
        selected: list[dict[str, Any]],
        snapshot_prices: dict[str, float],
        timestamp: datetime,
        month_key: MonthKey,
        ranked_universe_size: int,
    ) -> list[SignalEvent]:
        selected_symbols = {item["symbol"] for item in selected}
        selected_count = len(selected)
        signals: list[SignalEvent] = []
        required_flat_symbols: set[str] = set()

        for symbol, pos in list(self._open_positions.items()):
            quantity = Decimal(str(pos.get("quantity", 0)))
            if quantity <= 0:
                continue
            if pos.get("side") == OrderSide.SELL:
                signals.append(
                    self._make_exit_signal(
                        symbol=symbol,
                        quantity=quantity,
                        timestamp=timestamp,
                        side=OrderSide.BUY,
                        reason="momentum_cover_short",
                    )
                )
                required_flat_symbols.add(symbol)
                continue
            if symbol not in selected_symbols:
                signals.append(
                    self._make_exit_signal(
                        symbol=symbol,
                        quantity=quantity,
                        timestamp=timestamp,
                        side=OrderSide.SELL,
                        reason="momentum_rebalance",
                    )
                )
                required_flat_symbols.add(symbol)

        pending_targets: list[dict[str, Any]] = []
        for rank, item in enumerate(selected, start=1):
            symbol = item["symbol"]
            if symbol in self._open_positions:
                continue
            price = snapshot_prices.get(symbol)
            if price is None or price <= 0:
                continue
            target = {
                "symbol": symbol,
                "score": float(item["score"]),
                "rank": rank,
            }
            pending_targets.append(target)

        if signals and pending_targets:
            self._pending_entry_plan = {
                "month_key": month_key,
                "selected_count": selected_count,
                "ranked_universe_size": ranked_universe_size,
                "required_flat_symbols": sorted(required_flat_symbols),
                "targets": pending_targets,
            }
            return signals

        for target in pending_targets:
            symbol = target["symbol"]
            price = snapshot_prices[symbol]
            quantity = self._compute_target_quantity(symbol, price, selected_count)
            if quantity <= 0:
                continue
            signals.append(
                self._make_entry_signal(
                    symbol=symbol,
                    quantity=quantity,
                    timestamp=timestamp,
                    side=OrderSide.BUY,
                    context=self._build_entry_signal_context(
                        symbol=symbol,
                        score=float(target["score"]),
                        rank=int(target["rank"]),
                        ranked_universe_size=ranked_universe_size,
                        selected_count=selected_count,
                        month_key=month_key,
                    ),
                )
            )

        return signals
