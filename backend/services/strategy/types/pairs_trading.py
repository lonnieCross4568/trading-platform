"""
Market-neutral pairs trading strategy.

Trading thesis:
  - Monitor configured symbol pairs on aligned bar closes
  - Estimate a rolling hedge ratio with simple OLS
  - Trade mean reversion in the residual spread when the z-score stretches

V1 design notes:
  - Signals are generated only from complete two-leg snapshots at the same
    timestamp so spread statistics never mix stale legs.
  - Hedge ratio / spread mean / spread std are fit on the prior lookback
    window and applied to the current snapshot. This avoids self-normalizing
    the current bar into the same distribution used to judge it.
  - Exits close both legs when the spread mean-reverts, stretches too far, the
    holding period expires, or the pair relationship breaks down.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, ROUND_DOWN
import math
from typing import Any

from ..base import BaseStrategy
from core.models.enums import OrderSide
from core.models.events import BarEvent, FillEvent, SignalEvent


@dataclass(frozen=True)
class PairDefinition:
    pair_id: str
    left: str
    right: str


@dataclass
class PairState:
    status: str = "flat"  # flat | pending_entry | open | pending_exit
    direction: str | None = None
    hedge_ratio: float = 1.0
    intercept: float = 0.0
    entry_zscore: float = 0.0
    pair_correlation: float = 0.0
    bars_held: int = 0
    generated_at: datetime | None = None
    pending_symbols: set[str] = field(default_factory=set)


class PairsTradingStrategy(BaseStrategy):
    STRATEGY_TYPE = "pairs_trading"
    DISPLAY_NAME = "Pairs Trading Mean Reversion"

    def _get_entry_protection(self) -> dict[str, Any]:
        # Pair exits are managed at the spread level. Attaching per-leg TP/SL
        # protection would let the generic engine clip one side independently
        # and break neutrality.
        return {}

    def on_start(self) -> None:
        self._pairs = self._resolve_pair_definitions()
        self._pair_by_id = {pair.pair_id: pair for pair in self._pairs}
        self._pairs_by_symbol: dict[str, list[str]] = defaultdict(list)
        for pair in self._pairs:
            self._pairs_by_symbol[pair.left].append(pair.pair_id)
            self._pairs_by_symbol[pair.right].append(pair.pair_id)

        history_len = max(
            self._resolved_lookback_bars() + 8,
            self._resolved_max_hold_bars() + 4,
            32,
        )
        self._pair_history: dict[str, deque[tuple[datetime, float, float]]] = {
            pair.pair_id: deque(maxlen=history_len) for pair in self._pairs
        }
        self._pair_snapshot_state: dict[str, dict[str, Any]] = {
            pair.pair_id: {
                "timestamp": None,
                "prices": {},
                "emitted": False,
            }
            for pair in self._pairs
        }
        self._pair_states: dict[str, PairState] = {
            pair.pair_id: PairState() for pair in self._pairs
        }

    def _setup_indicators(self, symbol: str) -> None:
        return None

    def _update_indicators(self, event: BarEvent) -> None:
        self._ingest_bar(event.candle)

    def on_bar(self, event: BarEvent) -> list[SignalEvent]:
        ready_pairs = self._ingest_bar(event.candle)
        if not ready_pairs:
            return []

        signals: list[SignalEvent] = []
        for pair_id in ready_pairs:
            signals.extend(self._evaluate_pair(pair_id, event.timestamp))
        return self._filter_entry_signals(signals, event.timestamp)

    def on_fill(self, event: FillEvent) -> None:
        super().on_fill(event)

        pair_id = str(event.signal_context.get("pair_id") or "").strip()
        if not pair_id or pair_id not in self._pair_states:
            return

        state = self._pair_states[pair_id]
        pair = self._pair_by_id[pair_id]
        left_open = pair.left in self._open_positions
        right_open = pair.right in self._open_positions

        action = str(event.signal_context.get("pair_action") or "").strip()
        if action == "entry":
            if left_open and right_open:
                state.status = "open"
                state.pending_symbols.clear()
                state.bars_held = 0
            elif left_open or right_open:
                state.status = "pending_entry"
                state.pending_symbols = {
                    symbol for symbol in (pair.left, pair.right)
                    if symbol not in self._open_positions
                }
        elif action == "exit":
            if not left_open and not right_open:
                self._pair_states[pair_id] = PairState()
            else:
                state.status = "pending_exit"
                state.pending_symbols = {
                    symbol for symbol in (pair.left, pair.right)
                    if symbol in self._open_positions
                }

    def _ingest_bar(self, candle: Any) -> list[str]:
        self._record_entry_filter_bar(candle)
        timestamp = self._coerce_utc(candle.timestamp)
        symbol = candle.symbol
        close = float(candle.close)
        ready_pairs: list[str] = []

        for pair_id in self._pairs_by_symbol.get(symbol, []):
            snapshot = self._pair_snapshot_state[pair_id]
            if snapshot["timestamp"] != timestamp:
                snapshot["timestamp"] = timestamp
                snapshot["prices"] = {}
                snapshot["emitted"] = False

            prices = snapshot["prices"]
            prices[symbol] = close
            if snapshot["emitted"]:
                continue

            pair = self._pair_by_id[pair_id]
            if pair.left not in prices or pair.right not in prices:
                continue

            history = self._pair_history[pair_id]
            observation = (timestamp, float(prices[pair.left]), float(prices[pair.right]))
            if history and history[-1][0] == timestamp:
                history[-1] = observation
            else:
                history.append(observation)
            snapshot["emitted"] = True
            ready_pairs.append(pair_id)

        return ready_pairs

    def _evaluate_pair(self, pair_id: str, timestamp: datetime) -> list[SignalEvent]:
        pair = self._pair_by_id[pair_id]
        state = self._pair_states[pair_id]
        signals = self._reconcile_pair_state(pair, state, timestamp)
        if signals:
            return signals

        history = list(self._pair_history[pair_id])
        lookback = self._resolved_lookback_bars()
        if len(history) < lookback + 1:
            return []

        window = history[-(lookback + 1):-1]
        current_timestamp, left_price, right_price = history[-1]
        stats = self._compute_pair_statistics(window, left_price, right_price)
        if stats is None:
            return []

        breakdown_reason = self._relationship_break_reason(stats)
        if breakdown_reason:
            if state.status == "open":
                return self._build_pair_exit_signals(
                    pair=pair,
                    state=state,
                    timestamp=timestamp,
                    reason=breakdown_reason,
                    stats=stats,
                )
            return []

        zscore = float(stats["zscore"])
        if state.status == "open":
            state.bars_held += 1
            if abs(zscore) <= self._resolved_exit_zscore():
                return self._build_pair_exit_signals(
                    pair=pair,
                    state=state,
                    timestamp=timestamp,
                    reason="spread_reversion",
                    stats=stats,
                )
            if abs(zscore) >= self._resolved_stop_zscore():
                return self._build_pair_exit_signals(
                    pair=pair,
                    state=state,
                    timestamp=timestamp,
                    reason="spread_stop",
                    stats=stats,
                )
            if state.bars_held >= self._resolved_max_hold_bars():
                return self._build_pair_exit_signals(
                    pair=pair,
                    state=state,
                    timestamp=timestamp,
                    reason="time_exit",
                    stats=stats,
                )
            return []

        if state.status != "flat":
            return []

        if self._open_pair_count() >= self._resolved_max_pair_positions():
            return []
        if pair.left in self._open_positions or pair.right in self._open_positions:
            return []

        entry_z = self._resolved_entry_zscore()
        if zscore >= entry_z:
            if not self._resolved_allow_short_spread():
                return []
            direction = "short_spread"
            left_side = OrderSide.SELL
            right_side = OrderSide.BUY
        elif zscore <= -entry_z:
            if not self._resolved_allow_long_spread():
                return []
            direction = "long_spread"
            left_side = OrderSide.BUY
            right_side = OrderSide.SELL
        else:
            return []

        quantities = self._compute_pair_quantities(
            left_symbol=pair.left,
            right_symbol=pair.right,
            left_price=left_price,
            right_price=right_price,
            hedge_ratio=float(stats["hedge_ratio"]),
        )
        if quantities is None:
            return []
        left_qty, right_qty = quantities

        context = self._build_pair_signal_context(
            pair=pair,
            direction=direction,
            stats=stats,
            zscore=zscore,
            timestamp=current_timestamp,
        )

        state.status = "pending_entry"
        state.direction = direction
        state.hedge_ratio = float(stats["hedge_ratio"])
        state.intercept = float(stats["intercept"])
        state.entry_zscore = float(zscore)
        state.pair_correlation = float(stats["correlation"])
        state.generated_at = timestamp
        state.pending_symbols = {pair.left, pair.right}
        state.bars_held = 0

        return [
            self._make_entry_signal(
                symbol=pair.left,
                quantity=left_qty,
                timestamp=timestamp,
                side=left_side,
                context={
                    **context,
                    "pair_action": "entry",
                    "pair_role": "left",
                    "pair_partner_symbol": pair.right,
                },
            ),
            self._make_entry_signal(
                symbol=pair.right,
                quantity=right_qty,
                timestamp=timestamp,
                side=right_side,
                context={
                    **context,
                    "pair_action": "entry",
                    "pair_role": "right",
                    "pair_partner_symbol": pair.left,
                },
            ),
        ]

    def _reconcile_pair_state(
        self,
        pair: PairDefinition,
        state: PairState,
        timestamp: datetime,
    ) -> list[SignalEvent]:
        left_open = pair.left in self._open_positions
        right_open = pair.right in self._open_positions

        if state.status == "pending_entry":
            if left_open and right_open:
                state.status = "open"
                state.pending_symbols.clear()
                state.bars_held = 0
                return []
            if left_open or right_open:
                return self._build_partial_pair_cleanup_signals(
                    pair=pair,
                    state=state,
                    timestamp=timestamp,
                    reason="pair_entry_incomplete",
                )
            self._pair_states[pair.pair_id] = PairState()
            return []

        if state.status == "pending_exit":
            if not left_open and not right_open:
                self._pair_states[pair.pair_id] = PairState()
                return []
            return self._build_partial_pair_cleanup_signals(
                pair=pair,
                state=state,
                timestamp=timestamp,
                reason="pair_exit_cleanup",
            )

        if state.status == "open" and left_open != right_open:
            return self._build_partial_pair_cleanup_signals(
                pair=pair,
                state=state,
                timestamp=timestamp,
                reason="pair_leg_desync",
            )

        return []

    def _build_partial_pair_cleanup_signals(
        self,
        *,
        pair: PairDefinition,
        state: PairState,
        timestamp: datetime,
        reason: str,
    ) -> list[SignalEvent]:
        signals: list[SignalEvent] = []
        for symbol in (pair.left, pair.right):
            position = self._open_positions.get(symbol)
            if position is None:
                continue
            exit_side = OrderSide.SELL if position.get("side") == OrderSide.BUY else OrderSide.BUY
            quantity = Decimal(str(position.get("quantity", 0.0)))
            if quantity <= 0:
                continue
            signals.append(
                self._make_exit_signal(
                    symbol=symbol,
                    quantity=quantity,
                    timestamp=timestamp,
                    side=exit_side,
                    reason=reason,
                    context={
                        "pair_id": pair.pair_id,
                        "pair_action": "exit",
                        "pair_direction": state.direction,
                        "pair_role": "left" if symbol == pair.left else "right",
                        "pair_partner_symbol": pair.right if symbol == pair.left else pair.left,
                    },
                )
            )

        if signals:
            state.status = "pending_exit"
            state.pending_symbols = {signal.symbol for signal in signals}
        else:
            self._pair_states[pair.pair_id] = PairState()
        return signals

    def _build_pair_exit_signals(
        self,
        *,
        pair: PairDefinition,
        state: PairState,
        timestamp: datetime,
        reason: str,
        stats: dict[str, float],
    ) -> list[SignalEvent]:
        signals: list[SignalEvent] = []
        context = self._build_pair_signal_context(
            pair=pair,
            direction=state.direction or "",
            stats=stats,
            zscore=float(stats["zscore"]),
            timestamp=timestamp,
        )
        for symbol in (pair.left, pair.right):
            position = self._open_positions.get(symbol)
            if position is None:
                continue
            exit_side = OrderSide.SELL if position.get("side") == OrderSide.BUY else OrderSide.BUY
            quantity = Decimal(str(position.get("quantity", 0.0)))
            if quantity <= 0:
                continue
            signals.append(
                self._make_exit_signal(
                    symbol=symbol,
                    quantity=quantity,
                    timestamp=timestamp,
                    side=exit_side,
                    reason=reason,
                    context={
                        **context,
                        "pair_action": "exit",
                        "pair_role": "left" if symbol == pair.left else "right",
                        "pair_partner_symbol": pair.right if symbol == pair.left else pair.left,
                    },
                )
            )

        if signals:
            state.status = "pending_exit"
            state.pending_symbols = {signal.symbol for signal in signals}
        else:
            self._pair_states[pair.pair_id] = PairState()
        return signals

    def _build_pair_signal_context(
        self,
        *,
        pair: PairDefinition,
        direction: str,
        stats: dict[str, Any],
        zscore: float,
        timestamp: datetime,
    ) -> dict[str, Any]:
        entry_quality = min(abs(zscore) / max(self._resolved_entry_zscore(), 1e-9), 1.0)
        context = {
            "strategy_family": "pairs_trading",
            "entry_reason": "spread_extreme" if direction else "pairs_trade",
            "pair_id": pair.pair_id,
            "pair_left_symbol": pair.left,
            "pair_right_symbol": pair.right,
            "pair_direction": direction,
            "pair_hedge_ratio": round(float(stats["hedge_ratio"]), 6),
            "pair_intercept": round(float(stats["intercept"]), 6),
            "pair_spread_mean": round(float(stats["spread_mean"]), 6),
            "pair_spread_std": round(float(stats["spread_std"]), 6),
            "pair_spread_value": round(float(stats["spread_value"]), 6),
            "pair_spread_zscore": round(float(zscore), 6),
            "pair_correlation": round(float(stats["correlation"]), 6),
            "pair_snapshot_time": self._coerce_utc(timestamp).isoformat(),
            "entry_signal_quality": round(entry_quality, 4),
        }
        return_correlation = stats.get("return_correlation")
        if return_correlation is not None and math.isfinite(float(return_correlation)):
            context["pair_return_correlation"] = round(float(return_correlation), 6)
        mean_reversion_beta = stats.get("mean_reversion_beta")
        if mean_reversion_beta is not None and math.isfinite(float(mean_reversion_beta)):
            context["pair_mean_reversion_beta"] = round(float(mean_reversion_beta), 6)
        half_life_bars = stats.get("half_life_bars")
        if half_life_bars is not None and math.isfinite(float(half_life_bars)):
            context["pair_spread_half_life_bars"] = round(float(half_life_bars), 4)
        zero_crossings = stats.get("spread_zero_crossings")
        if zero_crossings is not None:
            context["pair_spread_zero_crossings"] = int(zero_crossings)
        return context

    def _compute_pair_statistics(
        self,
        window: list[tuple[datetime, float, float]],
        current_left: float,
        current_right: float,
    ) -> dict[str, Any] | None:
        left_series = [row[1] for row in window]
        right_series = [row[2] for row in window]
        hedge_ratio, intercept = self._estimate_hedge_ratio(left_series, right_series)
        if hedge_ratio is None:
            return None

        spread_series = [
            left - (intercept + hedge_ratio * right)
            for left, right in zip(left_series, right_series)
        ]
        if len(spread_series) < 2:
            return None
        spread_mean = sum(spread_series) / len(spread_series)
        variance = sum((spread - spread_mean) ** 2 for spread in spread_series) / (len(spread_series) - 1)
        spread_std = variance ** 0.5
        if spread_std <= 1e-9:
            return None

        centered_spread = [spread - spread_mean for spread in spread_series]
        mean_reversion_beta, half_life_bars = self._estimate_mean_reversion(spread_series)
        zero_crossings = self._spread_zero_crossings(centered_spread)

        spread_value = current_left - (intercept + hedge_ratio * current_right)
        zscore = (spread_value - spread_mean) / spread_std
        # V1 uses level correlation as a relationship sanity check because the
        # spread model itself is estimated on price levels. Short-window return
        # correlation can collapse even when the residual spread remains stable
        # enough to trade, which would block otherwise valid mean-reversion
        # setups.
        correlation = self._level_correlation(left_series, right_series)
        return_correlation = self._return_correlation(left_series, right_series)
        return {
            "hedge_ratio": hedge_ratio,
            "intercept": intercept,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "spread_value": spread_value,
            "zscore": zscore,
            "correlation": correlation,
            "return_correlation": return_correlation,
            "mean_reversion_beta": mean_reversion_beta,
            "half_life_bars": half_life_bars,
            "spread_zero_crossings": zero_crossings,
        }

    def _estimate_hedge_ratio(
        self,
        left_series: list[float],
        right_series: list[float],
    ) -> tuple[float | None, float]:
        if len(left_series) != len(right_series) or len(left_series) < 2:
            return None, 0.0

        mean_left = sum(left_series) / len(left_series)
        mean_right = sum(right_series) / len(right_series)
        var_right = sum((value - mean_right) ** 2 for value in right_series)
        if var_right <= 1e-12:
            return None, 0.0

        cov = sum(
            (left - mean_left) * (right - mean_right)
            for left, right in zip(left_series, right_series)
        )
        hedge_ratio = cov / var_right
        hedge_ratio = max(self._resolved_min_hedge_ratio(), min(self._resolved_max_hedge_ratio(), hedge_ratio))
        intercept = mean_left - hedge_ratio * mean_right
        return hedge_ratio, intercept

    @staticmethod
    def _level_correlation(left_series: list[float], right_series: list[float]) -> float:
        if len(left_series) < 3 or len(right_series) < 3:
            return 0.0

        sample_count = min(len(left_series), len(right_series))
        if sample_count < 2:
            return 0.0

        x = left_series[-sample_count:]
        y = right_series[-sample_count:]
        mean_x = sum(x) / sample_count
        mean_y = sum(y) / sample_count
        cov = sum((left - mean_x) * (right - mean_y) for left, right in zip(x, y))
        var_x = sum((value - mean_x) ** 2 for value in x)
        var_y = sum((value - mean_y) ** 2 for value in y)
        if var_x <= 1e-12 or var_y <= 1e-12:
            return 0.0
        corr = cov / ((var_x ** 0.5) * (var_y ** 0.5))
        return max(-1.0, min(1.0, corr))

    @staticmethod
    def _return_correlation(left_series: list[float], right_series: list[float]) -> float:
        if len(left_series) < 3 or len(right_series) < 3:
            return 0.0

        left_returns = [
            (curr / prev) - 1.0
            for prev, curr in zip(left_series[:-1], left_series[1:])
            if prev > 0 and curr > 0
        ]
        right_returns = [
            (curr / prev) - 1.0
            for prev, curr in zip(right_series[:-1], right_series[1:])
            if prev > 0 and curr > 0
        ]
        sample_count = min(len(left_returns), len(right_returns))
        if sample_count < 2:
            return 0.0

        x = left_returns[-sample_count:]
        y = right_returns[-sample_count:]
        mean_x = sum(x) / sample_count
        mean_y = sum(y) / sample_count
        cov = sum((left - mean_x) * (right - mean_y) for left, right in zip(x, y))
        var_x = sum((value - mean_x) ** 2 for value in x)
        var_y = sum((value - mean_y) ** 2 for value in y)
        if var_x <= 1e-12 or var_y <= 1e-12:
            return 0.0
        corr = cov / ((var_x ** 0.5) * (var_y ** 0.5))
        return max(-1.0, min(1.0, corr))

    @staticmethod
    def _estimate_mean_reversion(spread_series: list[float]) -> tuple[float | None, float | None]:
        if len(spread_series) < 4:
            return None, None

        lagged = spread_series[:-1]
        deltas = [curr - prev for prev, curr in zip(spread_series[:-1], spread_series[1:])]
        sample_count = min(len(lagged), len(deltas))
        if sample_count < 3:
            return None, None

        x = lagged[-sample_count:]
        y = deltas[-sample_count:]
        mean_x = sum(x) / sample_count
        mean_y = sum(y) / sample_count
        var_x = sum((value - mean_x) ** 2 for value in x)
        if var_x <= 1e-12:
            return None, None

        beta = sum((xv - mean_x) * (yv - mean_y) for xv, yv in zip(x, y)) / var_x
        if beta >= -1e-9:
            return beta, None

        half_life_bars = math.log(2.0) / (-beta)
        if not math.isfinite(half_life_bars) or half_life_bars <= 0:
            return beta, None
        return beta, half_life_bars

    @staticmethod
    def _spread_zero_crossings(centered_spread: list[float], epsilon: float = 1e-9) -> int:
        crossings = 0
        previous_sign = 0
        for value in centered_spread:
            if value > epsilon:
                current_sign = 1
            elif value < -epsilon:
                current_sign = -1
            else:
                current_sign = 0
            if current_sign == 0:
                continue
            if previous_sign != 0 and current_sign != previous_sign:
                crossings += 1
            previous_sign = current_sign
        return crossings

    def _relationship_break_reason(self, stats: dict[str, Any]) -> str | None:
        correlation = abs(float(stats.get("correlation") or 0.0))
        if correlation < self._resolved_min_correlation():
            return "correlation_breakdown"

        return_correlation = abs(float(stats.get("return_correlation") or 0.0))
        if return_correlation < self._resolved_min_return_correlation():
            return "return_correlation_breakdown"

        zero_crossings = int(stats.get("spread_zero_crossings") or 0)
        if zero_crossings < self._resolved_min_zero_crossings():
            return "spread_regime_breakdown"

        half_life_bars = stats.get("half_life_bars")
        if half_life_bars is None or not math.isfinite(float(half_life_bars)):
            return "half_life_breakdown"
        if float(half_life_bars) > self._resolved_max_half_life_bars():
            return "half_life_breakdown"
        return None

    def _compute_pair_quantities(
        self,
        *,
        left_symbol: str,
        right_symbol: str,
        left_price: float,
        right_price: float,
        hedge_ratio: float,
    ) -> tuple[Decimal, Decimal] | None:
        if left_price <= 0 or right_price <= 0 or self.current_equity <= 0:
            return None

        position_size_pct = self._resolved_position_size_pct()
        if position_size_pct <= 0:
            return None

        budget = float(self.current_equity) * position_size_pct
        unit_cost = left_price + abs(hedge_ratio) * right_price
        if budget <= 0 or unit_cost <= 0:
            return None

        left_units = budget / unit_cost
        right_units = left_units * abs(hedge_ratio)

        left_qty = self._quantize_quantity(left_symbol, left_units)
        right_qty = self._quantize_quantity(right_symbol, right_units)
        if left_qty <= 0 or right_qty <= 0:
            return None
        return left_qty, right_qty

    @staticmethod
    def _quantize_quantity(symbol: str, raw_units: float) -> Decimal:
        if raw_units <= 0:
            return Decimal("0")
        step = BaseStrategy._minimum_trade_quantity(symbol)
        quantity = Decimal(str(raw_units)).quantize(step, rounding=ROUND_DOWN)
        if quantity < step:
            return Decimal("0")
        return quantity

    def _resolve_pair_definitions(self) -> list[PairDefinition]:
        raw_pairs = (
            self.config.get("pair_definitions")
            or self.config.get("pairDefinitions")
            or self.config.get("pairs")
            or []
        )
        definitions: list[PairDefinition] = []
        seen: set[tuple[str, str]] = set()
        available_symbols = set(self.symbols)

        if isinstance(raw_pairs, list):
            for index, raw in enumerate(raw_pairs, start=1):
                left, right = self._coerce_pair_symbols(raw)
                if not left or not right or left == right:
                    continue
                if available_symbols and (left not in available_symbols or right not in available_symbols):
                    self._warn_config_once(
                        f"pairs_symbols_missing_{index}",
                        "Pairs strategy %s ignored pair %r/%r because one or both symbols are not in the initialized symbol universe",
                        self.strategy_id,
                        left,
                        right,
                    )
                    continue
                key = (left, right)
                if key in seen:
                    continue
                seen.add(key)
                definitions.append(PairDefinition(
                    pair_id=f"{left}__{right}",
                    left=left,
                    right=right,
                ))

        if not definitions and len(self.symbols) == 2:
            left, right = self.symbols
            definitions.append(PairDefinition(
                pair_id=f"{left}__{right}",
                left=left,
                right=right,
            ))

        if not definitions:
            self._warn_config_once(
                "pairs_missing",
                "Pairs strategy %s has no valid pair_definitions; the strategy will stay inactive",
                self.strategy_id,
            )
        return definitions

    @staticmethod
    def _coerce_pair_symbols(raw: Any) -> tuple[str | None, str | None]:
        if isinstance(raw, dict):
            left = raw.get("left") or raw.get("leg_a") or raw.get("symbol_a") or raw.get("base")
            right = raw.get("right") or raw.get("leg_b") or raw.get("symbol_b") or raw.get("quote")
            if isinstance(left, str) and isinstance(right, str):
                return left.strip(), right.strip()
            return None, None
        if isinstance(raw, (list, tuple)) and len(raw) >= 2:
            left, right = raw[0], raw[1]
            if isinstance(left, str) and isinstance(right, str):
                return left.strip(), right.strip()
        return None, None

    def _open_pair_count(self) -> int:
        return sum(1 for state in self._pair_states.values() if state.status == "open")

    def _resolved_lookback_bars(self) -> int:
        return max(int(self.config.get("lookback_bars", 60)), 20)

    def _resolved_entry_zscore(self) -> float:
        return max(float(self.config.get("entry_zscore", 2.0)), 0.5)

    def _resolved_exit_zscore(self) -> float:
        exit_z = max(float(self.config.get("exit_zscore", 0.5)), 0.0)
        return min(exit_z, self._resolved_entry_zscore())

    def _resolved_stop_zscore(self) -> float:
        stop_z = max(float(self.config.get("stop_zscore", 3.5)), self._resolved_entry_zscore() + 0.25)
        return stop_z

    def _resolved_min_correlation(self) -> float:
        value = abs(float(self.config.get("min_correlation", 0.4)))
        return max(0.0, min(0.99, value))

    def _resolved_min_return_correlation(self) -> float:
        value = abs(float(self.config.get("min_return_correlation", 0.2)))
        return max(0.0, min(0.99, value))

    def _resolved_min_zero_crossings(self) -> int:
        return max(int(self.config.get("min_zero_crossings", 3)), 0)

    def _resolved_max_hold_bars(self) -> int:
        return max(int(self.config.get("max_hold_bars", 30)), 1)

    def _resolved_max_half_life_bars(self) -> float:
        explicit = self.config.get("max_half_life_bars")
        if explicit is None:
            return max(2.0, min(float(self._resolved_max_hold_bars()), float(self._resolved_lookback_bars()) / 2.0))
        try:
            value = float(explicit)
        except (TypeError, ValueError):
            return max(2.0, min(float(self._resolved_max_hold_bars()), float(self._resolved_lookback_bars()) / 2.0))
        return max(value, 1.0)

    def _resolved_position_size_pct(self) -> float:
        return max(float(self.config.get("position_size_pct", 8.0)) / 100.0, 0.0)

    def _resolved_max_pair_positions(self) -> int:
        explicit = self.config.get("max_pair_positions")
        try:
            if explicit is not None and int(explicit) > 0:
                return int(explicit)
        except (TypeError, ValueError):
            pass

        symbol_limit_candidates: list[int] = []
        for raw in (
            self.config.get("universe", {}).get("maxConcurrentSymbols") if isinstance(self.config.get("universe"), dict) else None,
            self.config.get("risk", {}).get("maxOpenPositions") if isinstance(self.config.get("risk"), dict) else None,
        ):
            try:
                if raw is not None and int(raw) > 0:
                    symbol_limit_candidates.append(max(int(raw) // 2, 1))
            except (TypeError, ValueError):
                continue
        if not symbol_limit_candidates:
            return max(len(self._pairs), 1)
        return max(min(symbol_limit_candidates), 1)

    def _resolved_min_hedge_ratio(self) -> float:
        return max(float(self.config.get("min_hedge_ratio", 0.25)), 0.01)

    def _resolved_max_hedge_ratio(self) -> float:
        return max(float(self.config.get("max_hedge_ratio", 4.0)), self._resolved_min_hedge_ratio())

    def _resolved_allow_long_spread(self) -> bool:
        return bool(self.config.get("allow_long_spread", True))

    def _resolved_allow_short_spread(self) -> bool:
        return bool(self.config.get("allow_short_spread", True))
