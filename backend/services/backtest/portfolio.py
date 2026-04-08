"""
Backtest portfolio simulator.
Tracks cash, positions, P&L, equity history, and stop/TP triggers.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation, ROUND_DOWN
from typing import Any

from core.models.entities import TradeRecord
from core.models.enums import OrderSide
from core.models.events import FillEvent, SignalEvent, OrderType


class BacktestPortfolio:
    def __init__(self, initial_cash: Decimal) -> None:
        self.initial_cash = initial_cash
        self.cash: Decimal = initial_cash
        self.open_positions: dict[str, _Position] = {}
        self.closed_trades: list[TradeRecord] = []
        self.equity_history: list[tuple[datetime, Decimal]] = []
        self.exposure_history: list[tuple[datetime, float]] = []
        self.regime_log: list[tuple[datetime, str, float]] = []
        self.last_prices: dict[str, Decimal] = {}
        self._symbol_sectors: dict[str, str] = {}

    @property
    def positions_value(self) -> Decimal:
        total = Decimal("0")
        for sym, p in self.open_positions.items():
            price = self.last_prices.get(sym, p.avg_cost)
            if p.is_short:
                # Short: cash already includes entry proceeds; current liability is qty * price
                total -= p.quantity * price
            else:
                total += p.quantity * price
        return total

    @property
    def equity(self) -> Decimal:
        return self.cash + self.positions_value

    def apply_fill(self, fill_event: FillEvent) -> None:
        symbol = fill_event.symbol
        qty = fill_event.quantity
        price = fill_event.price
        commission = fill_event.commission
        existing = self.open_positions.get(symbol)
        is_scale_out_fill = bool(fill_event.signal_context.get("scale_out_exit"))

        if fill_event.side == OrderSide.BUY:
            # Guard (must be before cash mutation): a BUY fill carrying
            # exit_reason is covering a short.  If no short exists this is a
            # duplicate exit fill — discard before any cash or position change.
            if existing is None and fill_event.signal_context.get("exit_reason"):
                import logging as _logging
                _logging.getLogger(__name__).warning(
                    "Ignoring orphaned BUY exit fill for %s (exit_reason=%r, qty=%s) "
                    "— no open short position exists; likely a duplicate exit fill.",
                    symbol, fill_event.signal_context["exit_reason"], qty,
                )
                return

            if existing is not None and existing.is_short:
                # Clamp cover qty to what we're actually short — prevents over-cover inflating cost
                qty = min(qty, existing.quantity)
            cost = qty * price + commission
            self.cash -= cost
            if existing is not None and existing.is_short:
                # Covering an existing short position
                pnl = (existing.avg_cost - price) * qty - commission
                allocated_entry_drag = self._allocate_entry_slippage_drag(existing, qty)
                exit_drag = self._fill_slippage_drag_cost(fill_event)
                entry_signals = self._clone_signal_context(existing.entry_signals)
                exit_signals = self._clone_signal_context(fill_event.signal_context)
                trade = self._build_trade_record(
                    trade_id=f"{symbol}_{fill_event.timestamp.timestamp()}",
                    symbol=symbol,
                    entry_time=existing.entry_time,
                    exit_time=fill_event.timestamp,
                    side=OrderSide.SELL,
                    exit_side=OrderSide.BUY,
                    quantity=qty,
                    entry_price=existing.avg_cost,
                    exit_price=price,
                    gross_pnl=pnl + commission,
                    commission=commission,
                    net_pnl=pnl,
                    exit_reason=fill_event.signal_context.get("exit_reason", ""),
                    entry_signals=entry_signals,
                    exit_signals=exit_signals,
                    total_slippage_drag_cost=allocated_entry_drag + exit_drag,
                )
                self.closed_trades.append(trade)
                remaining = existing.quantity - qty
                if remaining <= Decimal("0.00001"):
                    del self.open_positions[symbol]
                else:
                    existing.quantity = remaining
                    if is_scale_out_fill and existing.scale_out_enabled:
                        self._activate_scale_out_runner(existing, price)
            elif existing is not None:
                # Adding to an existing long
                new_qty = existing.quantity + qty
                existing.avg_cost = (existing.avg_cost * existing.quantity + price * qty) / new_qty
                existing.quantity = new_qty
                existing.entry_slippage_drag_cost += self._fill_slippage_drag_cost(fill_event)
                existing.entry_signals = self._merge_entry_signal_context(
                    existing.entry_signals,
                    fill_event.signal_context,
                )
                self._apply_entry_protection(existing, fill_event.signal_context, price, overwrite_existing=False)
            else:
                # Opening a new long
                pos = _Position(
                    symbol=symbol,
                    quantity=qty,
                    avg_cost=price,
                    entry_time=fill_event.timestamp,
                    commission=commission,
                )
                pos.entry_signals = self._clone_signal_context(fill_event.signal_context)
                pos.entry_slippage_drag_cost = self._fill_slippage_drag_cost(fill_event)
                self._apply_entry_protection(pos, fill_event.signal_context, price, overwrite_existing=True)
                self.open_positions[symbol] = pos
            self.last_prices[symbol] = price

        elif fill_event.side == OrderSide.SELL:
            # Guard (must be before cash mutation): a SELL fill carrying
            # exit_reason is closing a long.  If no long exists this is a
            # duplicate exit fill — discard before any cash or position change.
            if existing is None and fill_event.signal_context.get("exit_reason"):
                import logging as _logging
                _logging.getLogger(__name__).warning(
                    "Ignoring orphaned SELL exit fill for %s (exit_reason=%r, qty=%s) "
                    "— no open long position exists; likely a duplicate exit fill.",
                    symbol, fill_event.signal_context["exit_reason"], qty,
                )
                return

            if existing is not None and not existing.is_short:
                # Clamp sell qty to what we actually hold — prevents oversell inflating cash
                qty = min(qty, existing.quantity)
            proceeds = qty * price - commission
            self.cash += proceeds
            if existing is not None and not existing.is_short:
                # Closing an existing long position
                pnl = (price - existing.avg_cost) * qty - commission
                allocated_entry_drag = self._allocate_entry_slippage_drag(existing, qty)
                exit_drag = self._fill_slippage_drag_cost(fill_event)
                entry_signals = self._clone_signal_context(existing.entry_signals)
                exit_signals = self._clone_signal_context(fill_event.signal_context)
                trade = self._build_trade_record(
                    trade_id=f"{symbol}_{fill_event.timestamp.timestamp()}",
                    symbol=symbol,
                    entry_time=existing.entry_time,
                    exit_time=fill_event.timestamp,
                    side=OrderSide.BUY,
                    exit_side=OrderSide.SELL,
                    quantity=qty,
                    entry_price=existing.avg_cost,
                    exit_price=price,
                    gross_pnl=pnl + commission,
                    commission=commission,
                    net_pnl=pnl,
                    exit_reason=fill_event.signal_context.get("exit_reason", ""),
                    entry_signals=entry_signals,
                    exit_signals=exit_signals,
                    total_slippage_drag_cost=allocated_entry_drag + exit_drag,
                )
                self.closed_trades.append(trade)
                remaining = existing.quantity - qty
                if remaining <= Decimal("0.00001"):
                    del self.open_positions[symbol]
                else:
                    existing.quantity = remaining
                    if is_scale_out_fill and existing.scale_out_enabled:
                        self._activate_scale_out_runner(existing, price)
            elif existing is not None and existing.is_short:
                # Adding to an existing short
                new_qty = existing.quantity + qty
                existing.avg_cost = (existing.avg_cost * existing.quantity + price * qty) / new_qty
                existing.quantity = new_qty
                existing.entry_slippage_drag_cost += self._fill_slippage_drag_cost(fill_event)
                existing.entry_signals = self._merge_entry_signal_context(
                    existing.entry_signals,
                    fill_event.signal_context,
                )
                self._apply_entry_protection(existing, fill_event.signal_context, price, overwrite_existing=False)
            elif existing is None:
                # Opening a new short position (guard at top of SELL branch
                # already ensured no exit_reason is set at this point).
                pos = _Position(
                    symbol=symbol,
                    quantity=qty,
                    avg_cost=price,
                    entry_time=fill_event.timestamp,
                    commission=commission,
                    is_short=True,
                )
                pos.entry_signals = self._clone_signal_context(fill_event.signal_context)
                pos.entry_slippage_drag_cost = self._fill_slippage_drag_cost(fill_event)
                self._apply_entry_protection(pos, fill_event.signal_context, price, overwrite_existing=True)
                self.open_positions[symbol] = pos
            self.last_prices[symbol] = price

    @staticmethod
    def _to_decimal(value: Any) -> Decimal | None:
        if value is None:
            return None
        try:
            return Decimal(str(value))
        except (InvalidOperation, TypeError, ValueError):
            return None

    @staticmethod
    def _resolve_signal_price(signal_context: dict[str, Any], *keys: str) -> Decimal | None:
        for key in keys:
            value = BacktestPortfolio._to_decimal(signal_context.get(key))
            if value is not None and value > 0:
                return value
        return None

    @staticmethod
    def _clone_signal_context(signal_context: dict[str, Any] | None) -> dict[str, Any]:
        if not isinstance(signal_context, dict):
            return {}
        return dict(signal_context)

    @staticmethod
    def _merge_entry_signal_context(
        existing_context: dict[str, Any],
        new_context: dict[str, Any] | None,
    ) -> dict[str, Any]:
        merged = BacktestPortfolio._clone_signal_context(new_context)
        merged.update(existing_context)
        return merged

    @staticmethod
    def _coerce_float(value: Any) -> float | None:
        try:
            if value is None:
                return None
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _clip_unit_interval(value: float) -> float:
        return max(0.0, min(1.0, value))

    @staticmethod
    def _normalize_quality(score: float, threshold: float | None = None) -> float:
        if threshold is None or threshold >= 1.0:
            return BacktestPortfolio._clip_unit_interval(score)
        if score <= threshold:
            return 0.0
        return BacktestPortfolio._clip_unit_interval(
            (score - threshold) / max(1.0 - threshold, 1e-9)
        )

    @staticmethod
    def _extract_regime_at_entry(entry_signals: dict[str, Any]) -> str | None:
        if not isinstance(entry_signals, dict):
            return None
        for key in ("regime_at_entry", "current_regime", "regime"):
            value = entry_signals.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    @staticmethod
    def _compute_entry_signal_quality(
        entry_signals: dict[str, Any],
        side: OrderSide,
        entry_price: Decimal,
    ) -> float | None:
        if not isinstance(entry_signals, dict):
            return None

        explicit_quality = BacktestPortfolio._coerce_float(entry_signals.get("entry_signal_quality"))
        if explicit_quality is not None:
            return BacktestPortfolio._clip_unit_interval(explicit_quality)

        hybrid_score = BacktestPortfolio._coerce_float(entry_signals.get("hybrid_composite_score"))
        if hybrid_score is not None:
            threshold_key = "hybrid_long_threshold" if side == OrderSide.BUY else "hybrid_short_threshold"
            threshold = BacktestPortfolio._coerce_float(entry_signals.get(threshold_key))
            return BacktestPortfolio._normalize_quality(hybrid_score, threshold)

        if side == OrderSide.BUY:
            prob = BacktestPortfolio._coerce_float(entry_signals.get("prob_up"))
        else:
            prob = BacktestPortfolio._coerce_float(entry_signals.get("prob_down"))
        if prob is not None:
            threshold = BacktestPortfolio._coerce_float(entry_signals.get("confidence_threshold"))
            return BacktestPortfolio._normalize_quality(prob, threshold)

        rsi = BacktestPortfolio._coerce_float(entry_signals.get("rsi"))
        rsi_threshold = BacktestPortfolio._coerce_float(entry_signals.get("rsi_entry_threshold"))
        if rsi is not None and rsi_threshold is not None:
            if side == OrderSide.BUY:
                return BacktestPortfolio._clip_unit_interval(
                    (rsi_threshold - rsi) / max(rsi_threshold, 1.0)
                )
            return BacktestPortfolio._clip_unit_interval(
                (rsi - rsi_threshold) / max(100.0 - rsi_threshold, 1.0)
            )

        fast_sma = BacktestPortfolio._coerce_float(entry_signals.get("fast_sma"))
        slow_sma = BacktestPortfolio._coerce_float(entry_signals.get("slow_sma"))
        entry_price_float = float(entry_price) if entry_price > 0 else 0.0
        if fast_sma is not None and slow_sma is not None and entry_price_float > 0:
            spread_pct = abs(fast_sma - slow_sma) / entry_price_float
            return BacktestPortfolio._clip_unit_interval(spread_pct / 0.02)

        atr = BacktestPortfolio._coerce_float(entry_signals.get("atr"))
        if atr is not None and atr > 0:
            if side == OrderSide.BUY:
                channel_high = BacktestPortfolio._coerce_float(entry_signals.get("channel_high"))
                if channel_high is not None and entry_price_float > channel_high:
                    return BacktestPortfolio._clip_unit_interval(
                        (entry_price_float - channel_high) / atr
                    )
            else:
                channel_low = BacktestPortfolio._coerce_float(entry_signals.get("channel_low"))
                if channel_low is not None and entry_price_float < channel_low:
                    return BacktestPortfolio._clip_unit_interval(
                        (channel_low - entry_price_float) / atr
                    )

        return None

    @staticmethod
    def _compute_exit_timing_quality(
        exit_signals: dict[str, Any],
        exit_side: OrderSide,
        exit_price: Decimal,
    ) -> float | None:
        if not isinstance(exit_signals, dict):
            return None

        explicit_quality = BacktestPortfolio._coerce_float(exit_signals.get("exit_timing_quality"))
        if explicit_quality is not None:
            return BacktestPortfolio._clip_unit_interval(explicit_quality)

        high = BacktestPortfolio._coerce_float(exit_signals.get("trigger_bar_high"))
        low = BacktestPortfolio._coerce_float(exit_signals.get("trigger_bar_low"))
        exit_price_float = float(exit_price) if exit_price > 0 else None
        if high is not None and low is not None and exit_price_float is not None and high > low:
            if exit_side == OrderSide.SELL:
                return BacktestPortfolio._clip_unit_interval(
                    (exit_price_float - low) / (high - low)
                )
            return BacktestPortfolio._clip_unit_interval(
                (high - exit_price_float) / (high - low)
            )

        reason = str(exit_signals.get("exit_reason") or "").strip().lower()
        if reason == "take_profit":
            return 1.0
        if reason in {"stop_loss", "trailing_stop"}:
            return 0.0
        if reason:
            return 0.5
        return None

    @staticmethod
    def _compute_adverse_slippage_cost(
        *,
        side: OrderSide,
        quantity: Decimal,
        actual_price: Decimal,
        expected_price: Decimal,
    ) -> Decimal:
        if quantity <= 0 or actual_price <= 0 or expected_price <= 0:
            return Decimal("0")
        adverse_per_unit = (
            actual_price - expected_price
            if side == OrderSide.BUY
            else expected_price - actual_price
        )
        if adverse_per_unit <= 0:
            return Decimal("0")
        return adverse_per_unit * quantity

    @staticmethod
    def _fill_slippage_drag_cost(fill_event: FillEvent) -> Decimal:
        expected_price = BacktestPortfolio._resolve_signal_price(
            fill_event.signal_context,
            "expected_fill_price",
        )
        if expected_price is None:
            return Decimal("0")
        return BacktestPortfolio._compute_adverse_slippage_cost(
            side=fill_event.side,
            quantity=fill_event.quantity,
            actual_price=fill_event.price,
            expected_price=expected_price,
        )

    @staticmethod
    def _compute_trade_slippage_drag_bps(
        *,
        total_drag_cost: Decimal,
        entry_price: Decimal,
        quantity: Decimal,
    ) -> float:
        if total_drag_cost <= 0 or entry_price <= 0 or quantity <= 0:
            return 0.0
        notional = entry_price * quantity
        if notional <= 0:
            return 0.0
        return round(float((total_drag_cost / notional) * Decimal("10000")), 4)

    @staticmethod
    def _allocate_entry_slippage_drag(position: "_Position", quantity: Decimal) -> Decimal:
        if quantity <= 0 or position.quantity <= 0 or position.entry_slippage_drag_cost <= 0:
            return Decimal("0")
        allocated = position.entry_slippage_drag_cost * quantity / position.quantity
        position.entry_slippage_drag_cost -= allocated
        if position.entry_slippage_drag_cost < Decimal("0.00000001"):
            position.entry_slippage_drag_cost = Decimal("0")
        return allocated

    def _build_trade_record(
        self,
        *,
        trade_id: str,
        symbol: str,
        entry_time: datetime,
        exit_time: datetime,
        side: OrderSide,
        exit_side: OrderSide,
        quantity: Decimal,
        entry_price: Decimal,
        exit_price: Decimal,
        gross_pnl: Decimal,
        commission: Decimal,
        net_pnl: Decimal,
        exit_reason: str,
        entry_signals: dict[str, Any],
        exit_signals: dict[str, Any],
        total_slippage_drag_cost: Decimal = Decimal("0"),
    ) -> TradeRecord:
        return TradeRecord(
            trade_id=trade_id,
            symbol=symbol,
            entry_time=entry_time,
            exit_time=exit_time,
            side=side,
            exit_side=exit_side,
            quantity=quantity,
            entry_price=entry_price,
            exit_price=exit_price,
            gross_pnl=gross_pnl,
            commission=commission,
            net_pnl=net_pnl,
            hold_duration_minutes=(exit_time - entry_time).total_seconds() / 60,
            exit_reason=exit_reason,
            entry_signal_quality=self._compute_entry_signal_quality(entry_signals, side, entry_price),
            exit_timing_quality=self._compute_exit_timing_quality(exit_signals, exit_side, exit_price),
            slippage_drag_bps=self._compute_trade_slippage_drag_bps(
                total_drag_cost=total_slippage_drag_cost,
                entry_price=entry_price,
                quantity=quantity,
            ),
            regime_at_entry=self._extract_regime_at_entry(entry_signals),
            entry_signals=entry_signals,
            exit_signals=exit_signals,
        )

    @staticmethod
    def _compute_pct_price(
        *,
        entry_price: Decimal,
        pct_points: Decimal,
        is_short: bool,
        favorable: bool,
    ) -> Decimal | None:
        if entry_price <= 0 or pct_points <= 0:
            return None
        pct = pct_points / Decimal("100")
        if favorable:
            multiplier = Decimal("1") - pct if is_short else Decimal("1") + pct
        else:
            multiplier = Decimal("1") + pct if is_short else Decimal("1") - pct
        return entry_price * multiplier

    @staticmethod
    def _minimum_trade_quantity(symbol: str) -> Decimal:
        return Decimal("0.00000001") if "/" in symbol else Decimal("1")

    @staticmethod
    def _compute_partial_exit_quantity(
        symbol: str,
        quantity: Decimal,
        fraction: Decimal,
    ) -> Decimal | None:
        if quantity <= 0 or fraction <= 0:
            return None

        clipped_fraction = min(max(fraction, Decimal("0")), Decimal("1"))
        raw_partial = quantity * clipped_fraction
        step = BacktestPortfolio._minimum_trade_quantity(symbol)
        partial = raw_partial.quantize(step, rounding=ROUND_DOWN)
        if partial <= 0:
            return None

        remaining = quantity - partial
        if remaining < step:
            return None
        return partial

    def _derive_runner_trailing_pct(self, pos: "_Position") -> Decimal | None:
        if pos.trailing_stop_pct is not None and pos.trailing_stop_pct > 0:
            return pos.trailing_stop_pct
        if pos.initial_stop_loss_price is None or pos.avg_cost <= 0:
            return None

        stop_distance_pct = abs(pos.avg_cost - pos.initial_stop_loss_price) / pos.avg_cost * Decimal("100")
        return stop_distance_pct if stop_distance_pct > 0 else None

    def _activate_scale_out_runner(self, pos: "_Position", fill_price: Decimal) -> None:
        pos.scale_out_taken = True
        pos.take_profit_price = None

        if pos.move_stop_to_breakeven:
            pos.stop_loss_price = pos.avg_cost

        trailing_pct = self._derive_runner_trailing_pct(pos)
        if trailing_pct is None:
            pos.trailing_stop_active = False
            pos.trailing_stop_anchor_price = None
            pos.trailing_stop_price = None
            return

        pos.trailing_stop_pct = trailing_pct
        pos.trailing_stop_activation_pct = Decimal("0")
        pos.trailing_stop_active = True
        pos.trailing_stop_anchor_price = fill_price
        pos.trailing_stop_price = self._compute_pct_price(
            entry_price=fill_price,
            pct_points=trailing_pct,
            is_short=pos.is_short,
            favorable=False,
        )

    def _apply_entry_protection(
        self,
        pos: "_Position",
        signal_context: dict[str, Any],
        fill_price: Decimal,
        *,
        overwrite_existing: bool,
    ) -> None:
        protection = signal_context.get("position_protection", {})
        if not isinstance(protection, dict):
            protection = {}

        explicit_stop = self._resolve_signal_price(
            signal_context,
            "sl_price",
            "stop_loss_price",
        )
        explicit_tp = self._resolve_signal_price(
            signal_context,
            "tp_price",
            "take_profit_price",
        )
        stop_pct = self._to_decimal(protection.get("stop_loss_pct"))
        take_profit_pct = self._to_decimal(protection.get("take_profit_pct"))
        trailing_stop_pct = self._to_decimal(protection.get("trailing_stop_pct"))
        trailing_activation_pct = self._to_decimal(protection.get("trailing_activation_pct"))

        if overwrite_existing or pos.stop_loss_price is None:
            pos.stop_loss_price = explicit_stop or (
                self._compute_pct_price(
                    entry_price=fill_price,
                    pct_points=stop_pct,
                    is_short=pos.is_short,
                    favorable=False,
                ) if stop_pct is not None else None
            )

        if overwrite_existing or pos.take_profit_price is None:
            pos.take_profit_price = explicit_tp or (
                self._compute_pct_price(
                    entry_price=fill_price,
                    pct_points=take_profit_pct,
                    is_short=pos.is_short,
                    favorable=True,
                ) if take_profit_pct is not None else None
            )

        if overwrite_existing or pos.initial_stop_loss_price is None:
            pos.initial_stop_loss_price = pos.stop_loss_price

        scale_out_enabled = bool(protection.get("scale_out_enabled"))
        if scale_out_enabled and pos.take_profit_price is None:
            scale_out_enabled = False
        if overwrite_existing or not pos.scale_out_enabled:
            pos.scale_out_enabled = scale_out_enabled
        if overwrite_existing or pos.scale_out_fraction is None:
            pos.scale_out_fraction = self._to_decimal(protection.get("scale_out_fraction")) or Decimal("0.5")
        if overwrite_existing:
            pos.scale_out_taken = False
        if overwrite_existing or pos.move_stop_to_breakeven is None:
            pos.move_stop_to_breakeven = bool(protection.get("move_stop_to_breakeven", True))

        if trailing_stop_pct is not None and trailing_stop_pct > 0:
            if overwrite_existing or pos.trailing_stop_pct is None:
                pos.trailing_stop_pct = trailing_stop_pct
            if overwrite_existing or pos.trailing_stop_activation_pct is None:
                pos.trailing_stop_activation_pct = max(
                    trailing_activation_pct or Decimal("0"),
                    Decimal("0"),
                )
            if overwrite_existing or pos.trailing_stop_anchor_price is None:
                pos.trailing_stop_anchor_price = fill_price
            if overwrite_existing:
                if pos.scale_out_enabled:
                    pos.trailing_stop_active = False
                    pos.trailing_stop_price = None
                elif pos.trailing_stop_activation_pct and pos.trailing_stop_activation_pct > 0:
                    pos.trailing_stop_active = False
                    pos.trailing_stop_price = None
                else:
                    pos.trailing_stop_active = True
                    pos.trailing_stop_price = self._compute_pct_price(
                        entry_price=fill_price,
                        pct_points=pos.trailing_stop_pct,
                        is_short=pos.is_short,
                        favorable=False,
                    )

    def _update_trailing_stop(self, pos: "_Position", high: Decimal, low: Decimal) -> None:
        if pos.trailing_stop_pct is None or pos.trailing_stop_pct <= 0:
            return
        if pos.scale_out_enabled and not pos.scale_out_taken:
            return

        activation_pct = pos.trailing_stop_activation_pct or Decimal("0")
        if not pos.trailing_stop_active:
            activation_price = self._compute_pct_price(
                entry_price=pos.avg_cost,
                pct_points=activation_pct,
                is_short=pos.is_short,
                favorable=True,
            )
            if activation_price is None:
                return

            if pos.is_short:
                if low <= activation_price:
                    pos.trailing_stop_active = True
                    pos.trailing_stop_anchor_price = min(
                        pos.trailing_stop_anchor_price or pos.avg_cost,
                        low,
                    )
            elif high >= activation_price:
                pos.trailing_stop_active = True
                pos.trailing_stop_anchor_price = max(
                    pos.trailing_stop_anchor_price or pos.avg_cost,
                    high,
                )
        else:
            if pos.is_short:
                pos.trailing_stop_anchor_price = min(
                    pos.trailing_stop_anchor_price or pos.avg_cost,
                    low,
                )
            else:
                pos.trailing_stop_anchor_price = max(
                    pos.trailing_stop_anchor_price or pos.avg_cost,
                    high,
                )

        if pos.trailing_stop_active and pos.trailing_stop_anchor_price is not None:
            pos.trailing_stop_price = self._compute_pct_price(
                entry_price=pos.trailing_stop_anchor_price,
                pct_points=pos.trailing_stop_pct,
                is_short=pos.is_short,
                favorable=False,
            )

    def update_price(self, symbol: str, price: Decimal, timestamp: datetime) -> None:
        self.last_prices[symbol] = price

    def take_snapshot(self, timestamp: datetime) -> None:
        self.equity_history.append((timestamp, self.equity))
        eq = self.equity
        exposure = float(self.positions_value / eq) if eq > 0 else 0.0
        self.exposure_history.append((timestamp, exposure))

    def get_symbol_exposure(self, symbol: str) -> Decimal:
        pos = self.open_positions.get(symbol)
        if pos is None:
            return Decimal("0")
        return pos.quantity * self.last_prices.get(symbol, pos.avg_cost)

    def get_sector_exposure(self, sector: str) -> Decimal:
        total = Decimal("0")
        for sym, pos in self.open_positions.items():
            if self._symbol_sectors.get(sym) == sector:
                total += pos.quantity * self.last_prices.get(sym, pos.avg_cost)
        return total

    def set_symbol_sector(self, symbol: str, sector: str) -> None:
        self._symbol_sectors[symbol] = sector

    def check_stop_triggers(
        self,
        symbol: str,
        high: Decimal,
        low: Decimal,
        close: Decimal,
        timestamp: datetime,
    ) -> list[SignalEvent]:
        """Check if any open positions hit their stop loss or take profit."""
        signals: list[SignalEvent] = []
        pos = self.open_positions.get(symbol)
        if pos is None:
            return signals

        trailing_price = pos.trailing_stop_price if pos.trailing_stop_active else None

        # Long: SL fires on low, TP fires on high.
        # Short: SL fires on high, TP fires on low. Exit side is reversed.
        if not pos.is_short:
            exit_side = OrderSide.SELL
            sl_hit = bool(pos.stop_loss_price and low <= pos.stop_loss_price)
            tp_hit = bool(pos.take_profit_price and high >= pos.take_profit_price)
            trailing_hit = bool(trailing_price and low <= trailing_price)
        else:
            exit_side = OrderSide.BUY
            sl_hit = bool(pos.stop_loss_price and high >= pos.stop_loss_price)
            tp_hit = bool(pos.take_profit_price and low <= pos.take_profit_price)
            trailing_hit = bool(trailing_price and high >= trailing_price)

        if sl_hit:
            signals.append(SignalEvent(
                timestamp=timestamp,
                symbol=symbol,
                side=exit_side,
                order_type=OrderType.STOP,
                quantity=pos.quantity,
                limit_price=pos.stop_loss_price,
                stop_price=pos.stop_loss_price,
                strategy_id="risk_stop",
                signal_context={"exit_reason": "stop_loss"},
            ))
        elif trailing_hit:
            signals.append(SignalEvent(
                timestamp=timestamp,
                symbol=symbol,
                side=exit_side,
                order_type=OrderType.STOP,
                quantity=pos.quantity,
                limit_price=trailing_price,
                stop_price=trailing_price,
                strategy_id="risk_stop",
                signal_context={"exit_reason": "trailing_stop"},
            ))
        elif tp_hit:
            quantity = pos.quantity
            signal_context = {"exit_reason": "take_profit"}
            if pos.scale_out_enabled and not pos.scale_out_taken and pos.scale_out_fraction is not None:
                partial_qty = self._compute_partial_exit_quantity(
                    symbol,
                    pos.quantity,
                    pos.scale_out_fraction,
                )
                if partial_qty is not None:
                    quantity = partial_qty
                    signal_context["scale_out_exit"] = True
                    signal_context["scale_out_stage"] = "tp1"
            signals.append(SignalEvent(
                timestamp=timestamp,
                symbol=symbol,
                side=exit_side,
                order_type=OrderType.LIMIT,
                quantity=quantity,
                limit_price=pos.take_profit_price,
                strategy_id="risk_stop",
                signal_context=signal_context,
            ))
        else:
            # Ratchet the stop only after checking the current bar against the
            # previously active stop level. This avoids optimistic same-bar
            # high-then-low assumptions that would tighten the stop using
            # information not known when the bar began.
            self._update_trailing_stop(pos, high, low)
        return signals

    def close_position(
        self,
        symbol: str,
        price: Decimal,
        timestamp: datetime,
        reason: str = "",
    ) -> None:
        pos = self.open_positions.get(symbol)
        if pos is None:
            return
        if pos.is_short:
            pnl = (pos.avg_cost - price) * pos.quantity
            self.cash -= pos.quantity * price  # cost to cover the short
            trade_side = OrderSide.SELL
            exit_side = OrderSide.BUY
        else:
            pnl = (price - pos.avg_cost) * pos.quantity
            self.cash += pos.quantity * price  # proceeds from selling the long
            trade_side = OrderSide.BUY
            exit_side = OrderSide.SELL
        entry_signals = self._clone_signal_context(pos.entry_signals)
        exit_signals = {"exit_reason": reason} if reason else {}
        trade = self._build_trade_record(
            trade_id=f"{symbol}_{timestamp.timestamp()}_close",
            symbol=symbol,
            entry_time=pos.entry_time,
            exit_time=timestamp,
            side=trade_side,
            exit_side=exit_side,
            quantity=pos.quantity,
            entry_price=pos.avg_cost,
            exit_price=price,
            gross_pnl=pnl,
            commission=Decimal("0"),
            net_pnl=pnl,
            exit_reason=reason,
            entry_signals=entry_signals,
            exit_signals=exit_signals,
            total_slippage_drag_cost=pos.entry_slippage_drag_cost,
        )
        self.closed_trades.append(trade)
        del self.open_positions[symbol]


class _Position:
    def __init__(
        self,
        symbol: str,
        quantity: Decimal,
        avg_cost: Decimal,
        entry_time: datetime,
        commission: Decimal = Decimal("0"),
        is_short: bool = False,
    ) -> None:
        self.symbol = symbol
        self.quantity = quantity
        self.avg_cost = avg_cost
        self.entry_time = entry_time
        self.commission = commission
        self.is_short = is_short
        self.stop_loss_price: Decimal | None = None
        self.initial_stop_loss_price: Decimal | None = None
        self.take_profit_price: Decimal | None = None
        self.trailing_stop_pct: Decimal | None = None
        self.trailing_stop_activation_pct: Decimal | None = None
        self.trailing_stop_anchor_price: Decimal | None = None
        self.trailing_stop_price: Decimal | None = None
        self.trailing_stop_active: bool = False
        self.scale_out_enabled: bool = False
        self.scale_out_fraction: Decimal | None = None
        self.scale_out_taken: bool = False
        self.move_stop_to_breakeven: bool | None = None
        self.entry_slippage_drag_cost: Decimal = Decimal("0")
        self.entry_signals: dict[str, Any] = {}
