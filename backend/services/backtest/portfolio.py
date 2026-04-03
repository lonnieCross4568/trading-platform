"""
Backtest portfolio simulator.
Tracks cash, positions, P&L, equity history, and stop/TP triggers.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from decimal import Decimal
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

        if fill_event.side == OrderSide.BUY:
            cost = qty * price + commission
            self.cash -= cost
            if existing is not None and existing.is_short:
                # Covering an existing short position
                pnl = (existing.avg_cost - price) * qty - commission
                trade = TradeRecord(
                    trade_id=f"{symbol}_{fill_event.timestamp.timestamp()}",
                    symbol=symbol,
                    entry_time=existing.entry_time,
                    exit_time=fill_event.timestamp,
                    side=OrderSide.SELL,
                    quantity=qty,
                    entry_price=existing.avg_cost,
                    exit_price=price,
                    gross_pnl=pnl + commission,
                    commission=commission,
                    net_pnl=pnl,
                    hold_duration_minutes=(
                        fill_event.timestamp - existing.entry_time
                    ).total_seconds() / 60,
                    exit_reason=fill_event.signal_context.get("exit_reason", ""),
                )
                self.closed_trades.append(trade)
                remaining = existing.quantity - qty
                if remaining <= Decimal("0.00001"):
                    del self.open_positions[symbol]
                else:
                    existing.quantity = remaining
            elif existing is not None:
                # Adding to an existing long
                new_qty = existing.quantity + qty
                existing.avg_cost = (existing.avg_cost * existing.quantity + price * qty) / new_qty
                existing.quantity = new_qty
            else:
                # Opening a new long
                self.open_positions[symbol] = _Position(
                    symbol=symbol,
                    quantity=qty,
                    avg_cost=price,
                    entry_time=fill_event.timestamp,
                    commission=commission,
                )
            self.last_prices[symbol] = price

        elif fill_event.side == OrderSide.SELL:
            proceeds = qty * price - commission
            self.cash += proceeds
            if existing is not None and not existing.is_short:
                # Closing an existing long position
                pnl = (price - existing.avg_cost) * qty - commission
                trade = TradeRecord(
                    trade_id=f"{symbol}_{fill_event.timestamp.timestamp()}",
                    symbol=symbol,
                    entry_time=existing.entry_time,
                    exit_time=fill_event.timestamp,
                    side=OrderSide.BUY,
                    quantity=qty,
                    entry_price=existing.avg_cost,
                    exit_price=price,
                    gross_pnl=pnl + commission,
                    commission=commission,
                    net_pnl=pnl,
                    hold_duration_minutes=(
                        fill_event.timestamp - existing.entry_time
                    ).total_seconds() / 60,
                    exit_reason=fill_event.signal_context.get("exit_reason", ""),
                )
                self.closed_trades.append(trade)
                remaining = existing.quantity - qty
                if remaining <= Decimal("0.00001"):
                    del self.open_positions[symbol]
                else:
                    existing.quantity = remaining
            elif existing is None:
                # Opening a new short position
                self.open_positions[symbol] = _Position(
                    symbol=symbol,
                    quantity=qty,
                    avg_cost=price,
                    entry_time=fill_event.timestamp,
                    commission=commission,
                    is_short=True,
                )

    def update_price(self, symbol: str, price: Decimal, timestamp: datetime) -> None:
        self.last_prices[symbol] = price

    def take_snapshot(self, timestamp: datetime) -> None:
        self.equity_history.append((timestamp, self.equity))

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

        # Long: SL fires on low, TP fires on high.
        # Short: SL fires on high, TP fires on low. Exit side is reversed.
        if not pos.is_short:
            exit_side = OrderSide.SELL
            sl_hit = bool(pos.stop_loss_price and low <= pos.stop_loss_price)
            tp_hit = bool(pos.take_profit_price and high >= pos.take_profit_price)
        else:
            exit_side = OrderSide.BUY
            sl_hit = bool(pos.stop_loss_price and high >= pos.stop_loss_price)
            tp_hit = bool(pos.take_profit_price and low <= pos.take_profit_price)

        if sl_hit:
            signals.append(SignalEvent(
                timestamp=timestamp,
                symbol=symbol,
                side=exit_side,
                order_type=OrderType.MARKET,
                quantity=pos.quantity,
                strategy_id="risk_stop",
                signal_context={"exit_reason": "stop_loss"},
            ))
        elif tp_hit:
            signals.append(SignalEvent(
                timestamp=timestamp,
                symbol=symbol,
                side=exit_side,
                order_type=OrderType.MARKET,
                quantity=pos.quantity,
                strategy_id="risk_stop",
                signal_context={"exit_reason": "take_profit"},
            ))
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
        else:
            pnl = (price - pos.avg_cost) * pos.quantity
            self.cash += pos.quantity * price  # proceeds from selling the long
            trade_side = OrderSide.BUY
        trade = TradeRecord(
            trade_id=f"{symbol}_{timestamp.timestamp()}_close",
            symbol=symbol,
            entry_time=pos.entry_time,
            exit_time=timestamp,
            side=trade_side,
            quantity=pos.quantity,
            entry_price=pos.avg_cost,
            exit_price=price,
            gross_pnl=pnl,
            commission=Decimal("0"),
            net_pnl=pnl,
            hold_duration_minutes=(timestamp - pos.entry_time).total_seconds() / 60,
            exit_reason=reason,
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
        self.take_profit_price: Decimal | None = None
