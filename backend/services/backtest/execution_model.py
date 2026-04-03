"""
Backtest execution model — simulates realistic order fills.

Models:
  - Slippage: fixed bps, ATR-based, or volume-impact
  - Fees: per-share (equity), maker/taker (crypto), tiered
  - Partial fills: probability based on order size vs volume
  - Liquidity: reject if order too large relative to bar volume
  - Latency: artificial delay to simulate processing time
"""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid4

from core.models.entities import Fill
from core.models.enums import LiquidityType, OrderSide, OrderType
from core.models.events import BarEvent, FillEvent, SignalEvent

logger = logging.getLogger(__name__)


@dataclass
class ExecutionModelConfig:
    # Slippage
    slippage_model: str = "fixed_bps"      # "fixed_bps", "atr_based", "volume_impact"
    slippage_fixed_bps: float = 2.0        # 2bps = 0.02% slippage per side
    slippage_atr_multiplier: float = 0.1   # slippage = 0.1 × ATR
    slippage_volume_impact_pct: float = 0.1  # each 1% of volume = 0.1bps extra

    # Fees
    fee_model: str = "per_share"           # "per_share", "maker_taker", "zero"
    fee_per_share: Decimal = Decimal("0.005")  # $0.005/share (Alpaca is $0, but model fees for realism)
    fee_min_per_order: Decimal = Decimal("1.00")
    maker_fee_bps: float = 0.0             # Alpaca equities: $0 commissions
    taker_fee_bps: float = 0.0
    crypto_taker_fee_bps: float = 25.0     # 0.25% for crypto (Alpaca crypto)
    crypto_maker_fee_bps: float = 15.0

    # Partial fills
    partial_fill_enabled: bool = True
    partial_fill_volume_threshold: float = 0.05  # if order > 5% of bar volume, may partial fill
    partial_fill_probability: float = 0.3   # 30% chance of partial fill when above threshold

    # Liquidity
    max_order_volume_pct: float = 10.0     # max order = 10% of bar volume
    reject_zero_volume: bool = True

    # Latency
    simulated_latency_ms: int = 50         # 50ms simulated processing latency


class ExecutionModel:
    """
    Converts a strategy SignalEvent into one or more FillEvents
    by applying realistic market impact, fees, and constraints.
    """

    def __init__(self, config: ExecutionModelConfig) -> None:
        self.cfg = config
        self._atr_cache: dict[str, float] = {}  # symbol → current ATR

    def process_signal(
        self,
        signal: SignalEvent,
        portfolio: Any,
        current_bar: BarEvent | None,
        timestamp: datetime,
    ) -> list[FillEvent]:
        """
        Process a trading signal and return fill events.
        Returns empty list if order cannot be filled.
        """
        if signal.order_type == OrderType.MARKET:
            return self._fill_market_order(signal, portfolio, current_bar, timestamp)
        elif signal.order_type == OrderType.LIMIT:
            return self._fill_limit_order(signal, portfolio, current_bar, timestamp)
        elif signal.order_type == OrderType.STOP:
            return self._fill_stop_order(signal, portfolio, current_bar, timestamp)
        return []

    def _fill_market_order(
        self,
        signal: SignalEvent,
        portfolio: Any,
        bar: BarEvent | None,
        timestamp: datetime,
    ) -> list[FillEvent]:
        if bar is None:
            return []

        candle = bar.candle
        bar_volume = float(candle.volume)

        # Liquidity check
        order_size = float(signal.quantity)
        if self.cfg.reject_zero_volume and bar_volume == 0:
            logger.debug("Rejected: zero volume bar for %s at %s", signal.symbol, timestamp)
            return []

        max_fillable = bar_volume * (self.cfg.max_order_volume_pct / 100)
        if order_size > max_fillable and max_fillable > 0:
            if self.cfg.partial_fill_enabled and random.random() < self.cfg.partial_fill_probability:
                order_size = min(order_size, max_fillable * random.uniform(0.5, 0.9))
                order_size = max(1.0, round(order_size))
                logger.debug("Partial fill: %.0f shares for %s", order_size, signal.symbol)
            else:
                order_size = min(order_size, max_fillable)

        # Fill at the bar's closing price: signals are generated based on the
        # close, so filling at close is self-consistent and avoids look-ahead
        # bias. Filling at the same bar's open (which precedes the close that
        # triggered the signal) would be look-ahead and inflates returns.
        # TODO: for a more realistic simulation, defer fills to the next bar's
        # open by queuing a PendingOrder event; close-fills are a sound
        # approximation (MOC-style) in the meantime.
        base_price = float(candle.close)

        # Apply slippage
        slippage_bps = self._compute_slippage(
            symbol=signal.symbol,
            order_size=order_size,
            bar_volume=bar_volume,
            side=signal.side,
        )
        slippage_multiplier = slippage_bps / 10000
        if signal.side == OrderSide.BUY:
            fill_price = base_price * (1 + slippage_multiplier)
        else:
            fill_price = base_price * (1 - slippage_multiplier)

        fill_price_decimal = Decimal(str(round(fill_price, 4)))
        quantity_decimal = Decimal(str(round(order_size, 8 if "/" in signal.symbol else 0)))

        # Compute commission
        commission = self._compute_commission(quantity_decimal, fill_price_decimal, signal.symbol)

        # Cash check
        if signal.side == OrderSide.BUY:
            required_cash = fill_price_decimal * quantity_decimal + commission
            if portfolio.cash < required_cash:
                # Reduce size to fit available cash
                max_qty = (portfolio.cash - commission) / fill_price_decimal
                if max_qty <= 0:
                    logger.debug("Insufficient cash for %s signal", signal.symbol)
                    return []
                quantity_decimal = Decimal(str(round(float(max_qty), 8 if "/" in signal.symbol else 0)))
                commission = self._compute_commission(quantity_decimal, fill_price_decimal, signal.symbol)

        if quantity_decimal <= 0:
            return []

        fill_timestamp = timestamp + timedelta(milliseconds=self.cfg.simulated_latency_ms)

        fill = Fill(
            id=uuid4(),
            order_id=uuid4(),
            quantity=quantity_decimal,
            price=fill_price_decimal,
            commission=commission,
            fill_time=fill_timestamp,
            liquidity_type=LiquidityType.TAKER,
        )

        return [FillEvent(
            timestamp=fill_timestamp,
            fill=fill,
            order_id=str(fill.order_id),
            symbol=signal.symbol,
            side=signal.side,
            quantity=quantity_decimal,
            price=fill_price_decimal,
            commission=commission,
            signal_context=signal.signal_context,
        )]

    def _fill_limit_order(
        self,
        signal: SignalEvent,
        portfolio: Any,
        bar: BarEvent | None,
        timestamp: datetime,
    ) -> list[FillEvent]:
        """
        Simulate limit order fill: only fills if price crosses limit.
        Assumes FIFO queue position — may not fill even if price is touched.
        """
        if bar is None or signal.limit_price is None:
            return []

        candle = bar.candle
        limit_px = float(signal.limit_price)

        can_fill = False
        if signal.side == OrderSide.BUY and float(candle.low) <= limit_px:
            can_fill = True
        elif signal.side == OrderSide.SELL and float(candle.high) >= limit_px:
            can_fill = True

        if not can_fill:
            return []

        # At the limit price — no adverse slippage for maker
        fill_price = Decimal(str(limit_px))
        quantity = signal.quantity
        commission = self._compute_commission(quantity, fill_price, signal.symbol, is_maker=True)

        fill = Fill(
            id=uuid4(),
            order_id=uuid4(),
            quantity=quantity,
            price=fill_price,
            commission=commission,
            fill_time=timestamp + timedelta(milliseconds=self.cfg.simulated_latency_ms),
            liquidity_type=LiquidityType.MAKER,
        )

        return [FillEvent(
            timestamp=fill.fill_time,
            fill=fill,
            order_id=str(fill.order_id),
            symbol=signal.symbol,
            side=signal.side,
            quantity=quantity,
            price=fill_price,
            commission=commission,
            signal_context=signal.signal_context,
        )]

    def _fill_stop_order(
        self,
        signal: SignalEvent,
        portfolio: Any,
        bar: BarEvent | None,
        timestamp: datetime,
    ) -> list[FillEvent]:
        """
        Simulate stop order fill (used for SL exits).

        STOP SELL fires when low <= stop_price. If the bar opens below the stop
        (gap down), the fill happens at the open price (slippage vs. the stop).
        STOP BUY fires when high >= stop_price. If the bar opens above the stop
        (gap up), the fill happens at the open price.

        This ensures SL exits are capped at their nominal price rather than
        sliding to the bar close on large-move days.
        """
        if bar is None or signal.limit_price is None:
            return []

        candle = bar.candle
        stop_px = float(signal.limit_price)
        bar_open = float(candle.open)

        if signal.side == OrderSide.SELL:
            # Stop-sell: fires when bar touches/crosses below stop
            if float(candle.low) > stop_px:
                return []  # stop not reached this bar
            # Gap-down protection: if bar opened below stop, fill at open
            fill_price = Decimal(str(bar_open if bar_open <= stop_px else stop_px))
        else:  # BUY (covering a short)
            # Stop-buy: fires when bar touches/crosses above stop
            if float(candle.high) < stop_px:
                return []  # stop not reached this bar
            # Gap-up protection: if bar opened above stop, fill at open
            fill_price = Decimal(str(bar_open if bar_open >= stop_px else stop_px))

        quantity = signal.quantity
        commission = self._compute_commission(quantity, fill_price, signal.symbol)

        fill = Fill(
            id=uuid4(),
            order_id=uuid4(),
            quantity=quantity,
            price=fill_price,
            commission=commission,
            fill_time=timestamp + timedelta(milliseconds=self.cfg.simulated_latency_ms),
            liquidity_type=LiquidityType.TAKER,
        )

        return [FillEvent(
            timestamp=fill.fill_time,
            fill=fill,
            order_id=str(fill.order_id),
            symbol=signal.symbol,
            side=signal.side,
            quantity=quantity,
            price=fill_price,
            commission=commission,
            signal_context=signal.signal_context,
        )]

    def _compute_slippage(
        self,
        symbol: str,
        order_size: float,
        bar_volume: float,
        side: OrderSide,
    ) -> float:
        """Return slippage in basis points."""
        if self.cfg.slippage_model == "fixed_bps":
            return self.cfg.slippage_fixed_bps

        elif self.cfg.slippage_model == "atr_based":
            # Price-relative: slippage = atr_multiplier × ATR / mid_price × 10000
            # Requires ATR to be pre-loaded into cache
            atr = self._atr_cache.get(symbol, 0.0)
            return (atr * self.cfg.slippage_atr_multiplier) * 100  # rough approximation

        elif self.cfg.slippage_model == "volume_impact":
            # Market impact grows with order size relative to volume
            volume_fraction = (order_size / bar_volume * 100) if bar_volume > 0 else 0
            return self.cfg.slippage_fixed_bps + (
                volume_fraction * self.cfg.slippage_volume_impact_pct
            )

        return self.cfg.slippage_fixed_bps

    def _compute_commission(
        self,
        quantity: Decimal,
        price: Decimal,
        symbol: str = "",
        is_maker: bool = False,
    ) -> Decimal:
        """Compute commission for an order."""
        if self.cfg.fee_model == "zero":
            return Decimal("0")

        if "/" in symbol:
            fee_bps = self.cfg.crypto_maker_fee_bps if is_maker else self.cfg.crypto_taker_fee_bps
            return quantity * price * Decimal(str(fee_bps / 10000))

        if self.cfg.fee_model == "per_share":
            raw = quantity * self.cfg.fee_per_share
            return max(raw, self.cfg.fee_min_per_order)

        if self.cfg.fee_model == "maker_taker":
            fee_bps = self.cfg.maker_fee_bps if is_maker else self.cfg.taker_fee_bps
            return quantity * price * Decimal(str(fee_bps / 10000))

        return Decimal("0")

    def update_atr(self, symbol: str, atr: float) -> None:
        """Update cached ATR for a symbol (used by ATR-based slippage model)."""
        self._atr_cache[symbol] = atr
