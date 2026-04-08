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
from decimal import Decimal, ROUND_DOWN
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
    slippage_fixed_bps: float = 10.0       # legacy single-value fallback (kept for compat)
    # Asset-class-aware defaults (used when slippage_model == "fixed_bps"):
    #   Equities: ~10bps reflects spread + market impact for mid-cap liquid names
    #   Crypto:   ~40bps reflects wider spreads and higher volatility on Alpaca/Coinbase
    equity_slippage_bps: float = 10.0
    crypto_slippage_bps: float = 40.0
    slippage_atr_multiplier: float = 0.1   # slippage = 0.1 × ATR
    slippage_volume_impact_pct: float = 0.1  # each 1% of volume = 0.1bps extra

    # Bid-ask spread cost — applied on every market order as a half-spread
    # adjustment to fill price (separate from slippage/market impact).
    # Set to 0 to disable (backward compat default).
    equity_half_spread_bps: float = 0.0    # ~1-2 bps for liquid large-cap equities
    crypto_half_spread_bps: float = 0.0    # ~5-10 bps for crypto on Alpaca/Coinbase

    # Fees
    fee_model: str = "per_share"           # "per_share", "maker_taker", "zero"
    fee_per_share: Decimal = Decimal("0.005")  # $0.005/share (Alpaca is $0, but model fees for realism)
    fee_min_per_order: Decimal = Decimal("0.00")  # No per-order minimum — Alpaca has no floor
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

    # TWAP slicing (implemented in the backtest engine). These fields live on
    # the execution config so backtests can opt into parent-order scheduling
    # without introducing a separate execution-settings object.
    twap_enabled: bool = False
    twap_slices: int = 4
    twap_min_order_volume_pct: float = 5.0

    # Latency
    simulated_latency_ms: int = 50         # 50ms simulated processing latency

    # Reproducibility — seed the internal RNG for deterministic backtests.
    # None = unseeded (live trading / exploratory use).
    # Set to any integer for fully reproducible fill outcomes.
    random_seed: int | None = 42


class ExecutionModel:
    """
    Converts a strategy SignalEvent into one or more FillEvents
    by applying realistic market impact, fees, and constraints.
    """

    def __init__(self, config: ExecutionModelConfig) -> None:
        self.cfg = config
        self._atr_cache: dict[str, float] = {}  # symbol → current ATR
        # Use a seeded Random instance so partial-fill outcomes are reproducible
        # across backtest runs with the same config. Falls back to random.random()
        # semantics when seed is None (live trading / manual exploration).
        self._rng = random.Random(config.random_seed)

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

    def process_pair_entry_signals(
        self,
        signals: list[SignalEvent],
        portfolio: Any,
        current_bars: dict[str, BarEvent | None],
        timestamp: datetime,
    ) -> list[FillEvent]:
        """
        Fill a pair entry as a coordinated batch.

        Both legs are scaled to the weakest executable leg so the pair stays
        approximately market-neutral even when one bar has less liquidity.
        """
        prepared: list[tuple[SignalEvent, float, float, str, float]] = []
        pair_fill_ratio = 1.0

        for signal in signals:
            if signal.order_type != OrderType.MARKET:
                return []

            context = self._resolve_market_order_context(
                signal=signal,
                portfolio=portfolio,
                bar=current_bars.get(signal.symbol),
                timestamp=timestamp,
            )
            if context is None:
                return []

            is_exit_signal, base_price, bar_volume, reference_source = context
            if is_exit_signal:
                return []

            requested_qty = float(signal.quantity)
            if requested_qty <= 0:
                return []

            available_qty = self._resolve_entry_order_size(
                symbol=signal.symbol,
                requested_qty=requested_qty,
                bar_volume=bar_volume,
            )
            if available_qty <= 0:
                return []

            pair_fill_ratio = min(pair_fill_ratio, available_qty / requested_qty)
            prepared.append((signal, base_price, bar_volume, reference_source, requested_qty))

        if pair_fill_ratio <= 0:
            return []

        staged: list[tuple[SignalEvent, Decimal, float, float, str]] = []
        for signal, base_price, bar_volume, reference_source, requested_qty in prepared:
            scaled_qty = self._quantize_quantity(signal.symbol, requested_qty * pair_fill_ratio)
            if scaled_qty <= 0:
                return []
            staged.append((signal, scaled_qty, base_price, bar_volume, reference_source))

        buy_scale_ratio = self._resolve_pair_buy_scale_ratio(staged, portfolio)
        if buy_scale_ratio <= 0:
            return []
        if buy_scale_ratio < 1.0:
            pair_fill_ratio *= buy_scale_ratio
            rescaled: list[tuple[SignalEvent, Decimal, float, float, str]] = []
            for signal, quantity, base_price, bar_volume, reference_source in staged:
                adjusted = self._quantize_quantity(signal.symbol, float(quantity) * buy_scale_ratio)
                if adjusted <= 0:
                    return []
                rescaled.append((signal, adjusted, base_price, bar_volume, reference_source))
            staged = rescaled

        fills: list[FillEvent] = []
        for signal, quantity, base_price, bar_volume, reference_source in staged:
            fill = self._build_market_fill_event(
                signal=signal,
                quantity=quantity,
                base_price=base_price,
                bar_volume=bar_volume,
                timestamp=timestamp,
                reference_source=reference_source,
                extra_context={
                    "pair_fill_ratio": pair_fill_ratio,
                    "pair_requested_quantity": float(signal.quantity),
                },
            )
            if fill is None:
                return []
            fills.append(fill)
        return fills

    def _fill_market_order(
        self,
        signal: SignalEvent,
        portfolio: Any,
        bar: BarEvent | None,
        timestamp: datetime,
    ) -> list[FillEvent]:
        context = self._resolve_market_order_context(
            signal=signal,
            portfolio=portfolio,
            bar=bar,
            timestamp=timestamp,
        )
        if context is None:
            return []

        is_exit_signal, base_price, bar_volume, reference_source = context
        order_size = float(signal.quantity)
        if not is_exit_signal:
            order_size = self._resolve_entry_order_size(
                symbol=signal.symbol,
                requested_qty=order_size,
                bar_volume=bar_volume,
            )

        quantity_decimal = self._quantize_quantity(signal.symbol, order_size)
        if quantity_decimal <= 0:
            return []

        if signal.side == OrderSide.BUY and not is_exit_signal:
            fill_price_decimal, _ = self._compute_market_fill_price(
                symbol=signal.symbol,
                side=signal.side,
                quantity=quantity_decimal,
                base_price=base_price,
                bar_volume=bar_volume,
            )
            affordable_qty = self._max_affordable_buy_quantity(
                cash=portfolio.cash,
                fill_price=fill_price_decimal,
                symbol=signal.symbol,
            )
            if affordable_qty <= 0:
                logger.debug("Insufficient cash for %s signal", signal.symbol)
                return []
            if affordable_qty < quantity_decimal:
                quantity_decimal = affordable_qty

        fill = self._build_market_fill_event(
            signal=signal,
            quantity=quantity_decimal,
            base_price=base_price,
            bar_volume=bar_volume,
            timestamp=timestamp,
            reference_source=reference_source,
        )
        if fill is None:
            return []
        return [fill]

    def _resolve_market_order_context(
        self,
        *,
        signal: SignalEvent,
        portfolio: Any,
        bar: BarEvent | None,
        timestamp: datetime,
    ) -> tuple[bool, float, float, str] | None:
        is_exit_signal = self._is_position_reducing_signal(signal, portfolio)

        if bar is None:
            if not is_exit_signal:
                return None
            last_prices = getattr(portfolio, "last_prices", {})
            base_price_raw = last_prices.get(signal.symbol) if isinstance(last_prices, dict) else None
            if base_price_raw is None:
                logger.debug(
                    "Rejected market exit for %s at %s: no last price available",
                    signal.symbol,
                    timestamp,
                )
                return None
            return is_exit_signal, float(base_price_raw), 0.0, "last_price"

        candle = bar.candle
        bar_volume = float(candle.volume)
        if not is_exit_signal and self.cfg.reject_zero_volume and bar_volume == 0:
            logger.debug("Rejected: zero volume bar for %s at %s", signal.symbol, timestamp)
            return None

        return is_exit_signal, float(candle.close), bar_volume, "bar_close"

    def _resolve_entry_order_size(
        self,
        *,
        symbol: str,
        requested_qty: float,
        bar_volume: float,
    ) -> float:
        if requested_qty <= 0:
            return 0.0
        max_fillable = bar_volume * (self.cfg.max_order_volume_pct / 100)
        if requested_qty <= max_fillable or max_fillable <= 0:
            return requested_qty
        if self.cfg.partial_fill_enabled and self._rng.random() < self.cfg.partial_fill_probability:
            adjusted = min(requested_qty, max_fillable * self._rng.uniform(0.5, 0.9))
        else:
            adjusted = min(requested_qty, max_fillable)
        logger.debug("Entry quantity clipped for %s: requested=%s adjusted=%s", symbol, requested_qty, adjusted)
        return max(adjusted, 0.0)

    @staticmethod
    def _minimum_trade_quantity(symbol: str) -> Decimal:
        return Decimal("0.00000001") if "/" in symbol else Decimal("1")

    def _quantize_quantity(self, symbol: str, raw_quantity: float | Decimal) -> Decimal:
        try:
            quantity = Decimal(str(raw_quantity))
        except Exception:
            return Decimal("0")
        if quantity <= 0:
            return Decimal("0")
        step = self._minimum_trade_quantity(symbol)
        quantized = quantity.quantize(step, rounding=ROUND_DOWN)
        return quantized if quantized >= step else Decimal("0")

    def _compute_market_fill_price(
        self,
        *,
        symbol: str,
        side: OrderSide,
        quantity: Decimal,
        base_price: float,
        bar_volume: float,
    ) -> tuple[Decimal, float]:
        slippage_bps = self._compute_slippage(
            symbol=symbol,
            order_size=float(quantity),
            bar_volume=bar_volume,
            side=side,
        )
        half_spread_bps = (
            self.cfg.crypto_half_spread_bps
            if "/" in symbol
            else self.cfg.equity_half_spread_bps
        )
        total_bps = slippage_bps + half_spread_bps
        total_multiplier = total_bps / 10000
        fill_price = (
            base_price * (1 + total_multiplier)
            if side == OrderSide.BUY
            else base_price * (1 - total_multiplier)
        )
        return Decimal(str(round(fill_price, 4))), round(total_bps, 4)

    def _max_affordable_buy_quantity(
        self,
        *,
        cash: Decimal,
        fill_price: Decimal,
        symbol: str,
        is_maker: bool = False,
    ) -> Decimal:
        if cash <= 0 or fill_price <= 0:
            return Decimal("0")

        if self.cfg.fee_model == "zero":
            raw_qty = cash / fill_price
            return self._quantize_quantity(symbol, raw_qty)

        if "/" in symbol:
            fee_bps = self.cfg.crypto_maker_fee_bps if is_maker else self.cfg.crypto_taker_fee_bps
            multiplier = Decimal("1") + Decimal(str(fee_bps / 10000))
            raw_qty = cash / (fill_price * multiplier)
            return self._quantize_quantity(symbol, raw_qty)

        if self.cfg.fee_model == "per_share":
            available_cash = cash - self.cfg.fee_min_per_order
            if available_cash <= 0:
                return Decimal("0")
            raw_qty = available_cash / (fill_price + self.cfg.fee_per_share)
            return self._quantize_quantity(symbol, raw_qty)

        if self.cfg.fee_model == "maker_taker":
            fee_bps = self.cfg.maker_fee_bps if is_maker else self.cfg.taker_fee_bps
            multiplier = Decimal("1") + Decimal(str(fee_bps / 10000))
            raw_qty = cash / (fill_price * multiplier)
            return self._quantize_quantity(symbol, raw_qty)

        raw_qty = cash / fill_price
        return self._quantize_quantity(symbol, raw_qty)

    def _resolve_pair_buy_scale_ratio(
        self,
        staged_signals: list[tuple[SignalEvent, Decimal, float, float, str]],
        portfolio: Any,
    ) -> float:
        pair_scale_ratio = 1.0
        for signal, quantity, base_price, bar_volume, _ in staged_signals:
            if signal.side != OrderSide.BUY:
                continue
            fill_price, _ = self._compute_market_fill_price(
                symbol=signal.symbol,
                side=signal.side,
                quantity=quantity,
                base_price=base_price,
                bar_volume=bar_volume,
            )
            affordable_qty = self._max_affordable_buy_quantity(
                cash=portfolio.cash,
                fill_price=fill_price,
                symbol=signal.symbol,
            )
            if affordable_qty <= 0:
                return 0.0
            pair_scale_ratio = min(pair_scale_ratio, float(affordable_qty / quantity))
        return pair_scale_ratio

    def _build_market_fill_event(
        self,
        *,
        signal: SignalEvent,
        quantity: Decimal,
        base_price: float,
        bar_volume: float,
        timestamp: datetime,
        reference_source: str,
        extra_context: dict[str, Any] | None = None,
    ) -> FillEvent | None:
        if quantity <= 0 or base_price <= 0:
            return None
        fill_price_decimal, total_bps = self._compute_market_fill_price(
            symbol=signal.symbol,
            side=signal.side,
            quantity=quantity,
            base_price=base_price,
            bar_volume=bar_volume,
        )
        commission = self._compute_commission(quantity, fill_price_decimal, signal.symbol)
        fill_timestamp = timestamp + timedelta(milliseconds=self.cfg.simulated_latency_ms)
        signal_context = dict(signal.signal_context)
        if extra_context:
            signal_context.update(extra_context)
        fill = Fill(
            id=uuid4(),
            order_id=uuid4(),
            quantity=quantity,
            price=fill_price_decimal,
            commission=commission,
            fill_time=fill_timestamp,
            liquidity_type=LiquidityType.TAKER,
        )
        signal_context = self._build_fill_signal_context(
            signal_context,
            expected_fill_price=Decimal(str(round(base_price, 4))),
            fill_price=fill_price_decimal,
            fill_side=signal.side,
            slippage_bps=total_bps,
            fill_model="market",
            reference_source=reference_source,
        )

        return FillEvent(
            timestamp=fill_timestamp,
            fill=fill,
            order_id=str(fill.order_id),
            symbol=signal.symbol,
            side=signal.side,
            quantity=quantity,
            price=fill_price_decimal,
            commission=commission,
            signal_context=signal_context,
        )

    @staticmethod
    def _is_position_reducing_signal(signal: SignalEvent, portfolio: Any) -> bool:
        if signal.signal_context.get("exit_reason"):
            return True

        existing = getattr(portfolio, "open_positions", {}).get(signal.symbol)
        if existing is None:
            return False

        is_short_attr = getattr(existing, "is_short", None)
        is_short = is_short_attr is True
        qty = getattr(existing, "quantity", None)
        if qty is not None:
            try:
                is_short = is_short or Decimal(str(qty)) < 0
            except Exception:
                pass

        if signal.side == OrderSide.BUY:
            return is_short
        if signal.side == OrderSide.SELL:
            return not is_short
        return False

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
        signal_context = self._build_fill_signal_context(
            signal.signal_context,
            expected_fill_price=fill_price,
            fill_price=fill_price,
            fill_side=signal.side,
            slippage_bps=0.0,
            fill_model="limit",
            reference_source="limit_price",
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
            signal_context=signal_context,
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
        stop_field = signal.stop_price if signal.stop_price is not None else signal.limit_price
        if bar is None or stop_field is None:
            return []

        candle = bar.candle
        stop_px = float(stop_field)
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
        expected_fill_price = Decimal(str(stop_px))
        signal_context = self._build_fill_signal_context(
            signal.signal_context,
            expected_fill_price=expected_fill_price,
            fill_price=fill_price,
            fill_side=signal.side,
            slippage_bps=round(
                self._compute_adverse_fill_bps(
                    fill_side=signal.side,
                    expected_fill_price=expected_fill_price,
                    fill_price=fill_price,
                ),
                4,
            ),
            fill_model="stop",
            reference_source="stop_price",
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
            signal_context=signal_context,
        )]

    @staticmethod
    def _compute_adverse_fill_bps(
        *,
        fill_side: OrderSide,
        expected_fill_price: Decimal,
        fill_price: Decimal,
    ) -> float:
        expected = float(expected_fill_price)
        actual = float(fill_price)
        if expected <= 0 or actual <= 0:
            return 0.0
        if fill_side == OrderSide.BUY:
            adverse_move = max(0.0, actual - expected)
        else:
            adverse_move = max(0.0, expected - actual)
        return (adverse_move / expected) * 10000 if expected > 0 else 0.0

    @staticmethod
    def _build_fill_signal_context(
        signal_context: dict[str, Any],
        *,
        expected_fill_price: Decimal,
        fill_price: Decimal,
        fill_side: OrderSide,
        slippage_bps: float,
        fill_model: str,
        reference_source: str,
    ) -> dict[str, Any]:
        context = dict(signal_context or {})
        context["expected_fill_price"] = float(expected_fill_price)
        context["fill_slippage_bps"] = float(slippage_bps)
        context["expected_model_slippage_bps"] = float(slippage_bps)
        context["actual_fill_slippage_bps"] = float(
            ExecutionModel._compute_adverse_fill_bps(
                fill_side=fill_side,
                expected_fill_price=expected_fill_price,
                fill_price=fill_price,
            )
        )
        context["fill_model"] = fill_model
        context["fill_reference_source"] = reference_source
        context["fill_side"] = fill_side.value
        context["actual_fill_price"] = float(fill_price)
        return context

    def _compute_slippage(
        self,
        symbol: str,
        order_size: float,
        bar_volume: float,
        side: OrderSide,
    ) -> float:
        """Return slippage in basis points."""
        if self.cfg.slippage_model == "fixed_bps":
            return (
                self.cfg.crypto_slippage_bps
                if "/" in symbol
                else self.cfg.slippage_fixed_bps
            )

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
