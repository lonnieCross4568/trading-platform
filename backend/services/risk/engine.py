"""
Risk Engine — Pre-trade and real-time risk management.

All order signals pass through the risk engine before reaching the broker connector.
The risk engine can:
  - Block an order (emit RiskBlockEvent)
  - Reduce an order size
  - Allow an order through

Risk rules are evaluated in priority order. The first blocking rule wins.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any

import numpy as np

from core.models.entities import (
    PortfolioSnapshot,
    RiskEvent,
    ScalingTierConfig,
    SCALING_TIERS,
)
from core.models.enums import OrderSide, RiskEventType, ScalingTier
from core.models.events import RiskBlockEvent, SignalEvent

logger = logging.getLogger(__name__)

_DEFAULT_DRAWDOWN_SCHEDULE: tuple[tuple[Decimal, Decimal], ...] = (
    (Decimal("20"), Decimal("0")),
    (Decimal("15"), Decimal("0.25")),
    (Decimal("10"), Decimal("0.50")),
    (Decimal("5"), Decimal("0.75")),
)
_DEFAULT_VAR_LOOKBACK_DAYS = 252
_DEFAULT_MIN_VAR_OBSERVATIONS = 20


@dataclass
class RiskCheckResult:
    allowed: bool
    adjusted_quantity: Decimal | None = None  # None means no adjustment
    blocked_reason: str | None = None
    risk_event_type: RiskEventType | None = None
    warnings: list[str] = None  # type: ignore

    def __post_init__(self) -> None:
        if self.warnings is None:
            self.warnings = []


class RiskEngine:
    """
    Evaluates trading signals against configured risk rules.
    Maintains running totals for daily P&L, open exposure, etc.
    """

    def __init__(self, config: dict[str, Any], session_id: str) -> None:
        self.config = config
        self.session_id = session_id
        self._daily_pnl: Decimal = Decimal("0")
        self._daily_pnl_date: date = datetime.now(timezone.utc).date()
        self._risk_events: list[RiskEvent] = []
        self._killed: bool = False
        self._equity_high_water_mark: Decimal | None = None
        # Optional broker connector — wire this in for live trading so the
        # kill switch can liquidate open positions, not just block new orders.
        self._broker_connector: Any = None

    # ── Public API ─────────────────────────────────────────────────────────

    def check_signal(
        self,
        signal: SignalEvent,
        portfolio: Any,
        market_data: dict[str, Any],
        news_sentiment: dict[str, float],
        scaling_tier: ScalingTierConfig,
    ) -> RiskCheckResult:
        """
        Run all pre-trade risk checks.
        Returns RiskCheckResult indicating allow / block / resize.
        """
        if self._killed:
            return RiskCheckResult(
                allowed=False,
                blocked_reason="Kill switch is active",
                risk_event_type=RiskEventType.KILL_SWITCH,
            )

        self._update_high_water_mark(portfolio.equity)

        checks = [
            self._check_kill_switch,
            self._check_daily_loss_limit,
            self._check_drawdown_schedule,
            self._check_portfolio_var,
            self._check_max_positions,
            self._check_symbol_exposure,
            self._check_sector_exposure,
            self._check_correlated_exposure,
            self._check_liquidity,
            self._check_spread,
            self._check_news_event_filter,
            self._check_min_notional,
        ]

        all_warnings: list[str] = []
        for check in checks:
            result = check(signal, portfolio, market_data, news_sentiment, scaling_tier)
            if not result.allowed:
                self._log_risk_event(result, signal)
                return result
            if result.warnings:
                all_warnings.extend(result.warnings)

        # All checks passed — possibly resize for maximum safety
        final_qty = self._compute_max_allowed_quantity(signal, portfolio, market_data, scaling_tier)
        if final_qty != signal.quantity:
            all_warnings.append(f"Quantity reduced from {signal.quantity} to {final_qty} by risk engine")
            return RiskCheckResult(
                allowed=True,
                adjusted_quantity=final_qty,
                warnings=all_warnings,
            )

        return RiskCheckResult(allowed=True, warnings=all_warnings)

    def set_broker_connector(self, connector: Any) -> None:
        """Wire in a live broker connector so kill switch can liquidate positions."""
        self._broker_connector = connector

    def activate_kill_switch(self, reason: str) -> None:
        """Emergency kill — block all new orders and close all open positions."""
        self._killed = True
        logger.critical("KILL SWITCH ACTIVATED for session %s: %s", self.session_id, reason)
        event = RiskEvent(
            session_id=self.session_id,  # type: ignore
            event_type=RiskEventType.KILL_SWITCH,
            severity="critical",
            message=f"Kill switch activated: {reason}",
            action_taken="all_trading_halted",
        )
        self._risk_events.append(event)
        if self._broker_connector is not None:
            try:
                self._broker_connector.cancel_all_orders()
                self._broker_connector.close_all_positions()
                logger.critical("Kill switch: cancelled all orders and closed all positions")
            except Exception as exc:
                logger.error("Kill switch broker liquidation failed: %s", exc)

    def update_daily_pnl(self, pnl_delta: Decimal, as_of: datetime) -> None:
        """Update running daily P&L. Reset on new trading day."""
        today = as_of.date()
        if today != self._daily_pnl_date:
            self._daily_pnl = Decimal("0")
            self._daily_pnl_date = today
        self._daily_pnl += pnl_delta

    # ── Risk Checks ───────────────────────────────────────────────────────

    def _check_kill_switch(self, signal, portfolio, market_data, sentiment, tier) -> RiskCheckResult:
        if self._killed:
            return RiskCheckResult(
                allowed=False,
                blocked_reason="Kill switch active",
                risk_event_type=RiskEventType.KILL_SWITCH,
            )
        return RiskCheckResult(allowed=True)

    def _check_daily_loss_limit(self, signal, portfolio, market_data, sentiment, tier) -> RiskCheckResult:
        if self._is_exit_signal(signal, portfolio):
            return RiskCheckResult(allowed=True)

        max_daily_loss_pct = self.config.get("max_daily_loss_pct", tier.max_daily_loss_pct)
        equity = float(portfolio.equity)
        if equity <= 0:
            return RiskCheckResult(allowed=True)
        max_loss = equity * (max_daily_loss_pct / 100)
        current_loss = -float(self._daily_pnl)

        if current_loss >= max_loss:
            return RiskCheckResult(
                allowed=False,
                blocked_reason=f"Daily loss limit reached: ${current_loss:.2f} >= ${max_loss:.2f}",
                risk_event_type=RiskEventType.DAILY_LOSS_LIMIT,
            )

        # Warn at 80%
        if current_loss >= max_loss * 0.8:
            return RiskCheckResult(
                allowed=True,
                warnings=[f"Daily loss at {current_loss/max_loss*100:.0f}% of limit"],
            )

        return RiskCheckResult(allowed=True)

    def _check_max_positions(self, signal, portfolio, market_data, sentiment, tier) -> RiskCheckResult:
        if self._is_exit_signal(signal, portfolio):
            return RiskCheckResult(allowed=True)

        max_positions = self.config.get("max_open_positions", tier.max_positions)
        current_positions = len(portfolio.open_positions)

        # Already in this symbol — not adding a new position
        if signal.symbol in portfolio.open_positions:
            return RiskCheckResult(allowed=True)

        if current_positions >= max_positions:
            return RiskCheckResult(
                allowed=False,
                blocked_reason=f"Max positions ({max_positions}) reached",
                risk_event_type=RiskEventType.MAX_POSITIONS,
            )
        return RiskCheckResult(allowed=True)

    def _check_symbol_exposure(self, signal, portfolio, market_data, sentiment, tier) -> RiskCheckResult:
        if self._is_exit_signal(signal, portfolio):
            return RiskCheckResult(allowed=True)

        max_symbol_pct = self.config.get("max_symbol_exposure_pct", 20.0)
        equity = float(portfolio.equity)
        if equity <= 0:
            return RiskCheckResult(allowed=True)

        existing_value = portfolio.get_symbol_exposure(signal.symbol)
        order_value = float(signal.quantity) * float(market_data.get("last_price", 0))
        new_exposure_pct = (float(existing_value) + order_value) / equity * 100

        if new_exposure_pct > max_symbol_pct:
            return RiskCheckResult(
                allowed=False,
                blocked_reason=f"Symbol exposure {new_exposure_pct:.1f}% exceeds limit {max_symbol_pct:.1f}%",
                risk_event_type=RiskEventType.SYMBOL_EXPOSURE,
            )
        return RiskCheckResult(allowed=True)

    def _check_sector_exposure(self, signal, portfolio, market_data, sentiment, tier) -> RiskCheckResult:
        if self._is_exit_signal(signal, portfolio):
            return RiskCheckResult(allowed=True)

        max_sector_pct = self.config.get("max_sector_exposure_pct", 30.0)
        sector = market_data.get("sector")
        if not sector:
            return RiskCheckResult(allowed=True)

        equity = float(portfolio.equity)
        sector_exposure = float(portfolio.get_sector_exposure(sector))
        order_value = float(signal.quantity) * float(market_data.get("last_price", 0))
        new_pct = (sector_exposure + order_value) / equity * 100 if equity > 0 else 0

        if new_pct > max_sector_pct:
            return RiskCheckResult(
                allowed=False,
                blocked_reason=f"Sector exposure ({sector}) {new_pct:.1f}% exceeds limit {max_sector_pct:.1f}%",
                risk_event_type=RiskEventType.SECTOR_EXPOSURE,
            )
        return RiskCheckResult(allowed=True)

    def _check_liquidity(self, signal, portfolio, market_data, sentiment, tier) -> RiskCheckResult:
        if self._is_exit_signal(signal, portfolio):
            return RiskCheckResult(allowed=True)

        avg_volume = market_data.get("avg_daily_volume_20d")
        if not avg_volume or avg_volume <= 0:
            return RiskCheckResult(allowed=True)

        max_volume_pct = self.config.get("max_order_volume_pct", 5.0)
        order_size = float(signal.quantity)
        if order_size > avg_volume * (max_volume_pct / 100):
            return RiskCheckResult(
                allowed=False,
                blocked_reason=f"Order size exceeds {max_volume_pct}% of 20d avg volume",
                risk_event_type=RiskEventType.LIQUIDITY_FILTER,
            )
        return RiskCheckResult(allowed=True)

    def _check_correlated_exposure(self, signal, portfolio, market_data, sentiment, tier) -> RiskCheckResult:
        if self._is_exit_signal(signal, portfolio):
            return RiskCheckResult(allowed=True)

        exposures = self._project_symbol_exposures(signal, portfolio, market_data)
        if len(exposures) < 2:
            return RiskCheckResult(allowed=True)

        max_avg_correlation = float(self.config.get("max_avg_pairwise_correlation", 0.6))
        min_effective_n = float(self.config.get("min_effective_positions", 2.5))

        avg_corr = self._average_pairwise_correlation(exposures, market_data)
        if avg_corr is not None and avg_corr > max_avg_correlation:
            return RiskCheckResult(
                allowed=False,
                blocked_reason=(
                    f"Average pairwise correlation {avg_corr:.2f} exceeds "
                    f"limit {max_avg_correlation:.2f}"
                ),
                risk_event_type=RiskEventType.CORRELATED_EXPOSURE,
            )

        effective_n = self._effective_position_count(exposures)
        if len(exposures) >= 3 and effective_n < min_effective_n:
            return RiskCheckResult(
                allowed=False,
                blocked_reason=(
                    f"Effective position count {effective_n:.2f} below minimum "
                    f"{min_effective_n:.2f}"
                ),
                risk_event_type=RiskEventType.CORRELATED_EXPOSURE,
            )

        warnings: list[str] = []
        if avg_corr is None and len(exposures) >= 2:
            warnings.append("Correlation guard skipped: pairwise correlation data unavailable")
        return RiskCheckResult(allowed=True, warnings=warnings)

    def _check_spread(self, signal, portfolio, market_data, sentiment, tier) -> RiskCheckResult:
        if self._is_exit_signal(signal, portfolio):
            return RiskCheckResult(allowed=True)

        spread_bps = market_data.get("spread_bps")
        max_spread_bps = self.config.get("max_spread_bps", 20.0)
        if spread_bps and float(spread_bps) > max_spread_bps:
            return RiskCheckResult(
                allowed=False,
                blocked_reason=f"Spread {spread_bps:.1f}bps exceeds limit {max_spread_bps}bps",
                risk_event_type=RiskEventType.SPREAD_FILTER,
            )
        return RiskCheckResult(allowed=True)

    def _check_news_event_filter(self, signal, portfolio, market_data, sentiment, tier) -> RiskCheckResult:
        if self._is_exit_signal(signal, portfolio) or signal.side != OrderSide.BUY:
            return RiskCheckResult(allowed=True)

        sym_sentiment = sentiment.get(signal.symbol, 0.0)
        news_block_threshold = self.config.get("entry_rules", {}).get(
            "news_filter", {}
        ).get("block_on_negative_sentiment_below", -0.5)

        if sym_sentiment < news_block_threshold:
            return RiskCheckResult(
                allowed=False,
                blocked_reason=f"News sentiment {sym_sentiment:.2f} below block threshold {news_block_threshold}",
                risk_event_type=RiskEventType.NEWS_EVENT_FILTER,
            )
        return RiskCheckResult(allowed=True)

    def _check_min_notional(self, signal, portfolio, market_data, sentiment, tier) -> RiskCheckResult:
        if self._is_exit_signal(signal, portfolio):
            return RiskCheckResult(allowed=True)

        last_price = market_data.get("last_price", 0)
        order_value = float(signal.quantity) * float(last_price)
        min_notional = self.config.get("min_notional", 1.0)
        if order_value < min_notional:
            return RiskCheckResult(
                allowed=False,
                blocked_reason=f"Order value ${order_value:.2f} below minimum notional ${min_notional}",
                risk_event_type=RiskEventType.LIQUIDITY_FILTER,
            )
        return RiskCheckResult(allowed=True)

    def _check_drawdown_schedule(self, signal, portfolio, market_data, sentiment, tier) -> RiskCheckResult:
        if self._is_exit_signal(signal, portfolio):
            return RiskCheckResult(allowed=True)

        drawdown_pct = self._current_drawdown_pct(portfolio.equity)
        multiplier = self._drawdown_size_multiplier(portfolio.equity)
        if multiplier <= 0:
            return RiskCheckResult(
                allowed=False,
                blocked_reason=(
                    f"Drawdown pause active: {drawdown_pct:.1f}% drawdown exceeds "
                    "maximum trading threshold"
                ),
                risk_event_type=RiskEventType.STRATEGY_DRAWDOWN,
            )
        if multiplier < 1:
            return RiskCheckResult(
                allowed=True,
                warnings=[
                    f"Drawdown throttle active: {drawdown_pct:.1f}% drawdown "
                    f"-> size scaled to {float(multiplier) * 100:.0f}%"
                ],
            )
        return RiskCheckResult(allowed=True)

    def _check_portfolio_var(self, signal, portfolio, market_data, sentiment, tier) -> RiskCheckResult:
        if self._is_exit_signal(signal, portfolio):
            return RiskCheckResult(allowed=True)

        var_limit_pct = self._resolve_portfolio_var_limit_pct()
        if var_limit_pct is None or var_limit_pct <= 0:
            return RiskCheckResult(allowed=True)

        current_metrics = self._historical_portfolio_var_metrics(
            portfolio=portfolio,
            market_data=market_data,
            proposed_signal=None,
        )
        projected_metrics = self._historical_portfolio_var_metrics(
            portfolio=portfolio,
            market_data=market_data,
            proposed_signal=signal,
        )
        if projected_metrics is None:
            return RiskCheckResult(
                allowed=True,
                warnings=["Portfolio VaR guard skipped: insufficient aligned return history"],
            )

        projected_var_pct, _, observation_count = projected_metrics
        current_var_pct = current_metrics[0] if current_metrics is not None else 0.0
        if projected_var_pct > var_limit_pct:
            return RiskCheckResult(
                allowed=False,
                blocked_reason=(
                    f"Projected 1-day VaR95 {projected_var_pct:.2f}% exceeds limit "
                    f"{var_limit_pct:.2f}% (current {current_var_pct:.2f}%, "
                    f"{observation_count} obs)"
                ),
                risk_event_type=RiskEventType.PORTFOLIO_VAR_LIMIT,
            )

        warnings: list[str] = []
        if projected_var_pct >= var_limit_pct * 0.8:
            warnings.append(
                f"Projected 1-day VaR95 at {projected_var_pct:.2f}% of equity "
                f"({projected_var_pct / var_limit_pct * 100:.0f}% of limit)"
            )
        return RiskCheckResult(allowed=True, warnings=warnings)

    def _compute_max_allowed_quantity(
        self,
        signal: SignalEvent,
        portfolio: Any,
        market_data: dict[str, Any],
        tier: ScalingTierConfig,
    ) -> Decimal:
        """Reduce quantity to the maximum allowed by per-trade risk and cash limits.

        Two hard caps are enforced after all blocking checks pass:
          1. Per-trade loss-at-stop cap when stop metadata is available:
             qty * stop_distance <= max_risk_per_trade_pct % of equity
             If the signal does not define a protective stop, fall back to the
             older conservative notional cap.
          2. Cash cap: qty * price <= available cash (no leveraged entry)

        Exit signals (SELL) are never capped — closing a position must always proceed.
        """
        if self._is_exit_signal(signal, portfolio):
            return signal.quantity

        price = Decimal(str(market_data.get("last_price", 0)))
        if price <= 0:
            return signal.quantity

        equity = portfolio.equity
        if equity <= 0:
            return signal.quantity

        max_qty = signal.quantity

        drawdown_multiplier = self._drawdown_size_multiplier(portfolio.equity)
        if drawdown_multiplier < Decimal("1"):
            max_qty *= drawdown_multiplier

        # 1. Per-trade risk cap: prefer actual loss at stop; otherwise fall back
        # to a conservative notional cap for signals without stop metadata.
        risk_pct = Decimal(str(
            self.config.get("max_risk_per_trade_pct", tier.max_risk_per_trade_pct)
        ))
        max_loss_amount = equity * risk_pct / Decimal("100")
        per_unit_risk = self._entry_risk_per_unit(signal, market_data)
        if per_unit_risk is not None and per_unit_risk > 0:
            risk_capped = max_loss_amount / per_unit_risk
            logger.debug(
                "Per-trade stop-risk cap: qty %s → %s (max loss $%.2f, per-unit risk $%.4f)",
                signal.quantity, risk_capped, float(max_loss_amount), float(per_unit_risk),
            )
        else:
            risk_capped = max_loss_amount / price
            logger.debug(
                "Per-trade risk cap fell back to notional sizing for %s; no protective stop metadata",
                signal.symbol,
            )
        if risk_capped < max_qty:
            max_qty = risk_capped

        # 2. Cash cap: can't spend more than available cash
        cash = portfolio.cash
        if cash > 0:
            cash_capped = cash / price
            if cash_capped < max_qty:
                max_qty = cash_capped
                logger.debug(
                    "Cash cap: qty %s → %s (cash $%.2f, price $%.2f)",
                    signal.quantity, max_qty, float(cash), float(price),
                )

        return max(max_qty, Decimal("0"))

    def _update_high_water_mark(self, equity: Decimal) -> None:
        if equity <= 0:
            return
        if self._equity_high_water_mark is None or equity > self._equity_high_water_mark:
            self._equity_high_water_mark = equity

    def _current_drawdown_pct(self, equity: Decimal) -> float:
        self._update_high_water_mark(equity)
        if self._equity_high_water_mark is None or self._equity_high_water_mark <= 0:
            return 0.0
        drawdown = (self._equity_high_water_mark - equity) / self._equity_high_water_mark * Decimal("100")
        return max(0.0, float(drawdown))

    def _drawdown_size_multiplier(self, equity: Decimal) -> Decimal:
        drawdown_pct = Decimal(str(self._current_drawdown_pct(equity)))
        for threshold, multiplier in self._drawdown_schedule():
            if drawdown_pct >= threshold:
                return multiplier
        return Decimal("1")

    def _drawdown_schedule(self) -> tuple[tuple[Decimal, Decimal], ...]:
        raw_schedule = self.config.get("drawdown_position_scaling")
        if not raw_schedule:
            return _DEFAULT_DRAWDOWN_SCHEDULE

        parsed: list[tuple[Decimal, Decimal]] = []
        if isinstance(raw_schedule, dict):
            items = raw_schedule.items()
            for threshold, multiplier in items:
                parsed.append((Decimal(str(threshold)), Decimal(str(multiplier))))
        else:
            for item in raw_schedule:
                if not isinstance(item, dict):
                    continue
                threshold = item.get("drawdown_pct")
                multiplier = item.get("size_multiplier")
                if threshold is None or multiplier is None:
                    continue
                parsed.append((Decimal(str(threshold)), Decimal(str(multiplier))))

        if not parsed:
            return _DEFAULT_DRAWDOWN_SCHEDULE
        return tuple(sorted(parsed, key=lambda x: x[0], reverse=True))

    def _project_symbol_exposures(
        self,
        signal: SignalEvent,
        portfolio: Any,
        market_data: dict[str, Any],
    ) -> dict[str, Decimal]:
        exposures: dict[str, Decimal] = {}
        open_positions = getattr(portfolio, "open_positions", {})
        for symbol in open_positions:
            exposure = Decimal(str(portfolio.get_symbol_exposure(symbol)))
            if exposure != 0:
                exposures[symbol] = abs(exposure)

        price = Decimal(str(market_data.get("last_price", 0)))
        if price > 0:
            proposed = abs(signal.quantity * price)
            if proposed > 0:
                exposures[signal.symbol] = exposures.get(signal.symbol, Decimal("0")) + proposed
        return exposures

    @staticmethod
    def _effective_position_count(exposures: dict[str, Decimal]) -> float:
        total = sum(exposures.values(), Decimal("0"))
        if total <= 0:
            return 0.0
        hhi = sum((float(value / total) ** 2) for value in exposures.values())
        if hhi <= 0:
            return 0.0
        return 1.0 / hhi

    def _average_pairwise_correlation(
        self,
        exposures: dict[str, Decimal],
        market_data: dict[str, Any],
    ) -> float | None:
        symbols = list(exposures.keys())
        correlations: list[float] = []
        for idx, left in enumerate(symbols):
            for right in symbols[idx + 1:]:
                corr = self._lookup_pairwise_correlation(left, right, market_data)
                if corr is not None:
                    correlations.append(corr)
        if not correlations:
            return None
        return sum(correlations) / len(correlations)

    @staticmethod
    def _lookup_pairwise_correlation(
        left: str,
        right: str,
        market_data: dict[str, Any],
    ) -> float | None:
        pairwise = market_data.get("pairwise_correlations")
        if isinstance(pairwise, dict):
            if left in pairwise and isinstance(pairwise[left], dict):
                value = pairwise[left].get(right)
                if value is not None:
                    return float(value)
            if right in pairwise and isinstance(pairwise[right], dict):
                value = pairwise[right].get(left)
                if value is not None:
                    return float(value)

            normalized_key = "|".join(sorted((left, right)))
            if normalized_key in pairwise:
                return float(pairwise[normalized_key])

        correlation_lookup = market_data.get("correlation_lookup")
        if isinstance(correlation_lookup, dict):
            normalized_key = "|".join(sorted((left, right)))
            value = correlation_lookup.get(normalized_key)
            if value is not None:
                return float(value)
        return None

    @staticmethod
    def _to_decimal(value: Any) -> Decimal | None:
        if value is None:
            return None
        try:
            return Decimal(str(value))
        except Exception:
            return None

    def _resolve_portfolio_var_limit_pct(self) -> float | None:
        raw_limit = self.config.get("max_portfolio_var_95_pct")
        if raw_limit is None:
            return None
        try:
            limit = float(raw_limit)
        except (TypeError, ValueError):
            return None
        return limit if limit > 0 else None

    def _historical_portfolio_var_metrics(
        self,
        *,
        portfolio: Any,
        market_data: dict[str, Any],
        proposed_signal: SignalEvent | None,
    ) -> tuple[float, float, int] | None:
        equity = self._to_decimal(getattr(portfolio, "equity", None))
        if equity is None or equity <= 0:
            return None

        exposures = self._signed_symbol_exposures(portfolio, market_data)
        if proposed_signal is not None:
            trade_value = self._signed_signal_market_value(proposed_signal, market_data)
            if trade_value is None:
                return None
            exposures[proposed_signal.symbol] = (
                exposures.get(proposed_signal.symbol, Decimal("0")) + trade_value
            )
            if abs(exposures[proposed_signal.symbol]) < Decimal("0.00000001"):
                exposures.pop(proposed_signal.symbol, None)

        if not exposures:
            return 0.0, 0.0, 0

        return_history_by_symbol = self._extract_return_history_by_symbol(
            market_data,
            exposures.keys(),
        )
        if not return_history_by_symbol or len(return_history_by_symbol) != len(exposures):
            return None

        min_observations = max(
            int(self.config.get("min_var_observations", _DEFAULT_MIN_VAR_OBSERVATIONS)),
            1,
        )
        lookback = min(
            min(len(series) for series in return_history_by_symbol.values()),
            int(self.config.get("var_lookback_days", _DEFAULT_VAR_LOOKBACK_DAYS)),
        )
        if lookback < min_observations:
            return None

        weights = {
            symbol: float(exposure / equity)
            for symbol, exposure in exposures.items()
        }
        portfolio_returns: list[float] = []
        for idx in range(-lookback, 0):
            portfolio_return = 0.0
            for symbol, series in return_history_by_symbol.items():
                portfolio_return += weights[symbol] * series[idx]
            portfolio_returns.append(portfolio_return)

        value_at_risk_95_pct, conditional_value_at_risk_95_pct = (
            self._historical_var_cvar_from_returns(portfolio_returns)
        )
        return value_at_risk_95_pct, conditional_value_at_risk_95_pct, lookback

    def _signed_symbol_exposures(
        self,
        portfolio: Any,
        market_data: dict[str, Any],
    ) -> dict[str, Decimal]:
        exposures: dict[str, Decimal] = {}
        open_positions = getattr(portfolio, "open_positions", {})
        for symbol, position in open_positions.items():
            market_value = self._position_market_value(symbol, position, portfolio, market_data)
            if market_value is None or market_value == 0:
                continue
            exposures[symbol] = market_value
        return exposures

    def _position_market_value(
        self,
        symbol: str,
        position: Any,
        portfolio: Any,
        market_data: dict[str, Any],
    ) -> Decimal | None:
        quantity = self._position_quantity(position)
        if quantity is None or quantity == 0:
            return None

        price = self._resolve_position_price(symbol, position, portfolio, market_data)
        if price is None or price <= 0:
            return None
        return quantity * price

    def _resolve_position_price(
        self,
        symbol: str,
        position: Any,
        portfolio: Any,
        market_data: dict[str, Any],
    ) -> Decimal | None:
        position_prices = market_data.get("position_prices")
        if isinstance(position_prices, dict):
            price = self._to_decimal(position_prices.get(symbol))
            if price is not None and price > 0:
                return price

        last_prices = getattr(portfolio, "last_prices", None)
        if isinstance(last_prices, dict):
            price = self._to_decimal(last_prices.get(symbol))
            if price is not None and price > 0:
                return price

        avg_cost = self._to_decimal(getattr(position, "avg_cost", None))
        if avg_cost is not None and avg_cost > 0:
            return avg_cost
        return None

    @classmethod
    def _position_quantity(cls, position: Any) -> Decimal | None:
        quantity = cls._to_decimal(getattr(position, "quantity", None))
        if quantity is None or quantity == 0:
            return None

        is_short = getattr(position, "is_short", None) is True
        side = getattr(position, "side", None)
        if side == OrderSide.SELL:
            is_short = True
        if quantity < 0:
            is_short = True
            quantity = abs(quantity)
        return -quantity if is_short else quantity

    @classmethod
    def _signed_signal_market_value(
        cls,
        signal: SignalEvent,
        market_data: dict[str, Any],
    ) -> Decimal | None:
        price = cls._to_decimal(market_data.get("last_price"))
        if price is None or price <= 0 or signal.quantity <= 0:
            return None
        signed_quantity = signal.quantity if signal.side == OrderSide.BUY else -signal.quantity
        return signed_quantity * price

    @classmethod
    def _extract_return_history_by_symbol(
        cls,
        market_data: dict[str, Any],
        symbols: Any,
    ) -> dict[str, list[float]]:
        raw_history = market_data.get("return_history_by_symbol")
        if not isinstance(raw_history, dict):
            return {}

        histories: dict[str, list[float]] = {}
        for symbol in symbols:
            series = cls._coerce_return_series(raw_history.get(symbol))
            if series:
                histories[symbol] = series
        return histories

    @staticmethod
    def _coerce_return_series(raw_series: Any) -> list[float]:
        if not isinstance(raw_series, (list, tuple)):
            return []
        series: list[float] = []
        for value in raw_series:
            try:
                series.append(float(value))
            except (TypeError, ValueError):
                return []
        return series

    @staticmethod
    def _historical_var_cvar_from_returns(returns: list[float]) -> tuple[float, float]:
        if not returns:
            return 0.0, 0.0
        sample = np.array(returns, dtype=float)
        cutoff = float(np.percentile(sample, 5))
        tail = sample[sample <= cutoff]
        value_at_risk_95_pct = max(0.0, -cutoff * 100.0)
        conditional_value_at_risk_95_pct = max(
            0.0,
            -float(np.mean(tail)) * 100.0 if tail.size else 0.0,
        )
        return value_at_risk_95_pct, conditional_value_at_risk_95_pct

    @classmethod
    def _entry_risk_per_unit(
        cls,
        signal: SignalEvent,
        market_data: dict[str, Any],
    ) -> Decimal | None:
        price = cls._to_decimal(market_data.get("last_price"))
        if price is None or price <= 0:
            return None

        signal_context = signal.signal_context if isinstance(signal.signal_context, dict) else {}
        protection = signal_context.get("position_protection", {})
        if not isinstance(protection, dict):
            protection = {}

        explicit_stop = (
            cls._to_decimal(signal_context.get("sl_price"))
            or cls._to_decimal(signal_context.get("stop_loss_price"))
            or cls._to_decimal(protection.get("stop_loss_price"))
        )
        if explicit_stop is not None and explicit_stop > 0:
            stop_distance = abs(price - explicit_stop)
            if stop_distance > 0:
                return stop_distance

        stop_loss_pct = cls._to_decimal(protection.get("stop_loss_pct"))
        if stop_loss_pct is not None and stop_loss_pct > 0:
            return price * stop_loss_pct / Decimal("100")
        return None

    @staticmethod
    def _is_exit_signal(signal: SignalEvent, portfolio: Any) -> bool:
        position = getattr(portfolio, "open_positions", {}).get(signal.symbol)
        if position is None:
            return False

        is_short_attr = getattr(position, "is_short", None)
        is_short = is_short_attr is True
        qty = getattr(position, "quantity", None)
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

    def _log_risk_event(self, result: RiskCheckResult, signal: SignalEvent) -> None:
        if result.risk_event_type:
            logger.warning(
                "Risk block [%s] for %s: %s",
                result.risk_event_type,
                signal.symbol,
                result.blocked_reason,
            )


def get_scaling_tier(equity: Decimal) -> ScalingTierConfig:
    """Return the appropriate scaling tier for the given account equity."""
    for tier in reversed(SCALING_TIERS):
        if equity >= tier.min_equity:
            return tier
    return SCALING_TIERS[0]  # Default to MICRO
