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

from core.models.entities import (
    PortfolioSnapshot,
    RiskEvent,
    ScalingTierConfig,
    SCALING_TIERS,
)
from core.models.enums import OrderSide, RiskEventType, ScalingTier
from core.models.events import RiskBlockEvent, SignalEvent

logger = logging.getLogger(__name__)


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

        checks = [
            self._check_kill_switch,
            self._check_daily_loss_limit,
            self._check_max_positions,
            self._check_symbol_exposure,
            self._check_sector_exposure,
            self._check_liquidity,
            self._check_spread,
            self._check_news_event_filter,
            self._check_min_notional,
        ]

        for check in checks:
            result = check(signal, portfolio, market_data, news_sentiment, scaling_tier)
            if not result.allowed:
                self._log_risk_event(result, signal)
                return result

        # All checks passed — possibly resize for maximum safety
        final_qty = self._compute_max_allowed_quantity(signal, portfolio, market_data, scaling_tier)
        if final_qty != signal.quantity:
            return RiskCheckResult(
                allowed=True,
                adjusted_quantity=final_qty,
                warnings=[f"Quantity reduced from {signal.quantity} to {final_qty} by risk engine"],
            )

        return RiskCheckResult(allowed=True)

    def activate_kill_switch(self, reason: str) -> None:
        """Emergency kill — block all new orders and close all positions."""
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
        if signal.side != OrderSide.BUY:
            return RiskCheckResult(allowed=True)

        max_daily_loss_pct = self.config.get("max_daily_loss_pct", tier.max_daily_loss_pct)
        equity = float(portfolio.equity)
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
        if signal.side != OrderSide.BUY:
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

    def _check_spread(self, signal, portfolio, market_data, sentiment, tier) -> RiskCheckResult:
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
        if signal.side != OrderSide.BUY:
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

    def _compute_max_allowed_quantity(
        self,
        signal: SignalEvent,
        portfolio: Any,
        market_data: dict[str, Any],
        tier: ScalingTierConfig,
    ) -> Decimal:
        """Reduce quantity to the maximum allowed by all exposure limits."""
        # Currently returns unchanged — position sizing is done in strategy
        # In a more advanced implementation, this would cross-check all exposure limits
        return signal.quantity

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
