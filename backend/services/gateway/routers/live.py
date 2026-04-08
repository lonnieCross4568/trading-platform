"""Live paper-trading session control endpoints."""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from core.audit import make_audit_entry, persist_audit_entry, to_jsonable
from core.config import get_settings
from core.db import get_db
from core.us_market_calendar import (
    is_regular_us_equity_session_open as calendar_is_regular_us_equity_session_open,
    next_regular_us_equity_session_open as calendar_next_regular_us_equity_session_open,
)
from core.models.entities import BrokerConnection, Order
from core.models.enums import (
    AccountType,
    BrokerType,
    OrderSide,
    OrderStatus,
    OrderType,
    SessionMode,
    SessionStatus,
    TimeInForce,
)
from core.orm_models import (
    AlertDeliveryRow,
    AuditLogRow,
    LiveRebalancePlanItemRow,
    LiveRebalancePlanRow,
    LiveSessionRow,
    LiveStrategyGuardrailRow,
    OrderRow,
    UserWorkspacePreferenceRow,
)
from core.repositories.alert_delivery_repository import AlertDeliveryRepository
from core.repositories.broker_connection_repository import BrokerConnectionRepository
from core.repositories.live_rebalance_plan_repository import LiveRebalancePlanRepository
from core.repositories.live_session_repository import LiveSessionRepository
from core.repositories.live_portfolio_snapshot_repository import LivePortfolioSnapshotRepository
from core.repositories.live_strategy_guardrail_repository import LiveStrategyGuardrailRepository
from core.repositories.order_repository import OrderRepository
from core.repositories.strategy_repository import StrategyRepository
from core.repositories.user_workspace_preference_repository import UserWorkspacePreferenceRepository
from services.backtest.data_feeds.alpaca_feed import AlpacaHistoricalFeed
from services.broker.connectors.alpaca import AlpacaBrokerConnector
from services.market_data.providers.alpaca import AlpacaRESTClient
from services.news.scorer import SentimentScorer
from services.strategy.types.momentum import MomentumStrategy
from ..live_alerts import (
    alert_guardrail_blocked_rebalance,
    alert_manual_test_delivery,
    alert_settings_test_delivery,
)
from ..runtime_persistence import persist_portfolio_snapshot, record_fill_from_broker_delta
from ..middleware.auth import get_current_user

router = APIRouter()
logger = logging.getLogger(__name__)
settings = get_settings()
_SESSION_STATUSES_WITH_BROKER_RUNTIME = {
    SessionStatus.STARTING.value,
    SessionStatus.ACTIVE.value,
    SessionStatus.PAUSED.value,
    SessionStatus.ERROR.value,
}
_OPEN_ORDER_STATUSES = {
    OrderStatus.PENDING.value,
    OrderStatus.SUBMITTED.value,
    OrderStatus.PARTIALLY_FILLED.value,
}
_BROKER_SYNCABLE_ORDER_STATUSES = set(_OPEN_ORDER_STATUSES)
_MOMENTUM_PREVIEW_BAR_PADDING_MONTHS = 3
_NEWS_REVIEW_CACHE_TTL_SECONDS = 300
_OPERATOR_SUMMARY_MODEL_TIMEOUT_SECONDS = 8.0
_news_review_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_news_sentiment_scorer = SentimentScorer(use_finbert=False)


class StartLiveSessionRequest(BaseModel):
    strategy_id: uuid.UUID
    broker_connection_id: uuid.UUID


class SubmitOrderRequest(BaseModel):
    symbol: str
    side: OrderSide
    type: OrderType
    quantity: Decimal
    limit_price: Decimal | None = None
    stop_price: Decimal | None = None
    time_in_force: TimeInForce = TimeInForce.DAY
    client_order_id: str | None = None
    strategy_signal: dict[str, Any] = Field(default_factory=dict)

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        symbol = value.strip().upper()
        if not symbol:
            raise ValueError("symbol is required")
        return symbol

    @field_validator("quantity", "limit_price", "stop_price")
    @classmethod
    def require_positive_decimal(cls, value: Decimal | None) -> Decimal | None:
        if value is not None and value <= 0:
            raise ValueError("must be greater than zero")
        return value

    @model_validator(mode="after")
    def validate_order_shape(self) -> "SubmitOrderRequest":
        if self.type == OrderType.LIMIT and self.limit_price is None:
            raise ValueError("limit_price is required for limit orders")
        if self.type in {OrderType.STOP, OrderType.TRAILING_STOP} and self.stop_price is None:
            raise ValueError("stop_price is required for stop and trailing stop orders")
        if self.type == OrderType.STOP_LIMIT:
            raise ValueError("stop_limit orders are not supported for live paper trading yet")
        return self


class RejectRebalancePlanRequest(BaseModel):
    reason: str | None = None


class StrategyGuardrailRequest(BaseModel):
    catastrophe_stop_pct: float = Field(ge=0.5, le=75)
    max_strategy_drawdown_pct: float = Field(ge=0.5, le=75)
    block_approval_on_broker_error: bool = True
    block_approval_with_open_orders: bool = True
    block_after_hours_equity_rebalance: bool = True
    require_rebalance_confirmation: bool = True
    review_month_open_drift: bool = True
    auto_stage_rebalance_plans: bool = False
    auto_pause_on_breach: bool = True
    kill_switch_active: bool = False


class TestAlertChannelResponse(BaseModel):
    channel: str
    status: str
    delivery_status: str | None = None
    reason: str | None = None
    message_id: str | None = None
    http_status_code: int | None = None


class TestAlertResponse(BaseModel):
    status: str
    message: str
    sent_at: str
    strategy_id: str | None = None
    session_id: str | None = None
    channels: list[TestAlertChannelResponse] = Field(default_factory=list)


class AlertDeliveryHistoryResponse(BaseModel):
    deliveries: list[dict[str, Any]] = Field(default_factory=list)


class OperatorJournalResponse(BaseModel):
    entries: list[dict[str, Any]] = Field(default_factory=list)


class WorkspaceNotificationsRequest(BaseModel):
    risk: bool = True
    execution: bool = True
    ai: bool = True
    reports: bool = False


class WorkspacePreferencesRequest(BaseModel):
    default_landing: str = "dashboard"
    density: str = "comfortable"
    chart_preset: str = "execution"
    theme_preference: str = "auto"
    notifications: WorkspaceNotificationsRequest = Field(default_factory=WorkspaceNotificationsRequest)

    @field_validator("default_landing")
    @classmethod
    def validate_default_landing(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"dashboard", "market", "portfolio"}:
            raise ValueError("default_landing must be dashboard, market, or portfolio")
        return normalized

    @field_validator("density")
    @classmethod
    def validate_density(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"comfortable", "compact"}:
            raise ValueError("density must be comfortable or compact")
        return normalized

    @field_validator("chart_preset")
    @classmethod
    def validate_chart_preset(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"execution", "analysis"}:
            raise ValueError("chart_preset must be execution or analysis")
        return normalized

    @field_validator("theme_preference")
    @classmethod
    def validate_theme_preference(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"light", "dark", "auto"}:
            raise ValueError("theme_preference must be light, dark, or auto")
        return normalized


class WorkspaceWatchlistRequest(BaseModel):
    watch_symbols: list[str] = Field(default_factory=list)


def _build_test_alert_channels(result: dict[str, Any]) -> list[TestAlertChannelResponse]:
    return [
        TestAlertChannelResponse(
            channel=str(channel.get("channel") or "unknown"),
            status=str(channel.get("status") or "unknown"),
            delivery_status=(
                str(channel.get("delivery_status")).strip()
                if channel.get("delivery_status") is not None and str(channel.get("delivery_status")).strip()
                else None
            ),
            reason=(
                str(channel.get("reason")).strip()
                if channel.get("reason") is not None and str(channel.get("reason")).strip()
                else None
            ),
            message_id=(
                str(channel.get("message_id")).strip()
                if channel.get("message_id") is not None and str(channel.get("message_id")).strip()
                else None
            ),
            http_status_code=(
                int(channel.get("http_status_code"))
                if channel.get("http_status_code") is not None
                else None
            ),
        )
        for channel in list(result.get("channels") or [])
    ]


def _build_test_alert_message(
    *,
    status_value: str,
    sent_channels: list[TestAlertChannelResponse],
    disabled_channels: list[TestAlertChannelResponse],
    failed_channels: list[TestAlertChannelResponse],
) -> str:
    if status_value == "sent":
        sent_label = ", ".join(row.channel for row in sent_channels)
        return "Sent a live alert test" + (f" via {sent_label}." if sent_label else ".")
    if status_value == "disabled":
        disabled_label = ", ".join(row.channel for row in disabled_channels)
        return "Alert delivery is currently disabled" + (
            f" for {disabled_label}." if disabled_label else "."
        )
    if status_value == "failed":
        failure_details = ", ".join(
            f"{row.channel}: {row.reason}" if row.reason else row.channel
            for row in failed_channels
        )
        return "Alert delivery failed" + (
            f" for {failure_details}." if failure_details else "."
        )
    return f"Alert test returned status: {status_value}."


def _default_workspace_preferences() -> dict[str, Any]:
    return {
        "default_landing": "dashboard",
        "density": "comfortable",
        "chart_preset": "execution",
        "theme_preference": "auto",
        "watch_symbols": ["AAPL", "MSFT", "NVDA", "BTC/USD", "ETH/USD"],
        "notifications": {
            "risk": True,
            "execution": True,
            "ai": True,
            "reports": False,
        },
    }


def _normalize_watch_symbols(value: Iterable[Any] | None) -> list[str]:
    seen: set[str] = set()
    symbols: list[str] = []
    for raw in list(value or []):
        symbol = str(raw or "").strip().upper()
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        symbols.append(symbol)
    return symbols


def _workspace_preferences_to_dict(row: UserWorkspacePreferenceRow | None) -> dict[str, Any]:
    defaults = _default_workspace_preferences()
    notifications = dict(defaults["notifications"])
    if row is not None and isinstance(row.notifications, dict):
        notifications.update(
            {
                "risk": bool(row.notifications.get("risk", notifications["risk"])),
                "execution": bool(row.notifications.get("execution", notifications["execution"])),
                "ai": bool(row.notifications.get("ai", notifications["ai"])),
                "reports": bool(row.notifications.get("reports", notifications["reports"])),
            }
        )

    return {
        "id": str(row.id) if row is not None else None,
        "default_landing": row.default_landing if row is not None else defaults["default_landing"],
        "density": row.density if row is not None else defaults["density"],
        "chart_preset": row.chart_preset if row is not None else defaults["chart_preset"],
        "theme_preference": row.theme_preference if row is not None else defaults["theme_preference"],
        "watch_symbols": _normalize_watch_symbols(
            row.watch_symbols if row is not None else defaults["watch_symbols"]
        ),
        "notifications": notifications,
        "updated_at": row.updated_at.isoformat() if row is not None and row.updated_at else None,
    }


async def _get_or_create_workspace_preferences_row(
    *,
    db: AsyncSession,
    user_id: uuid.UUID,
) -> UserWorkspacePreferenceRow:
    repo = UserWorkspacePreferenceRepository(db)
    row = await repo.get_for_user(user_id)
    if row is not None:
        return row

    defaults = _default_workspace_preferences()
    row = UserWorkspacePreferenceRow(
        id=uuid.uuid4(),
        user_id=user_id,
        default_landing=defaults["default_landing"],
        density=defaults["density"],
        chart_preset=defaults["chart_preset"],
        theme_preference=defaults["theme_preference"],
        watch_symbols=list(defaults["watch_symbols"]),
        notifications=dict(defaults["notifications"]),
    )
    await repo.add(row)
    return row


def _parse_user_id(user_id: str) -> uuid.UUID:
    try:
        return uuid.UUID(user_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
        ) from exc


def _broker_connection_to_entity(connection_row) -> BrokerConnection:
    return BrokerConnection(
        id=connection_row.id,
        user_id=connection_row.user_id,
        broker=BrokerType(connection_row.broker),
        account_id=connection_row.account_id,
        account_type=AccountType(connection_row.account_type),
        paper_trading=connection_row.paper_trading,
        credentials_vault_ref=connection_row.credentials_vault_ref,
        status=connection_row.status,
        created_at=connection_row.created_at,
        last_verified_at=connection_row.last_verified_at,
    )


def _build_alpaca_connector(connection_row) -> AlpacaBrokerConnector:
    if connection_row.broker != BrokerType.ALPACA.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only Alpaca broker connections are supported for live paper sessions.",
        )
    if not connection_row.paper_trading:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This endpoint only supports Alpaca paper-trading connections.",
        )
    return AlpacaBrokerConnector(_broker_connection_to_entity(connection_row))


def _session_to_dict(session_row: LiveSessionRow) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": str(session_row.id),
        "strategy_id": str(session_row.strategy_id),
        "strategy_version_id": str(session_row.strategy_version_id),
        "broker_connection_id": str(session_row.broker_connection_id),
        "mode": session_row.mode,
        "status": session_row.status,
        "started_at": session_row.started_at.isoformat() if session_row.started_at else None,
        "ended_at": session_row.ended_at.isoformat() if session_row.ended_at else None,
    }
    broker_connection = getattr(session_row, "broker_connection", None)
    if broker_connection is not None:
        payload["broker_connection"] = _broker_connection_to_dict(broker_connection)
    return payload


def _order_to_dict(order_row: OrderRow) -> dict[str, Any]:
    return {
        "id": str(order_row.id),
        "session_id": str(order_row.session_id),
        "symbol": order_row.symbol,
        "side": order_row.side,
        "type": order_row.type,
        "quantity": to_jsonable(order_row.quantity),
        "limit_price": to_jsonable(order_row.limit_price),
        "stop_price": to_jsonable(order_row.stop_price),
        "time_in_force": order_row.time_in_force,
        "status": order_row.status,
        "broker_order_id": order_row.broker_order_id,
        "client_order_id": order_row.client_order_id,
        "submitted_at": order_row.submitted_at.isoformat() if order_row.submitted_at else None,
        "filled_at": order_row.filled_at.isoformat() if order_row.filled_at else None,
        "filled_quantity": to_jsonable(order_row.filled_quantity),
        "avg_fill_price": to_jsonable(order_row.avg_fill_price),
        "cancel_reason": order_row.cancel_reason,
        "strategy_signal": to_jsonable(order_row.strategy_signal),
    }


def _rebalance_plan_item_to_dict(item_row: LiveRebalancePlanItemRow) -> dict[str, Any]:
    submitted_order = getattr(item_row, "submitted_order", None)
    return {
        "id": str(item_row.id),
        "sequence": item_row.sequence,
        "symbol": item_row.symbol,
        "side": item_row.side,
        "quantity": to_jsonable(item_row.quantity),
        "reason": item_row.reason,
        "current_quantity": to_jsonable(item_row.current_quantity),
        "target_quantity": to_jsonable(item_row.target_quantity),
        "last_price": to_jsonable(item_row.last_price),
        "status": item_row.status,
        "submitted_order_id": str(item_row.submitted_order_id) if item_row.submitted_order_id else None,
        "submitted_at": item_row.submitted_at.isoformat() if item_row.submitted_at else None,
        "result_message": item_row.result_message,
        "broker_order_id": getattr(submitted_order, "broker_order_id", None),
        "submitted_order_status": getattr(submitted_order, "status", None),
    }


def _rebalance_plan_to_dict(plan_row: LiveRebalancePlanRow) -> dict[str, Any]:
    return {
        "id": str(plan_row.id),
        "user_id": str(plan_row.user_id),
        "session_id": str(plan_row.session_id),
        "strategy_id": str(plan_row.strategy_id),
        "strategy_version_id": str(plan_row.strategy_version_id) if plan_row.strategy_version_id else None,
        "status": plan_row.status,
        "data_granularity": plan_row.data_granularity,
        "snapshot_timestamp": plan_row.snapshot_timestamp.isoformat() if plan_row.snapshot_timestamp else None,
        "rebalance_month": plan_row.rebalance_month,
        "ranked_universe_size": plan_row.ranked_universe_size,
        "selected_count": plan_row.selected_count,
        "target_position_pct": to_jsonable(plan_row.target_position_pct),
        "configured_symbols": to_jsonable(plan_row.configured_symbols),
        "missing_symbols": to_jsonable(plan_row.missing_symbols),
        "targets": to_jsonable(plan_row.targets),
        "notes": to_jsonable(plan_row.notes),
        "staged_at": plan_row.staged_at.isoformat() if plan_row.staged_at else None,
        "queued_at": (
            getattr(plan_row, "queued_at").isoformat()
            if getattr(plan_row, "queued_at", None)
            else None
        ),
        "queued_for_release_at": (
            getattr(plan_row, "queued_for_release_at").isoformat()
            if getattr(plan_row, "queued_for_release_at", None)
            else None
        ),
        "approved_at": plan_row.approved_at.isoformat() if plan_row.approved_at else None,
        "released_at": (
            getattr(plan_row, "released_at").isoformat()
            if getattr(plan_row, "released_at", None)
            else None
        ),
        "rejected_at": plan_row.rejected_at.isoformat() if plan_row.rejected_at else None,
        "rejection_reason": plan_row.rejection_reason,
        "approval_error": plan_row.approval_error,
        "release_error": getattr(plan_row, "release_error", None),
        "items": [_rebalance_plan_item_to_dict(item) for item in list(getattr(plan_row, "items", []) or [])],
    }


def _alert_delivery_to_dict(row: AlertDeliveryRow) -> dict[str, Any]:
    return {
        "id": str(row.id),
        "user_id": str(row.user_id) if row.user_id else None,
        "strategy_id": str(row.strategy_id) if row.strategy_id else None,
        "session_id": str(row.session_id) if row.session_id else None,
        "dedupe_key": row.dedupe_key,
        "service": row.service,
        "title": row.title,
        "message": row.message,
        "severity": row.severity,
        "channel": row.channel,
        "status": row.status,
        "delivery_status": row.delivery_status,
        "reason": row.reason,
        "message_id": row.message_id,
        "provider_status": row.provider_status,
        "http_status_code": row.http_status_code,
        "details": to_jsonable(row.details),
        "occurred_at": row.occurred_at.isoformat() if row.occurred_at else None,
        "updated_at": row.updated_at.isoformat() if getattr(row, "updated_at", None) else None,
    }


def _operator_journal_entry_to_dict(row: AuditLogRow) -> dict[str, Any]:
    new_value = dict(row.new_value or {})
    action = str(row.action or "")
    entity_type = str(row.entity_type or "")
    tone = "neutral"
    headline = action.replace("_", " ").title()
    summary = headline

    if entity_type == "live_rebalance_plan":
        rebalance_month = str(new_value.get("rebalance_month") or "the active month")
        item_count = int(new_value.get("item_count") or new_value.get("approved_item_count") or 0)
        blocking_reasons = list(new_value.get("blocking_reasons") or [])
        if action in {"staged", "auto_staged"}:
            tone = "positive"
            headline = "Rebalance plan staged"
            summary = f"Prepared {item_count} rebalance line item(s) for {rebalance_month}."
        elif action == "queued_for_open":
            headline = "Queued for next open"
            summary = "Approved rebalance is queued for the next regular U.S. market open."
        elif action == "released":
            tone = "positive"
            headline = "Queued plan released"
            summary = f"Submitted {item_count} queued rebalance line item(s) at the open."
        elif action == "approved":
            tone = "positive"
            headline = "Rebalance plan approved"
            summary = f"Submitted {item_count} rebalance line item(s) for execution."
        elif action == "approval_blocked":
            tone = "negative"
            headline = "Approval blocked"
            summary = (
                "Guardrails blocked rebalance approval"
                + (f": {', '.join(str(reason) for reason in blocking_reasons)}." if blocking_reasons else ".")
            )
        elif action == "approval_failed":
            tone = "negative"
            headline = "Approval failed"
            summary = str(new_value.get("reason") or "A rebalance line item failed during submission.")
        elif action == "rejected":
            headline = "Rebalance plan rejected"
            summary = str(new_value.get("reason") or "The staged rebalance plan was rejected.")
    elif entity_type == "live_strategy_guardrails" and action == "updated":
        headline = "Guardrails updated"
        summary = "Live deployment controls were updated."
    elif entity_type == "live_session" and action == "auto_paused":
        tone = "negative"
        headline = "Session auto-paused"
        summary = "Paper session was auto-paused after a hard guardrail breach."
    elif entity_type == "live_alert_test" and action == "triggered":
        headline = "Alert delivery test"
        summary = f"Triggered a manual alert delivery test ({new_value.get('status') or 'unknown'})."

    return {
        "id": str(row.id),
        "entity_type": entity_type,
        "entity_id": row.entity_id,
        "action": action,
        "tone": tone,
        "headline": headline,
        "summary": summary,
        "occurred_at": row.occurred_at.isoformat() if row.occurred_at else None,
        "details": to_jsonable(new_value),
    }


def _extract_strategy_symbols(config: dict[str, Any] | None) -> list[str]:
    universe = config.get("universe") if isinstance(config, dict) else None
    raw_symbols = universe.get("symbols") if isinstance(universe, dict) else None
    if not isinstance(raw_symbols, list):
        return []
    seen: set[str] = set()
    symbols: list[str] = []
    for raw_symbol in raw_symbols:
        symbol = str(raw_symbol).strip().upper()
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        symbols.append(symbol)
    return symbols


def _order_sort_key(order_row: OrderRow) -> tuple[datetime, str]:
    timestamp = (
        order_row.submitted_at
        or order_row.filled_at
        or datetime.min.replace(tzinfo=timezone.utc)
    )
    return (timestamp, str(order_row.id))


def _to_decimal(value: Any) -> Decimal:
    try:
        return Decimal(str(value))
    except Exception:
        return Decimal("0")


def _default_guardrail_values() -> dict[str, Any]:
    return {
        "max_daily_loss_pct": 2.0,
        "max_position_size_pct": 10.0,
        "max_positions": 10,
        "catastrophe_stop_pct": 12.0,
        "max_strategy_drawdown_pct": 18.0,
        "block_approval_on_broker_error": True,
        "block_approval_with_open_orders": True,
        "block_after_hours_equity_rebalance": True,
        "require_rebalance_confirmation": True,
        "review_month_open_drift": True,
        "auto_stage_rebalance_plans": False,
        "auto_pause_on_breach": True,
        "kill_switch_active": False,
    }


def _guardrail_to_dict(row: LiveStrategyGuardrailRow | None) -> dict[str, Any]:
    defaults = _default_guardrail_values()
    if row is None:
        return {
            **defaults,
            "id": None,
            "strategy_id": None,
            "updated_at": None,
        }
    return {
        "id": str(row.id),
        "strategy_id": str(row.strategy_id),
        "max_daily_loss_pct": (
            to_jsonable(row.max_daily_loss_pct)
            if row.max_daily_loss_pct is not None
            else defaults["max_daily_loss_pct"]
        ),
        "max_position_size_pct": (
            to_jsonable(row.max_position_size_pct)
            if row.max_position_size_pct is not None
            else defaults["max_position_size_pct"]
        ),
        "max_positions": row.max_positions if row.max_positions is not None else defaults["max_positions"],
        "catastrophe_stop_pct": to_jsonable(row.catastrophe_stop_pct),
        "max_strategy_drawdown_pct": to_jsonable(row.max_strategy_drawdown_pct),
        "block_approval_on_broker_error": row.block_approval_on_broker_error,
        "block_approval_with_open_orders": row.block_approval_with_open_orders,
        "block_after_hours_equity_rebalance": getattr(
            row,
            "block_after_hours_equity_rebalance",
            defaults["block_after_hours_equity_rebalance"],
        ),
        "require_rebalance_confirmation": row.require_rebalance_confirmation,
        "review_month_open_drift": row.review_month_open_drift,
        "auto_stage_rebalance_plans": row.auto_stage_rebalance_plans,
        "auto_pause_on_breach": row.auto_pause_on_breach,
        "kill_switch_active": row.kill_switch_active,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


async def _get_or_create_guardrail_row(
    *,
    db: AsyncSession,
    user_id: uuid.UUID,
    strategy_id: uuid.UUID,
) -> LiveStrategyGuardrailRow:
    repo = LiveStrategyGuardrailRepository(db)
    row = await repo.get_for_strategy(user_id=user_id, strategy_id=strategy_id)
    if row is not None:
        return row

    defaults = _default_guardrail_values()
    row = LiveStrategyGuardrailRow(
        id=uuid.uuid4(),
        user_id=user_id,
        strategy_id=strategy_id,
        catastrophe_stop_pct=Decimal(str(defaults["catastrophe_stop_pct"])),
        max_strategy_drawdown_pct=Decimal(str(defaults["max_strategy_drawdown_pct"])),
        block_approval_on_broker_error=defaults["block_approval_on_broker_error"],
        block_approval_with_open_orders=defaults["block_approval_with_open_orders"],
        block_after_hours_equity_rebalance=defaults["block_after_hours_equity_rebalance"],
        require_rebalance_confirmation=defaults["require_rebalance_confirmation"],
        review_month_open_drift=defaults["review_month_open_drift"],
        auto_stage_rebalance_plans=defaults["auto_stage_rebalance_plans"],
        auto_pause_on_breach=defaults["auto_pause_on_breach"],
        kill_switch_active=defaults["kill_switch_active"],
    )
    await repo.add(row)
    await db.flush()
    return row


def _evaluate_guardrail_state(
    *,
    guardrails: LiveStrategyGuardrailRow | None,
    snapshots: list[Any],
    account_snapshot: dict[str, Any] | None,
    broker_error: str | None,
    open_order_count: int,
) -> dict[str, Any]:
    defaults = _default_guardrail_values()
    catastrophe_limit = float(
        to_jsonable(guardrails.catastrophe_stop_pct) if guardrails is not None else defaults["catastrophe_stop_pct"]
    )
    drawdown_limit = float(
        to_jsonable(guardrails.max_strategy_drawdown_pct)
        if guardrails is not None
        else defaults["max_strategy_drawdown_pct"]
    )
    block_on_broker_error = (
        guardrails.block_approval_on_broker_error
        if guardrails is not None
        else defaults["block_approval_on_broker_error"]
    )
    block_with_open_orders = (
        guardrails.block_approval_with_open_orders
        if guardrails is not None
        else defaults["block_approval_with_open_orders"]
    )
    auto_pause_on_breach = (
        guardrails.auto_pause_on_breach
        if guardrails is not None
        else defaults["auto_pause_on_breach"]
    )
    kill_switch_active = (
        guardrails.kill_switch_active if guardrails is not None else defaults["kill_switch_active"]
    )

    ordered_snapshots = sorted(
        list(snapshots or []),
        key=lambda snapshot: (
            snapshot.snapshot_at.isoformat() if getattr(snapshot, "snapshot_at", None) else "",
            str(getattr(snapshot, "id", "")),
        ),
    )
    if ordered_snapshots:
        equity_values = [float(to_jsonable(snapshot.equity)) for snapshot in ordered_snapshots]
        start_equity = equity_values[0]
        current_equity = equity_values[-1]
        peak_equity = max(equity_values)
    else:
        current_equity = float(to_jsonable(account_snapshot.get("equity"))) if account_snapshot else 0.0
        start_equity = current_equity
        peak_equity = current_equity

    current_drawdown_pct = 0.0
    if peak_equity > 0:
        current_drawdown_pct = max(0.0, ((peak_equity - current_equity) / peak_equity) * 100.0)

    current_loss_pct = 0.0
    if start_equity > 0:
        current_loss_pct = max(0.0, ((start_equity - current_equity) / start_equity) * 100.0)

    catastrophe_breached = current_loss_pct >= catastrophe_limit if catastrophe_limit > 0 else False
    drawdown_breached = current_drawdown_pct >= drawdown_limit if drawdown_limit > 0 else False

    blocking_reasons: list[str] = []
    if kill_switch_active:
        blocking_reasons.append("manual_kill_switch")
    if block_on_broker_error and broker_error:
        blocking_reasons.append("broker_error")
    if block_with_open_orders and open_order_count > 0:
        blocking_reasons.append("open_orders")
    if catastrophe_breached:
        blocking_reasons.append("catastrophe_stop")
    if drawdown_breached:
        blocking_reasons.append("max_drawdown")

    return {
        "start_equity": start_equity,
        "peak_equity": peak_equity,
        "current_equity": current_equity,
        "current_drawdown_pct": current_drawdown_pct,
        "current_loss_pct": current_loss_pct,
        "catastrophe_stop_pct": catastrophe_limit,
        "max_strategy_drawdown_pct": drawdown_limit,
        "catastrophe_breached": catastrophe_breached,
        "drawdown_breached": drawdown_breached,
        "kill_switch_active": kill_switch_active,
        "auto_pause_on_breach": auto_pause_on_breach,
        "approval_blocked": len(blocking_reasons) > 0,
        "blocking_reasons": blocking_reasons,
    }


def _is_crypto_symbol(symbol: str) -> bool:
    normalized = str(symbol or "").strip().upper()
    return "/" in normalized


def _is_regular_us_equity_session_open(now: datetime | None = None) -> bool:
    return calendar_is_regular_us_equity_session_open(now)


def _next_regular_us_equity_session_open(now: datetime | None = None) -> datetime:
    return calendar_next_regular_us_equity_session_open(now)


def _runtime_metrics(
    *,
    configured_symbols: list[str],
    positions: list[dict[str, Any]],
    open_orders: list[dict[str, Any]],
    account: dict[str, Any] | None,
) -> dict[str, Any]:
    equity = _to_decimal(account.get("equity")) if account else Decimal("0")
    long_market_value = Decimal("0")
    short_market_value = Decimal("0")
    position_symbols: list[str] = []
    seen_symbols: set[str] = set()

    for position in positions:
        symbol = str(position.get("symbol", "")).strip().upper()
        market_value = abs(_to_decimal(position.get("market_value")))
        side = str(position.get("side", "long")).strip().lower()
        if side == "short":
            short_market_value += market_value
        else:
            long_market_value += market_value
        if symbol and symbol not in seen_symbols:
            seen_symbols.add(symbol)
            position_symbols.append(symbol)

    gross_market_value = long_market_value + short_market_value
    net_market_value = long_market_value - short_market_value
    configured_symbol_set = {symbol.upper() for symbol in configured_symbols}
    on_universe_symbols = [symbol for symbol in position_symbols if symbol in configured_symbol_set]
    off_universe_symbols = [symbol for symbol in position_symbols if symbol not in configured_symbol_set]

    def _pct(value: Decimal) -> float:
        if equity <= 0:
            return 0.0
        return float((value / equity) * Decimal("100"))

    return {
        "equity": to_jsonable(equity),
        "gross_market_value": to_jsonable(gross_market_value),
        "net_market_value": to_jsonable(net_market_value),
        "long_market_value": to_jsonable(long_market_value),
        "short_market_value": to_jsonable(short_market_value),
        "gross_exposure_pct": _pct(gross_market_value),
        "net_exposure_pct": _pct(net_market_value),
        "long_exposure_pct": _pct(long_market_value),
        "short_exposure_pct": _pct(short_market_value),
        "open_position_count": len(position_symbols),
        "open_order_count": len(open_orders),
        "configured_symbol_count": len(configured_symbols),
        "configured_symbol_coverage_pct": (
            (len(on_universe_symbols) / len(configured_symbols)) * 100.0
            if configured_symbols
            else 0.0
        ),
        "held_symbols": position_symbols,
        "on_universe_symbols": on_universe_symbols,
        "off_universe_symbols": off_universe_symbols,
    }


def _fetch_broker_runtime_snapshot(
    session_row: LiveSessionRow,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str | None]:
    account_snapshot: dict[str, Any] | None = None
    positions: list[dict[str, Any]] = []
    broker_error: str | None = None
    if session_row.status in _SESSION_STATUSES_WITH_BROKER_RUNTIME:
        try:
            connector = _build_alpaca_connector(session_row.broker_connection)
            account_snapshot = to_jsonable(connector.get_account())
            positions = to_jsonable(connector.get_positions())
        except Exception as exc:
            logger.exception(
                "Failed to fetch broker runtime snapshot for strategy %s session %s",
                session_row.strategy_id,
                session_row.id,
            )
            broker_error = str(exc)
    return account_snapshot, positions, broker_error


def _signed_position_quantity(position: dict[str, Any]) -> Decimal:
    quantity = abs(_to_decimal(position.get("quantity")))
    side = str(position.get("side", "long")).strip().lower()
    if side == "short":
        return -quantity
    return quantity


def _position_lookup(positions: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for position in positions:
        symbol = str(position.get("symbol", "")).strip().upper()
        if not symbol:
            continue
        lookup[symbol] = position
    return lookup


def _month_start(month_key: tuple[int, int]) -> datetime:
    return datetime(month_key[0], month_key[1], 1, tzinfo=timezone.utc)


def _latest_common_snapshot(
    bars_by_symbol: dict[str, list[Any]],
    symbols: list[str],
) -> tuple[datetime | None, dict[str, float], list[str]]:
    common_timestamps: set[datetime] | None = None
    missing_symbols: list[str] = []

    for symbol in symbols:
        bars = bars_by_symbol.get(symbol, [])
        if not bars:
            missing_symbols.append(symbol)
            continue
        timestamps = {bar.timestamp for bar in bars}
        if common_timestamps is None:
            common_timestamps = timestamps
        else:
            common_timestamps &= timestamps

    if common_timestamps is None or not common_timestamps:
        return None, {}, missing_symbols

    snapshot_timestamp = max(common_timestamps)
    snapshot_prices: dict[str, float] = {}
    for symbol in symbols:
        symbol_bars = bars_by_symbol.get(symbol, [])
        matching_bar = next((bar for bar in reversed(symbol_bars) if bar.timestamp == snapshot_timestamp), None)
        if matching_bar is None:
            missing_symbols.append(symbol)
            continue
        snapshot_prices[symbol] = float(matching_bar.close)

    if len(snapshot_prices) != len(symbols):
        return None, {}, sorted(set(missing_symbols))
    return snapshot_timestamp, snapshot_prices, sorted(set(missing_symbols))


async def _build_momentum_rebalance_preview(
    *,
    strategy_version: Any,
    current_version_id: uuid.UUID | None,
    account_snapshot: dict[str, Any] | None,
    positions: list[dict[str, Any]],
) -> dict[str, Any]:
    config = strategy_version.config if strategy_version is not None else {}
    symbols = _extract_strategy_symbols(config)
    timeframe = str(
        (config.get("dataSources", {}) if isinstance(config, dict) else {}).get("candleInterval", "1Day")
    ).strip() or "1Day"

    strategy = MomentumStrategy(config=dict(config) if isinstance(config, dict) else {})
    initial_equity = _to_decimal(account_snapshot.get("equity")) if account_snapshot else Decimal("10000")
    strategy.initialize(
        symbols=symbols,
        initial_capital=initial_equity if initial_equity > 0 else Decimal("10000"),
        is_backtest=True,
    )

    if not symbols:
        return {
            "preview_version_id": str(strategy_version.id) if strategy_version else None,
            "current_version_id": str(current_version_id) if current_version_id else None,
            "data_granularity": timeframe,
            "snapshot_timestamp": None,
            "rebalance_month": None,
            "ranked_universe_size": 0,
            "selected_count": 0,
            "target_position_pct": 0.0,
            "configured_symbols": [],
            "missing_symbols": [],
            "targets": [],
            "suggested_orders": [],
            "notes": ["No symbols are configured for this momentum strategy version."],
        }

    month_key_now = strategy._month_key(datetime.now(timezone.utc))
    required_months = strategy._required_closed_months() + _MOMENTUM_PREVIEW_BAR_PADDING_MONTHS
    start = _month_start(strategy._shift_month(month_key_now, required_months))
    end = datetime.now(timezone.utc)
    feed = AlpacaHistoricalFeed()
    bars_by_symbol: dict[str, list[Any]] = {}
    for symbol in symbols:
        bars_by_symbol[symbol] = await feed.get_bars(symbol, timeframe=timeframe, start=start, end=end)

    snapshot_timestamp, snapshot_prices, missing_symbols = _latest_common_snapshot(bars_by_symbol, symbols)
    notes: list[str] = []
    if snapshot_timestamp is None:
        return {
            "preview_version_id": str(strategy_version.id) if strategy_version else None,
            "current_version_id": str(current_version_id) if current_version_id else None,
            "data_granularity": timeframe,
            "snapshot_timestamp": None,
            "rebalance_month": None,
            "ranked_universe_size": 0,
            "selected_count": 0,
            "target_position_pct": 0.0,
            "configured_symbols": symbols,
            "missing_symbols": missing_symbols,
            "targets": [],
            "suggested_orders": [],
            "notes": ["A complete same-timestamp snapshot could not be built across the configured basket."],
        }

    for symbol in symbols:
        for bar in bars_by_symbol.get(symbol, []):
            if bar.timestamp > snapshot_timestamp:
                break
            strategy._record_monthly_close(bar)

    month_key = strategy._month_key(snapshot_timestamp)
    ranked = strategy._rank_snapshot(snapshot_prices=snapshot_prices, month_key=month_key)
    selected = strategy._select_top_quantile(ranked)
    selected_count = len(selected)
    target_position_pct = strategy._resolved_position_size_pct(selected_count) * 100 if selected_count > 0 else 0.0
    positions_by_symbol = _position_lookup(positions)
    target_symbols = {item["symbol"] for item in selected}

    if len(ranked) < strategy._resolved_min_universe_size():
        notes.append(
            f"Only {len(ranked)} symbols have enough momentum history, below the minimum ranked universe of {strategy._resolved_min_universe_size()}."
        )
    if not selected:
        notes.append("No target leaders were selected from the latest complete momentum snapshot.")

    targets: list[dict[str, Any]] = []
    minimum_steps: dict[str, Decimal] = {}
    for rank, item in enumerate(selected, start=1):
        symbol = item["symbol"]
        price = float(item["price"])
        current_position = positions_by_symbol.get(symbol)
        current_quantity = _signed_position_quantity(current_position) if current_position else Decimal("0")
        current_market_value = _to_decimal(current_position.get("market_value")) if current_position else Decimal("0")
        target_quantity = (
            strategy._compute_target_quantity(symbol, price, selected_count)
            if account_snapshot is not None
            else None
        )
        minimum_step = strategy._minimum_trade_quantity(symbol)
        minimum_steps[symbol] = minimum_step
        delta_quantity = (
            (target_quantity - current_quantity)
            if target_quantity is not None
            else None
        )
        targets.append(
            {
                "symbol": symbol,
                "rank": rank,
                "momentum_score": round(float(item["score"]), 6),
                "last_price": price,
                "target_weight_pct": target_position_pct,
                "target_quantity": to_jsonable(target_quantity),
                "target_notional": to_jsonable(
                    (target_quantity * Decimal(str(price))) if target_quantity is not None else None
                ),
                "current_quantity": to_jsonable(current_quantity),
                "current_market_value": to_jsonable(current_market_value),
                "delta_quantity": to_jsonable(delta_quantity),
            }
        )

    suggested_orders: list[dict[str, Any]] = []
    if account_snapshot is not None:
        for symbol, position in positions_by_symbol.items():
            if symbol in target_symbols:
                continue
            current_quantity = _signed_position_quantity(position)
            if current_quantity == 0:
                continue
            side = OrderSide.SELL.value if current_quantity > 0 else OrderSide.BUY.value
            suggested_orders.append(
                {
                    "symbol": symbol,
                    "side": side,
                    "quantity": to_jsonable(abs(current_quantity)),
                    "reason": "remove_non_target_holding",
                    "current_quantity": to_jsonable(current_quantity),
                    "target_quantity": 0.0,
                    "last_price": to_jsonable(position.get("current_price")),
                }
            )

        for target in targets:
            symbol = str(target["symbol"])
            target_quantity = _to_decimal(target.get("target_quantity"))
            current_quantity = _to_decimal(target.get("current_quantity"))
            delta_quantity = target_quantity - current_quantity
            minimum_step = minimum_steps.get(symbol, strategy._minimum_trade_quantity(symbol))
            if abs(delta_quantity) < minimum_step or delta_quantity == 0:
                continue
            suggested_orders.append(
                {
                    "symbol": symbol,
                    "side": OrderSide.BUY.value if delta_quantity > 0 else OrderSide.SELL.value,
                    "quantity": to_jsonable(abs(delta_quantity)),
                    "reason": "rebalance_to_target",
                    "current_quantity": to_jsonable(current_quantity),
                    "target_quantity": to_jsonable(target_quantity),
                    "last_price": target["last_price"],
                }
            )
    else:
        notes.append("Target quantities and suggested orders require an active paper session with an account snapshot.")

    return {
        "preview_version_id": str(strategy_version.id) if strategy_version else None,
        "current_version_id": str(current_version_id) if current_version_id else None,
        "data_granularity": timeframe,
        "snapshot_timestamp": snapshot_timestamp.isoformat(),
        "rebalance_month": f"{month_key[0]:04d}-{month_key[1]:02d}",
        "ranked_universe_size": len(ranked),
        "selected_count": selected_count,
        "target_position_pct": target_position_pct,
        "configured_symbols": symbols,
        "missing_symbols": missing_symbols,
        "targets": targets,
        "suggested_orders": suggested_orders,
        "notes": notes,
    }


def _preview_matches_plan(
    preview: dict[str, Any],
    plan_row: LiveRebalancePlanRow | None,
    *,
    strategy_version_id: uuid.UUID | None,
    session_id: uuid.UUID | None,
) -> bool:
    if plan_row is None or strategy_version_id is None or session_id is None:
        return False
    if plan_row.status not in {"staged", "queued_for_open"}:
        return False

    if not (
        plan_row.session_id == session_id
        and plan_row.strategy_version_id == strategy_version_id
        and plan_row.rebalance_month == preview.get("rebalance_month")
    ):
        return False

    preview_orders = sorted(
        (
            str(item.get("symbol") or "").upper(),
            str(item.get("side") or "").lower(),
            str(_to_decimal(item.get("quantity"))),
            str(_to_decimal(item.get("current_quantity"))),
            str(_to_decimal(item.get("target_quantity"))),
        )
        for item in list(preview.get("suggested_orders") or [])
    )
    plan_orders = sorted(
        (
            str(getattr(item_row, "symbol", "") or "").upper(),
            str(getattr(item_row, "side", "") or "").lower(),
            str(_to_decimal(getattr(item_row, "quantity", None))),
            str(_to_decimal(getattr(item_row, "current_quantity", None))),
            str(_to_decimal(getattr(item_row, "target_quantity", None))),
        )
        for item_row in list(getattr(plan_row, "items", []) or [])
    )
    return preview_orders == plan_orders


def _plan_matches_rebalance_context(
    plan_row: LiveRebalancePlanRow | None,
    *,
    strategy_version_id: uuid.UUID | None,
    session_id: uuid.UUID | None,
    rebalance_month: str | None,
    allowed_statuses: set[str] | None = None,
) -> bool:
    if (
        plan_row is None
        or strategy_version_id is None
        or session_id is None
        or not rebalance_month
    ):
        return False
    if allowed_statuses is not None and getattr(plan_row, "status", None) not in allowed_statuses:
        return False
    return bool(
        plan_row.session_id == session_id
        and plan_row.strategy_version_id == strategy_version_id
        and plan_row.rebalance_month == rebalance_month
    )


def _select_monthly_baseline_plan(
    plan_rows: list[LiveRebalancePlanRow],
    *,
    strategy_version_id: uuid.UUID | None,
    session_id: uuid.UUID | None,
    rebalance_month: str | None,
) -> LiveRebalancePlanRow | None:
    for row in plan_rows:
        if _plan_matches_rebalance_context(
            row,
            strategy_version_id=strategy_version_id,
            session_id=session_id,
            rebalance_month=rebalance_month,
            allowed_statuses={"approved", "queued_for_open"},
        ):
            return row
    return None


def _resolve_rebalance_plan_for_display(
    *,
    latest_plan: LiveRebalancePlanRow | None,
    baseline_plan: LiveRebalancePlanRow | None,
    strategy_version_id: uuid.UUID | None,
    session_id: uuid.UUID | None,
    rebalance_month: str | None,
    suggested_orders: list[dict[str, Any]],
) -> LiveRebalancePlanRow | None:
    if baseline_plan is None:
        return latest_plan
    if latest_plan is None:
        return baseline_plan
    if suggested_orders:
        return latest_plan
    if _plan_matches_rebalance_context(
        latest_plan,
        strategy_version_id=strategy_version_id,
        session_id=session_id,
        rebalance_month=rebalance_month,
        allowed_statuses={"staged", "approval_failed", "rejected", "superseded"},
    ):
        return baseline_plan
    return latest_plan


def _apply_completed_monthly_rebalance_policy(
    *,
    preview: dict[str, Any],
    baseline_plan: LiveRebalancePlanRow | None,
    strategy_version_id: uuid.UUID | None,
    session_id: uuid.UUID | None,
    positions: list[dict[str, Any]],
    open_order_count: int,
) -> dict[str, Any]:
    if not _plan_matches_rebalance_context(
        baseline_plan,
        strategy_version_id=strategy_version_id,
        session_id=session_id,
        rebalance_month=str(preview.get("rebalance_month") or ""),
        allowed_statuses={"approved", "queued_for_open"},
    ):
        return preview

    frozen_targets_source = [
        raw
        for raw in list(getattr(baseline_plan, "targets", []) or [])
        if isinstance(raw, dict) and str(raw.get("symbol") or "").strip()
    ]
    if not frozen_targets_source:
        return preview

    positions_by_symbol = _position_lookup(positions)
    frozen_targets: list[dict[str, Any]] = []
    approved_symbols: set[str] = set()
    for fallback_rank, raw in enumerate(frozen_targets_source, start=1):
        symbol = str(raw.get("symbol") or "").strip().upper()
        if not symbol:
            continue
        approved_symbols.add(symbol)
        current_position = positions_by_symbol.get(symbol)
        current_quantity = _signed_position_quantity(current_position) if current_position else Decimal("0")
        current_market_value = _to_decimal(current_position.get("market_value")) if current_position else Decimal("0")
        target_quantity = _to_decimal(raw.get("target_quantity"))
        delta_quantity = target_quantity - current_quantity
        frozen_targets.append(
            {
                "symbol": symbol,
                "rank": int(raw.get("rank") or fallback_rank),
                "momentum_score": round(float(raw.get("momentum_score") or 0.0), 6),
                "last_price": to_jsonable(raw.get("last_price")),
                "target_weight_pct": float(raw.get("target_weight_pct") or preview.get("target_position_pct") or 0.0),
                "target_quantity": to_jsonable(target_quantity),
                "target_notional": to_jsonable(raw.get("target_notional")),
                "current_quantity": to_jsonable(current_quantity),
                "current_market_value": to_jsonable(current_market_value),
                "delta_quantity": to_jsonable(delta_quantity),
            }
        )

    if not frozen_targets:
        return preview

    suggested_orders: list[dict[str, Any]] = []
    if baseline_plan.status == "approved" and open_order_count == 0:
        for symbol, position in positions_by_symbol.items():
            if symbol in approved_symbols:
                continue
            current_quantity = _signed_position_quantity(position)
            if current_quantity == 0:
                continue
            suggested_orders.append(
                {
                    "symbol": symbol,
                    "side": OrderSide.SELL.value if current_quantity > 0 else OrderSide.BUY.value,
                    "quantity": to_jsonable(abs(current_quantity)),
                    "reason": "remove_non_target_holding",
                    "current_quantity": to_jsonable(current_quantity),
                    "target_quantity": 0.0,
                    "last_price": to_jsonable(position.get("current_price")),
                }
            )

        for target in frozen_targets:
            symbol = str(target["symbol"])
            target_quantity = _to_decimal(target.get("target_quantity"))
            current_quantity = _to_decimal(target.get("current_quantity"))
            delta_quantity = target_quantity - current_quantity
            minimum_step = MomentumStrategy._minimum_trade_quantity(symbol)
            if abs(delta_quantity) < minimum_step or delta_quantity == 0:
                continue
            suggested_orders.append(
                {
                    "symbol": symbol,
                    "side": OrderSide.BUY.value if delta_quantity > 0 else OrderSide.SELL.value,
                    "quantity": to_jsonable(abs(delta_quantity)),
                    "reason": "restore_approved_target",
                    "current_quantity": to_jsonable(current_quantity),
                    "target_quantity": to_jsonable(target_quantity),
                    "last_price": target.get("last_price"),
                }
            )

    notes = list(preview.get("notes") or [])
    if baseline_plan.status == "queued_for_open":
        policy_note = (
            f"{baseline_plan.rebalance_month} momentum rotation is already queued for the next regular market open. "
            "Within-month price drift will not restage the plan."
        )
    elif open_order_count > 0:
        policy_note = (
            f"{baseline_plan.rebalance_month} momentum rotation is already approved and still settling. "
            "Within-month price drift will stay informational until the current orders finish."
        )
    elif suggested_orders:
        policy_note = (
            f"{baseline_plan.rebalance_month} momentum rotation is already approved. "
            "Only exception orders needed to restore the approved book are being surfaced."
        )
    else:
        policy_note = (
            f"{baseline_plan.rebalance_month} momentum rotation is already approved. "
            "Within-month price drift will not trigger another rebalance review."
        )
    if policy_note not in notes:
        notes.insert(0, policy_note)

    updated_preview = dict(preview)
    updated_preview["selected_count"] = int(getattr(baseline_plan, "selected_count", 0) or len(frozen_targets))
    updated_preview["target_position_pct"] = float(
        _to_decimal(getattr(baseline_plan, "target_position_pct", preview.get("target_position_pct")))
    )
    configured_symbols = list(getattr(baseline_plan, "configured_symbols", []) or [])
    if configured_symbols:
        updated_preview["configured_symbols"] = configured_symbols
    updated_preview["targets"] = frozen_targets
    updated_preview["suggested_orders"] = suggested_orders
    updated_preview["notes"] = notes
    return updated_preview


async def _create_rebalance_plan_from_preview(
    *,
    db: AsyncSession,
    uid: uuid.UUID,
    strategy_row: Any,
    session_row: LiveSessionRow,
    current_version: Any,
    plan_repo: LiveRebalancePlanRepository,
    preview: dict[str, Any],
    action: str,
) -> LiveRebalancePlanRow:
    for existing_plan in await plan_repo.list_pending_for_session(session_id=session_row.id):
        existing_plan.status = "superseded"
        existing_plan.rejection_reason = "superseded_by_new_stage"
        existing_plan.rejected_at = datetime.now(timezone.utc)

    notes = list(preview.get("notes") or [])
    if action == "auto_staged":
        notes.append("Auto-stage created this rebalance plan from the latest clean preview snapshot.")

    plan_row = LiveRebalancePlanRow(
        id=uuid.uuid4(),
        user_id=uid,
        session_id=session_row.id,
        strategy_id=strategy_row.id,
        strategy_version_id=current_version.id,
        status="staged",
        data_granularity=str(preview.get("data_granularity") or ""),
        snapshot_timestamp=_parse_iso_timestamp(preview.get("snapshot_timestamp")),
        rebalance_month=preview.get("rebalance_month"),
        ranked_universe_size=int(preview.get("ranked_universe_size") or 0),
        selected_count=int(preview.get("selected_count") or 0),
        target_position_pct=_to_decimal(preview.get("target_position_pct")),
        configured_symbols=list(preview.get("configured_symbols") or []),
        missing_symbols=list(preview.get("missing_symbols") or []),
        targets=list(preview.get("targets") or []),
        notes=notes,
    )
    plan_row.items = [
        LiveRebalancePlanItemRow(
            id=uuid.uuid4(),
            sequence=index,
            symbol=str(item.get("symbol") or ""),
            side=str(item.get("side") or ""),
            quantity=_to_decimal(item.get("quantity")),
            reason=str(item.get("reason") or ""),
            current_quantity=_to_decimal(item.get("current_quantity")),
            target_quantity=_to_decimal(item.get("target_quantity")),
            last_price=_to_decimal(item.get("last_price")) if item.get("last_price") is not None else None,
            status="staged",
        )
        for index, item in enumerate(list(preview.get("suggested_orders") or []), start=1)
    ]
    await plan_repo.add(plan_row)

    await persist_audit_entry(
        db,
        make_audit_entry(
            user_id=uid,
            entity_type="live_rebalance_plan",
            entity_id=str(plan_row.id),
            action=action,
            new_value={
                "strategy_id": strategy_row.id,
                "strategy_version_id": current_version.id,
                "session_id": session_row.id,
                "status": plan_row.status,
                "rebalance_month": plan_row.rebalance_month,
                "item_count": len(plan_row.items),
            },
            service="gateway",
        ),
    )
    return plan_row


def _news_review_cache_key(
    *,
    strategy_id: uuid.UUID,
    symbols: list[str],
) -> str:
    return f"{strategy_id}:{'|'.join(sorted({symbol.upper() for symbol in symbols}))}"


def _classify_news_impact(headline: str) -> str:
    headline_lower = headline.lower()
    if any(word in headline_lower for word in ["fed", "fomc", "inflation", "rate hike", "gdp", "payrolls", "cpi", "ppi", "tariff", "recession"]):
        return "macro"
    if any(word in headline_lower for word in ["sec", "lawsuit", "fine", "investigation", "probe", "fraud", "bankruptcy", "chapter 11", "recall"]):
        return "regulatory"
    if any(word in headline_lower for word in ["earnings", "guidance", "revenue", "eps", "profit warning", "misses", "miss", "beat", "beats"]):
        return "earnings"
    if any(word in headline_lower for word in ["merger", "acquisition", "deal", "buyout", "takeover"]):
        return "m&a"
    if any(word in headline_lower for word in ["downgrade", "upgrade", "price target", "outperform", "underperform"]):
        return "analyst"
    return "general"


def _recommend_news_review_action(*, sentiment_score: float, impact_type: str) -> str:
    if sentiment_score <= -0.6 and impact_type in {"macro", "regulatory", "earnings"}:
        return "pause"
    if sentiment_score <= -0.25 or impact_type in {"macro", "regulatory"}:
        return "review"
    return "monitor"


async def _build_strategy_news_review(
    *,
    strategy_id: uuid.UUID,
    configured_symbols: list[str],
    active_symbols: list[str],
) -> dict[str, Any] | None:
    symbols = _normalize_watch_symbols(active_symbols or configured_symbols)
    if not settings.news_sentiment_enabled or not symbols:
        return None

    rest_client = AlpacaRESTClient(paper=True)
    if not rest_client._credentials_configured():
        return None

    cache_key = _news_review_cache_key(strategy_id=strategy_id, symbols=symbols)
    cached = _news_review_cache.get(cache_key)
    now_monotonic = asyncio.get_running_loop().time()
    if cached is not None and cached[0] > now_monotonic:
        return cached[1]

    try:
        raw_news_payload = await rest_client.get_news(
            symbols=symbols[:20],
            start=datetime.now(timezone.utc) - timedelta(hours=36),
            end=datetime.now(timezone.utc),
            limit=12,
        )
    except Exception as exc:  # pragma: no cover - defensive live integration path
        logger.warning("Unable to build strategy news review for %s: %s", strategy_id, exc)
        return None

    raw_items = (
        list(raw_news_payload.get("news") or [])
        if isinstance(raw_news_payload, dict)
        else list(raw_news_payload or [])
    )
    items: list[dict[str, Any]] = []
    focus_symbol_set = {symbol.upper() for symbol in symbols}
    for raw in list(raw_items or []):
        headline = str(raw.get("headline") or "").strip()
        if not headline:
            continue
        raw_symbols = [
            str(symbol or "").strip().upper()
            for symbol in list(raw.get("symbols") or [])
            if str(symbol or "").strip()
        ]
        matched_symbols = [symbol for symbol in raw_symbols if symbol in focus_symbol_set]
        if not matched_symbols and raw_symbols:
            continue

        sentiment = await _news_sentiment_scorer.score(
            headline,
            str(raw.get("summary") or ""),
        )
        sentiment_score = float(sentiment.get("score") or 0.0)
        impact_type = _classify_news_impact(headline)
        review_action = _recommend_news_review_action(
            sentiment_score=sentiment_score,
            impact_type=impact_type,
        )

        published_at = str(raw.get("created_at") or raw.get("updated_at") or raw.get("timestamp") or "")
        items.append(
            {
                "headline": headline,
                "source": str(raw.get("source") or "benzinga"),
                "url": str(raw.get("url") or ""),
                "published_at": published_at,
                "symbols": matched_symbols or raw_symbols,
                "sentiment_score": round(sentiment_score, 4),
                "sentiment_label": str(sentiment.get("label") or "neutral"),
                "impact_type": impact_type,
                "review_action": review_action,
            }
        )

    if not items:
        payload = {
            "status": "clear",
            "headline": "No material strategy news review flags",
            "summary": "No recent headlines in the configured basket currently warrant a rebalance pause or extra operator review.",
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "focus_symbols": symbols,
            "items": [],
        }
        _news_review_cache[cache_key] = (now_monotonic + _NEWS_REVIEW_CACHE_TTL_SECONDS, payload)
        return payload

    items.sort(
        key=lambda item: (
            0 if item["review_action"] == "pause" else 1 if item["review_action"] == "review" else 2,
            item["published_at"] or "",
        ),
        reverse=False,
    )

    pause_items = [item for item in items if item["review_action"] == "pause"]
    review_items = [item for item in items if item["review_action"] == "review"]
    if pause_items:
        headline = "Recent news suggests pausing the next rebalance review"
        summary = (
            f"{len(pause_items)} high-impact headline(s) landed across {', '.join(sorted({symbol for item in pause_items for symbol in item['symbols']}))}. "
            "Review those headlines before approving the next monthly rotation."
        )
        status_value = "pause"
    elif review_items:
        headline = "Recent news deserves an operator review before the next rotation"
        summary = (
            f"{len(review_items)} headline(s) in the configured basket look material enough to review, "
            "but they do not automatically change the momentum book."
        )
        status_value = "review"
    else:
        headline = "Recent news is informational"
        summary = "Recent headlines were captured, but none currently warrant a rebalance pause."
        status_value = "clear"

    payload = {
        "status": status_value,
        "headline": headline,
        "summary": summary,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "focus_symbols": symbols,
        "items": items[:6],
    }
    _news_review_cache[cache_key] = (now_monotonic + _NEWS_REVIEW_CACHE_TTL_SECONDS, payload)
    return payload


async def _queue_rebalance_plan_for_next_open(
    *,
    db: AsyncSession,
    uid: uuid.UUID,
    plan_row: LiveRebalancePlanRow,
    session_row: LiveSessionRow,
    item_rows: list[LiveRebalancePlanItemRow],
    source: str,
) -> None:
    queued_at = datetime.now(timezone.utc)
    release_at = _next_regular_us_equity_session_open(queued_at)
    for item_row in item_rows:
        item_row.status = "queued"
        item_row.result_message = "queued_for_next_open"

    plan_row.status = "queued_for_open"
    plan_row.queued_at = queued_at
    plan_row.queued_for_release_at = release_at
    plan_row.approved_at = plan_row.approved_at or queued_at
    plan_row.approval_error = None
    plan_row.release_error = None

    await persist_audit_entry(
        db,
        make_audit_entry(
            user_id=uid,
            entity_type="live_rebalance_plan",
            entity_id=str(plan_row.id),
            action="queued_for_open",
            new_value={
                "session_id": session_row.id,
                "rebalance_month": plan_row.rebalance_month,
                "queued_item_count": len(item_rows),
                "queued_for_release_at": release_at,
                "source": source,
            },
            service="gateway",
        ),
    )


def _supersede_stale_rebalance_plans(
    *,
    plan_rows: list[LiveRebalancePlanRow],
    baseline_plan: LiveRebalancePlanRow | None,
    preview: dict[str, Any],
    strategy_version_id: uuid.UUID | None,
    session_id: uuid.UUID | None,
) -> None:
    rebalance_month = str(preview.get("rebalance_month") or "")
    matching_pending_plan: LiveRebalancePlanRow | None = None

    for row in plan_rows:
        if not _plan_matches_rebalance_context(
            row,
            strategy_version_id=strategy_version_id,
            session_id=session_id,
            rebalance_month=rebalance_month,
            allowed_statuses={"staged", "approval_failed"},
        ):
            continue

        if baseline_plan is not None and row.id != baseline_plan.id:
            row.status = "superseded"
            row.rejection_reason = "superseded_by_approved_monthly_baseline"
            row.rejected_at = datetime.now(timezone.utc)
            continue

        if _preview_matches_plan(
            preview,
            row,
            strategy_version_id=strategy_version_id,
            session_id=session_id,
        ):
            if matching_pending_plan is None:
                matching_pending_plan = row
                continue

        row.status = "superseded"
        row.rejection_reason = "superseded_by_preview_refresh"
        row.rejected_at = datetime.now(timezone.utc)


async def _maybe_auto_stage_rebalance_plan(
    *,
    db: AsyncSession,
    uid: uuid.UUID,
    strategy_row: Any,
    current_version: Any,
    session_row: LiveSessionRow | None,
    guardrail_row: LiveStrategyGuardrailRow | None,
    account_snapshot: dict[str, Any] | None,
    positions: list[dict[str, Any]],
    broker_error: str | None,
    open_order_count: int,
    snapshots: list[Any],
    preview: dict[str, Any],
) -> tuple[LiveRebalancePlanRow | None, str, str]:
    plan_repo = LiveRebalancePlanRepository(db)
    recent_plans = await plan_repo.list_recent_for_strategy(
        strategy_id=strategy_row.id,
        user_id=uid,
        limit=25,
    )
    latest_plan = recent_plans[0] if recent_plans else None
    baseline_plan = _select_monthly_baseline_plan(
        recent_plans,
        strategy_version_id=current_version.id if current_version is not None else None,
        session_id=session_row.id if session_row is not None else None,
        rebalance_month=str(preview.get("rebalance_month") or ""),
    )
    preview = _apply_completed_monthly_rebalance_policy(
        preview=preview,
        baseline_plan=baseline_plan,
        strategy_version_id=current_version.id if current_version is not None else None,
        session_id=session_row.id if session_row is not None else None,
        positions=positions,
        open_order_count=open_order_count,
    )
    _supersede_stale_rebalance_plans(
        plan_rows=recent_plans,
        baseline_plan=baseline_plan,
        preview=preview,
        strategy_version_id=current_version.id if current_version is not None else None,
        session_id=session_row.id if session_row is not None else None,
    )
    matching_plan = next(
        (
            row
            for row in recent_plans
            if _preview_matches_plan(
                preview,
                row,
                strategy_version_id=current_version.id if current_version is not None else None,
                session_id=session_row.id if session_row is not None else None,
            )
        ),
        None,
    )
    if (
        session_row is None
        or session_row.mode != SessionMode.PAPER.value
        or session_row.status != SessionStatus.ACTIVE.value
    ):
        return latest_plan, "skipped_not_paper", "Auto-stage requires an active paper session."

    enabled = (
        guardrail_row.auto_stage_rebalance_plans
        if guardrail_row is not None
        else _default_guardrail_values()["auto_stage_rebalance_plans"]
    )
    if not enabled:
        return latest_plan, "disabled", "Auto-stage is currently disabled."

    if matching_plan is not None:
        return matching_plan, "existing", "The latest preview already has a staged or approved plan."

    if open_order_count > 0:
        return latest_plan, "skipped_open_orders", "Auto-stage skipped because routed orders are still open."

    risk_state = _evaluate_guardrail_state(
        guardrails=guardrail_row,
        snapshots=snapshots,
        account_snapshot=account_snapshot,
        broker_error=broker_error,
        open_order_count=open_order_count,
    )
    if risk_state["approval_blocked"]:
        return latest_plan, "skipped_guardrails", (
            "Auto-stage skipped because guardrails are blocking deployment: "
            + ", ".join(str(reason) for reason in risk_state["blocking_reasons"])
        )

    suggested_orders = list(preview.get("suggested_orders") or [])
    if not suggested_orders:
        if (
            baseline_plan is not None
            and latest_plan is not None
            and latest_plan is not baseline_plan
            and _plan_matches_rebalance_context(
                latest_plan,
                strategy_version_id=current_version.id if current_version is not None else None,
                session_id=session_row.id if session_row is not None else None,
                rebalance_month=str(preview.get("rebalance_month") or ""),
                allowed_statuses={"staged", "approval_failed"},
            )
        ):
            latest_plan.status = "superseded"
            latest_plan.rejection_reason = "superseded_by_approved_monthly_baseline"
            latest_plan.rejected_at = datetime.now(timezone.utc)
        return (
            _resolve_rebalance_plan_for_display(
                latest_plan=matching_plan or latest_plan,
                baseline_plan=baseline_plan,
                strategy_version_id=current_version.id if current_version is not None else None,
                session_id=session_row.id if session_row is not None else None,
                rebalance_month=str(preview.get("rebalance_month") or ""),
                suggested_orders=suggested_orders,
            ),
            "skipped_no_orders",
            "Auto-stage skipped because no rebalance deltas are currently suggested.",
        )

    if broker_error:
        return latest_plan, "skipped_broker_error", f"Auto-stage skipped because the broker snapshot is degraded: {broker_error}"

    plan_row = await _create_rebalance_plan_from_preview(
        db=db,
        uid=uid,
        strategy_row=strategy_row,
        session_row=session_row,
        current_version=current_version,
        plan_repo=plan_repo,
        preview=preview,
        action="auto_staged",
    )
    return plan_row, "staged", f"Auto-staged {len(plan_row.items)} rebalance line item(s) from the latest clean preview."


def _build_rules_operator_summary(
    *,
    preview: dict[str, Any],
    account_snapshot: dict[str, Any] | None,
    positions: list[dict[str, Any]],
    broker_error: str | None,
    open_order_count: int,
    latest_plan: LiveRebalancePlanRow | None,
    auto_stage_status: str,
    auto_stage_message: str,
) -> dict[str, Any]:
    targets = list(preview.get("targets") or [])
    suggested_orders = list(preview.get("suggested_orders") or [])
    target_symbols = [str(target.get("symbol") or "") for target in targets[:4] if target.get("symbol")]
    held_symbols = sorted({str(position.get("symbol") or "").upper() for position in positions if position.get("symbol")})

    tone = "neutral"
    headline = "Momentum rebalance is waiting for a complete operator context."
    summary = "The desk could not yet build a clean rebalance recommendation from the current runtime state."
    bullets: list[str] = []

    if broker_error:
        tone = "negative"
        headline = "Broker data is degraded, so the rebalance should stay manual."
        summary = "The latest broker snapshot did not come back cleanly, which means order staging and drift interpretation could be misleading until connectivity is restored."
        bullets.append(f"Broker error: {broker_error}")
    elif open_order_count > 0:
        tone = "warning"
        headline = "Orders are still working in the paper session."
        summary = "The latest rebalance orders need to settle before a new rotation plan should be trusted or restaged."
        bullets.append(f"{open_order_count} routed order(s) are still marked open in runtime state.")
    elif not suggested_orders:
        tone = "positive" if targets else "neutral"
        headline = "The current paper book is already aligned with the latest momentum leaders."
        summary = "No rebalance deltas are currently suggested, which usually means the live holdings already match the target basket or the latest snapshot did not produce a new rotation."
    elif latest_plan is not None and latest_plan.status == "staged":
        tone = "positive"
        headline = "A fresh rebalance plan is staged and ready for operator review."
        summary = "The latest monthly snapshot selected a new target basket and the desk staged the required rotation orders for confirmation."
    elif latest_plan is not None and latest_plan.status == "approved":
        tone = "positive"
        headline = "The latest rebalance plan has already been approved."
        summary = "The target basket was reviewed and routed, so the next operator job is monitoring fills, holdings drift, and any off-basket exposure."
    elif auto_stage_status == "staged":
        tone = "positive"
        headline = "Auto-stage armed the next momentum rotation."
        summary = auto_stage_message
    elif auto_stage_status == "blocked" or auto_stage_status.startswith("skipped_"):
        tone = "warning"
        headline = "The desk found a rebalance opportunity, but left staging manual."
        summary = auto_stage_message
    else:
        tone = "positive"
        headline = "A clean momentum rotation is available for review."
        summary = "The latest complete snapshot produced a target basket and the session is clean enough for an operator to review the suggested orders."

    if preview.get("rebalance_month"):
        bullets.append(f"Rebalance month: {preview['rebalance_month']}")
    if target_symbols:
        bullets.append(f"Target leaders: {', '.join(target_symbols)}")
    if suggested_orders:
        bullets.append(f"Suggested orders: {len(suggested_orders)}")
    if held_symbols:
        bullets.append(f"Current holdings: {', '.join(held_symbols[:6])}")
    if preview.get("missing_symbols"):
        bullets.append(
            "Missing snapshot symbols: "
            + ", ".join(str(symbol) for symbol in list(preview.get("missing_symbols") or [])[:4])
        )
    if account_snapshot is not None and account_snapshot.get("equity") is not None:
        bullets.append(f"Account equity: ${float(_to_decimal(account_snapshot.get('equity'))):,.0f}")

    return {
        "source": "rules_engine",
        "tone": tone,
        "headline": headline,
        "summary": summary,
        "bullets": bullets[:5],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "auto_stage_status": auto_stage_status,
        "auto_stage_message": auto_stage_message,
    }


def _build_operator_summary_prompt(
    *,
    preview: dict[str, Any],
    account_snapshot: dict[str, Any] | None,
    positions: list[dict[str, Any]],
    broker_error: str | None,
    open_order_count: int,
    latest_plan: LiveRebalancePlanRow | None,
    rules_summary: dict[str, Any],
) -> str:
    context = {
        "strategy_type": preview.get("strategy_type"),
        "rebalance_month": preview.get("rebalance_month"),
        "snapshot_timestamp": preview.get("snapshot_timestamp"),
        "data_granularity": preview.get("data_granularity"),
        "target_position_pct": preview.get("target_position_pct"),
        "ranked_universe_size": preview.get("ranked_universe_size"),
        "selected_count": preview.get("selected_count"),
        "configured_symbols": list(preview.get("configured_symbols") or [])[:12],
        "missing_symbols": list(preview.get("missing_symbols") or [])[:6],
        "targets": list(preview.get("targets") or [])[:4],
        "suggested_orders": list(preview.get("suggested_orders") or [])[:6],
        "notes": list(preview.get("notes") or [])[:6],
        "paper_session_active": preview.get("paper_session_active"),
        "has_open_orders": preview.get("has_open_orders"),
        "broker_error": broker_error,
        "open_order_count": open_order_count,
        "account_snapshot": {
            "equity": account_snapshot.get("equity") if account_snapshot else None,
            "cash": account_snapshot.get("cash") if account_snapshot else None,
            "buying_power": account_snapshot.get("buying_power") if account_snapshot else None,
        },
        "positions": positions[:6],
        "latest_plan": (
            {
                "status": latest_plan.status,
                "staged_at": latest_plan.staged_at,
                "approved_at": latest_plan.approved_at,
                "item_count": len(list(getattr(latest_plan, "items", []) or [])),
            }
            if latest_plan is not None
            else None
        ),
        "rules_summary": {
            "tone": rules_summary.get("tone"),
            "headline": rules_summary.get("headline"),
            "summary": rules_summary.get("summary"),
            "bullets": list(rules_summary.get("bullets") or [])[:5],
            "auto_stage_status": rules_summary.get("auto_stage_status"),
            "auto_stage_message": rules_summary.get("auto_stage_message"),
        },
    }
    return (
        "You are writing a concise operator brief for a live momentum rebalance desk.\n"
        "Use only the facts in the JSON payload below.\n"
        "Do not invent market commentary, fills, or risks that are not present.\n"
        "Prefer operational language over quant jargon.\n"
        "If there are open orders, broker errors, or blocking conditions, make that explicit.\n"
        "If the book already matches target holdings, say so clearly.\n"
        "Return ONLY valid JSON with this schema:\n"
        "{\n"
        '  "tone": "positive|warning|negative|neutral",\n'
        '  "headline": "short operator headline",\n'
        '  "summary": "2-3 sentence operator brief",\n'
        '  "bullets": ["short bullet", "short bullet"]\n'
        "}\n\n"
        "Payload:\n"
        f"{json.dumps(to_jsonable(context), sort_keys=True)}"
    )


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return text


def _call_operator_summary_model(prompt: str) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key.get_secret_value())
    message = client.messages.create(
        model=settings.ai_model_fast,
        max_tokens=512,
        system=(
            "You are a conservative trading desk operator assistant. "
            "Rewrite the provided rebalance context into a factual operator brief. "
            "Only use facts explicitly present in the payload. "
            "Return only valid JSON."
        ),
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(
        block.text for block in list(message.content or []) if getattr(block, "text", None)
    ).strip()


def _normalize_model_operator_summary(
    raw_text: str,
    *,
    fallback_summary: dict[str, Any],
) -> dict[str, Any] | None:
    try:
        parsed = json.loads(_strip_json_fences(raw_text))
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None

    allowed_tones = {"positive", "warning", "negative", "neutral"}
    tone = str(parsed.get("tone") or fallback_summary["tone"]).strip().lower()
    if tone not in allowed_tones:
        tone = str(fallback_summary["tone"])

    headline = str(parsed.get("headline") or fallback_summary["headline"]).strip()
    summary = str(parsed.get("summary") or fallback_summary["summary"]).strip()
    bullet_values = parsed.get("bullets")
    bullets = [
        str(item).strip()
        for item in bullet_values
        if str(item).strip()
    ] if isinstance(bullet_values, list) else []

    if not headline or not summary:
        return None

    return {
        **fallback_summary,
        "source": f"model:{settings.ai_model_fast}",
        "tone": tone,
        "headline": headline[:160],
        "summary": summary[:480],
        "bullets": bullets[:5] or list(fallback_summary.get("bullets") or [])[:5],
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


async def _build_momentum_operator_summary_with_ai(
    *,
    preview: dict[str, Any],
    account_snapshot: dict[str, Any] | None,
    positions: list[dict[str, Any]],
    broker_error: str | None,
    open_order_count: int,
    latest_plan: LiveRebalancePlanRow | None,
    auto_stage_status: str,
    auto_stage_message: str,
) -> dict[str, Any]:
    rules_summary = _build_rules_operator_summary(
        preview=preview,
        account_snapshot=account_snapshot,
        positions=positions,
        broker_error=broker_error,
        open_order_count=open_order_count,
        latest_plan=latest_plan,
        auto_stage_status=auto_stage_status,
        auto_stage_message=auto_stage_message,
    )

    api_key = settings.anthropic_api_key.get_secret_value().strip()
    if not api_key:
        return rules_summary

    prompt = _build_operator_summary_prompt(
        preview=preview,
        account_snapshot=account_snapshot,
        positions=positions,
        broker_error=broker_error,
        open_order_count=open_order_count,
        latest_plan=latest_plan,
        rules_summary=rules_summary,
    )
    try:
        raw_text = await asyncio.wait_for(
            asyncio.to_thread(_call_operator_summary_model, prompt),
            timeout=_OPERATOR_SUMMARY_MODEL_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        logger.warning("AI operator summary generation failed; using rules summary: %s", exc)
        return rules_summary

    model_summary = _normalize_model_operator_summary(
        raw_text,
        fallback_summary=rules_summary,
    )
    return model_summary or rules_summary


def _broker_connection_to_dict(broker_connection) -> dict[str, Any]:
    return {
        "id": str(broker_connection.id),
        "broker": broker_connection.broker,
        "account_id": broker_connection.account_id,
        "account_type": broker_connection.account_type,
        "paper_trading": broker_connection.paper_trading,
        "status": broker_connection.status,
        "last_verified_at": (
            broker_connection.last_verified_at.isoformat()
            if broker_connection.last_verified_at
            else None
        ),
    }


def _manual_order_fingerprint(
    *,
    symbol: str,
    side: str,
    order_type: str,
    quantity: Decimal,
    time_in_force: str,
    limit_price: Decimal | None,
    stop_price: Decimal | None,
) -> tuple[Any, ...]:
    return (
        symbol,
        side,
        order_type,
        str(quantity),
        time_in_force,
        str(limit_price) if limit_price is not None else None,
        str(stop_price) if stop_price is not None else None,
    )


def _parse_iso_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _rebalance_plan_client_order_id(
    *,
    plan_id: uuid.UUID,
    sequence: int,
    symbol: str,
    side: str,
) -> str:
    normalized_symbol = symbol.replace("/", "-").upper()
    return f"rebalance-{plan_id}-{sequence:02d}-{side.lower()}-{normalized_symbol}"


def _apply_broker_order_snapshot(order_row: OrderRow, snapshot: dict[str, Any] | None) -> None:
    if not snapshot:
        return
    order_row.status = snapshot["status"].value if hasattr(snapshot["status"], "value") else str(snapshot["status"])
    order_row.filled_quantity = snapshot.get("filled_quantity", order_row.filled_quantity)
    order_row.avg_fill_price = snapshot.get("avg_fill_price", order_row.avg_fill_price)
    order_row.submitted_at = snapshot.get("submitted_at", order_row.submitted_at)
    order_row.filled_at = snapshot.get("filled_at", order_row.filled_at)


async def _sync_session_orders_from_broker(
    *,
    db: AsyncSession,
    user_id: uuid.UUID,
    session_row: LiveSessionRow,
) -> None:
    syncable_orders = [
        order_row
        for order_row in list(getattr(session_row, "orders", []) or [])
        if order_row.broker_order_id and order_row.status in _BROKER_SYNCABLE_ORDER_STATUSES
    ]
    if not syncable_orders:
        return

    connector = _build_alpaca_connector(session_row.broker_connection)
    for order_row in syncable_orders:
        previous_filled_quantity = _to_decimal(order_row.filled_quantity)
        previous_avg_fill_price = _to_decimal(order_row.avg_fill_price)
        try:
            broker_snapshot = connector.get_order(str(order_row.broker_order_id))
        except Exception:
            logger.exception("Unable to sync broker status for order %s", order_row.broker_order_id)
            continue
        _apply_broker_order_snapshot(order_row, broker_snapshot)
        await record_fill_from_broker_delta(
            db=db,
            user_id=user_id,
            session_row=session_row,
            order_row=order_row,
            previous_filled_quantity=previous_filled_quantity,
            previous_avg_fill_price=previous_avg_fill_price,
            broker_snapshot=broker_snapshot,
        )


async def _submit_session_order(
    *,
    db: AsyncSession,
    user_id: uuid.UUID,
    session_row: LiveSessionRow,
    symbol: str,
    side: OrderSide,
    order_type: OrderType,
    quantity: Decimal,
    time_in_force: TimeInForce,
    limit_price: Decimal | None = None,
    stop_price: Decimal | None = None,
    client_order_id: str | None = None,
    strategy_signal: dict[str, Any] | None = None,
) -> tuple[OrderRow, bool]:
    order_repo = OrderRepository(db)
    normalized_client_order_id = (client_order_id or str(uuid.uuid4())).strip()
    signal_payload = strategy_signal or {}

    existing = await order_repo.get_by_client_order_id(
        session_id=session_row.id,
        client_order_id=normalized_client_order_id,
    )
    request_fingerprint = _manual_order_fingerprint(
        symbol=symbol,
        side=side.value,
        order_type=order_type.value,
        quantity=quantity,
        time_in_force=time_in_force.value,
        limit_price=limit_price,
        stop_price=stop_price,
    )
    if existing is not None:
        existing_fingerprint = _manual_order_fingerprint(
            symbol=existing.symbol,
            side=existing.side,
            order_type=existing.type,
            quantity=existing.quantity,
            time_in_force=existing.time_in_force,
            limit_price=existing.limit_price,
            stop_price=existing.stop_price,
        )
        if existing_fingerprint != request_fingerprint:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="client_order_id already exists for a different order payload.",
            )
        return existing, True

    connector = _build_alpaca_connector(session_row.broker_connection)
    now = datetime.now(timezone.utc)
    order_row = OrderRow(
        id=uuid.uuid4(),
        session_id=session_row.id,
        symbol=symbol,
        side=side.value,
        type=order_type.value,
        quantity=quantity,
        limit_price=limit_price,
        stop_price=stop_price,
        time_in_force=time_in_force.value,
        client_order_id=normalized_client_order_id,
        status=OrderStatus.PENDING.value,
        strategy_signal=signal_payload,
    )
    await order_repo.add(order_row)
    await db.commit()

    broker_order = Order(
        id=order_row.id,
        session_id=session_row.id,
        symbol=symbol,
        side=side,
        type=order_type,
        quantity=quantity,
        limit_price=limit_price,
        stop_price=stop_price,
        time_in_force=time_in_force,
        client_order_id=normalized_client_order_id,
        strategy_signal=signal_payload,
    )

    try:
        broker_order_id = connector.submit_order(broker_order)
    except Exception as exc:
        order_row.status = OrderStatus.REJECTED.value
        order_row.cancel_reason = str(exc)
        await persist_audit_entry(
            db,
            make_audit_entry(
                user_id=user_id,
                entity_type="live_order",
                entity_id=str(order_row.id),
                action="submit_rejected",
                new_value={
                    "session_id": session_row.id,
                    "symbol": symbol,
                    "side": side,
                    "type": order_type,
                    "quantity": quantity,
                    "reason": str(exc),
                },
                service="gateway",
            ),
        )
        await db.commit()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Broker rejected order: {exc}",
        ) from exc

    order_row.broker_order_id = broker_order_id
    order_row.status = OrderStatus.SUBMITTED.value
    order_row.submitted_at = now

    try:
        broker_snapshot = connector.get_order(broker_order_id)
    except Exception:
        logger.exception("Unable to fetch immediate broker status for order %s", broker_order_id)
        broker_snapshot = None
    previous_filled_quantity = _to_decimal(order_row.filled_quantity)
    previous_avg_fill_price = _to_decimal(order_row.avg_fill_price)
    _apply_broker_order_snapshot(order_row, broker_snapshot)
    await record_fill_from_broker_delta(
        db=db,
        user_id=user_id,
        session_row=session_row,
        order_row=order_row,
        previous_filled_quantity=previous_filled_quantity,
        previous_avg_fill_price=previous_avg_fill_price,
        broker_snapshot=broker_snapshot,
    )

    await persist_audit_entry(
        db,
        make_audit_entry(
            user_id=user_id,
            entity_type="live_order",
            entity_id=str(order_row.id),
            action="submitted",
            new_value={
                "session_id": session_row.id,
                "symbol": order_row.symbol,
                "side": order_row.side,
                "type": order_row.type,
                "quantity": order_row.quantity,
                "broker_order_id": broker_order_id,
                "status": order_row.status,
                "time_in_force": order_row.time_in_force,
            },
            service="gateway",
        ),
    )
    await db.commit()
    return order_row, False


@router.get("/broker-connections")
async def list_broker_connections(
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[dict[str, Any]]:
    repo = BrokerConnectionRepository(db)
    rows = await repo.list_for_user(_parse_user_id(user_id))
    return [
        {
            "id": str(row.id),
            "broker": row.broker,
            "account_id": row.account_id,
            "account_type": row.account_type,
            "paper_trading": row.paper_trading,
            "status": row.status,
            "created_at": row.created_at.isoformat(),
            "last_verified_at": row.last_verified_at.isoformat() if row.last_verified_at else None,
        }
        for row in rows
    ]


@router.get("/sessions")
async def list_live_sessions(
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[dict[str, Any]]:
    repo = LiveSessionRepository(db)
    rows = await repo.list_for_user(_parse_user_id(user_id))
    return [_session_to_dict(row) for row in rows]


@router.get("/strategies/{strategy_id}/status")
async def get_strategy_live_status(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    uid = _parse_user_id(user_id)
    strategy_repo = StrategyRepository(db)
    session_repo = LiveSessionRepository(db)
    snapshot_repo = LivePortfolioSnapshotRepository(db)
    guardrail_repo = LiveStrategyGuardrailRepository(db)

    strategy_row = await strategy_repo.get_for_user(strategy_id, uid)
    if strategy_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Strategy not found")
    guardrail_row = await guardrail_repo.get_for_strategy(
        user_id=uid,
        strategy_id=strategy_id,
    )

    current_version = None
    if strategy_row.current_version_id is not None:
        current_version = await strategy_repo.get_version(strategy_row.current_version_id)

    session_row = await session_repo.get_latest_for_strategy(
        user_id=uid,
        strategy_id=strategy_id,
    )
    configured_version = current_version
    if session_row is not None and session_row.strategy_version_id is not None:
        session_version = await strategy_repo.get_version(session_row.strategy_version_id)
        if session_version is not None:
            configured_version = session_version
    configured_symbols = _extract_strategy_symbols(
        configured_version.config if configured_version else None
    )
    if session_row is None:
        risk_state = _evaluate_guardrail_state(
            guardrails=guardrail_row,
            snapshots=[],
            account_snapshot=None,
            broker_error=None,
            open_order_count=0,
        )
        return {
            "strategy_id": str(strategy_id),
            "current_version_id": str(strategy_row.current_version_id) if strategy_row.current_version_id else None,
            "configured_version_id": str(configured_version.id) if configured_version else None,
            "configured_symbols": configured_symbols,
            "session": None,
            "account": None,
            "positions": [],
            "orders": {
                "open": [],
                "recent": [],
            },
            "metrics": _runtime_metrics(
                configured_symbols=configured_symbols,
                positions=[],
                open_orders=[],
                account=None,
            ),
            "broker_error": None,
            "guardrails": _guardrail_to_dict(guardrail_row),
            "risk_state": risk_state,
        }

    await _sync_session_orders_from_broker(
        db=db,
        user_id=uid,
        session_row=session_row,
    )

    sorted_orders = sorted(
        list(getattr(session_row, "orders", []) or []),
        key=_order_sort_key,
        reverse=True,
    )
    open_orders = [
        _order_to_dict(order_row)
        for order_row in sorted_orders
        if order_row.status in _OPEN_ORDER_STATUSES
    ]
    recent_orders = [_order_to_dict(order_row) for order_row in sorted_orders[:12]]

    account_snapshot, positions, broker_error = _fetch_broker_runtime_snapshot(session_row)
    runtime_metrics = _runtime_metrics(
        configured_symbols=configured_symbols,
        positions=positions,
        open_orders=open_orders,
        account=account_snapshot,
    )
    await persist_portfolio_snapshot(
        db=db,
        user_id=uid,
        session_row=session_row,
        account_snapshot=account_snapshot,
        positions=positions,
        runtime_metrics=runtime_metrics,
        open_orders=open_orders,
    )
    snapshots = await snapshot_repo.list_for_session(session_id=session_row.id, limit=500)
    risk_state = _evaluate_guardrail_state(
        guardrails=guardrail_row,
        snapshots=snapshots,
        account_snapshot=account_snapshot,
        broker_error=broker_error,
        open_order_count=len(open_orders),
    )

    return {
        "strategy_id": str(strategy_id),
        "current_version_id": str(strategy_row.current_version_id) if strategy_row.current_version_id else None,
        "configured_version_id": str(configured_version.id) if configured_version else None,
        "configured_symbols": configured_symbols,
        "session": _session_to_dict(session_row),
        "account": account_snapshot,
        "positions": positions,
        "orders": {
            "open": open_orders,
            "recent": recent_orders,
        },
        "metrics": runtime_metrics,
        "broker_error": broker_error,
        "guardrails": _guardrail_to_dict(guardrail_row),
        "risk_state": risk_state,
    }


@router.get("/strategies/{strategy_id}/rebalance-preview")
async def get_strategy_rebalance_preview(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    uid = _parse_user_id(user_id)
    strategy_repo = StrategyRepository(db)
    session_repo = LiveSessionRepository(db)
    snapshot_repo = LivePortfolioSnapshotRepository(db)
    plan_repo = LiveRebalancePlanRepository(db)

    strategy_row = await strategy_repo.get_for_user(strategy_id, uid)
    if strategy_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Strategy not found")
    if strategy_row.type != "momentum":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Rebalance preview is currently implemented for momentum strategies only.",
        )
    if strategy_row.current_version_id is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Strategy has no active version to preview.",
        )

    current_version = await strategy_repo.get_version(strategy_row.current_version_id)
    if current_version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Current strategy version not found",
        )

    session_row = await session_repo.get_latest_for_strategy(user_id=uid, strategy_id=strategy_id)
    guardrail_row = await _get_or_create_guardrail_row(
        db=db,
        user_id=uid,
        strategy_id=strategy_id,
    )
    account_snapshot: dict[str, Any] | None = None
    positions: list[dict[str, Any]] = []
    broker_error: str | None = None
    open_order_count = 0
    if session_row is not None:
        await _sync_session_orders_from_broker(
            db=db,
            user_id=uid,
            session_row=session_row,
        )
        account_snapshot, positions, broker_error = _fetch_broker_runtime_snapshot(session_row)
        open_order_count = sum(
            1
            for order_row in list(getattr(session_row, "orders", []) or [])
            if getattr(order_row, "status", None) in _OPEN_ORDER_STATUSES
        )

    preview = await _build_momentum_rebalance_preview(
        strategy_version=current_version,
        current_version_id=strategy_row.current_version_id,
        account_snapshot=account_snapshot,
        positions=positions,
    )
    preview["strategy_id"] = str(strategy_id)
    preview["session_id"] = str(session_row.id) if session_row is not None else None
    preview["broker_error"] = broker_error
    preview["strategy_type"] = strategy_row.type
    preview["paper_session_active"] = session_row is not None and session_row.mode == SessionMode.PAPER.value
    preview["has_open_orders"] = open_order_count > 0

    recent_plans = await plan_repo.list_recent_for_strategy(
        strategy_id=strategy_id,
        user_id=uid,
        limit=25,
    )
    latest_plan = recent_plans[0] if recent_plans else None
    baseline_plan = _select_monthly_baseline_plan(
        recent_plans,
        strategy_version_id=strategy_row.current_version_id,
        session_id=session_row.id if session_row is not None else None,
        rebalance_month=str(preview.get("rebalance_month") or ""),
    )
    preview = _apply_completed_monthly_rebalance_policy(
        preview=preview,
        baseline_plan=baseline_plan,
        strategy_version_id=strategy_row.current_version_id,
        session_id=session_row.id if session_row is not None else None,
        positions=positions,
        open_order_count=open_order_count,
    )
    snapshots = (
        await snapshot_repo.list_for_session(session_id=session_row.id, limit=500)
        if session_row is not None
        else []
    )
    risk_state = _evaluate_guardrail_state(
        guardrails=guardrail_row,
        snapshots=snapshots,
        account_snapshot=account_snapshot,
        broker_error=broker_error,
        open_order_count=open_order_count,
    )
    auto_stage_status = "enabled" if guardrail_row.auto_stage_rebalance_plans else "disabled"
    auto_stage_message = (
        "Auto-stage is armed for the next clean monthly rotation."
        if guardrail_row.auto_stage_rebalance_plans
        else "Auto-stage is currently disabled."
    )
    if risk_state["approval_blocked"]:
        auto_stage_status = "blocked"
        auto_stage_message = (
            "Auto-stage is enabled, but current guardrails would block deployment: "
            + ", ".join(str(reason) for reason in risk_state["blocking_reasons"])
        )
    preview["operator_summary"] = await _build_momentum_operator_summary_with_ai(
        preview=preview,
        account_snapshot=account_snapshot,
        positions=positions,
        broker_error=broker_error,
        open_order_count=open_order_count,
        latest_plan=_resolve_rebalance_plan_for_display(
            latest_plan=latest_plan,
            baseline_plan=baseline_plan,
            strategy_version_id=strategy_row.current_version_id,
            session_id=session_row.id if session_row is not None else None,
            rebalance_month=str(preview.get("rebalance_month") or ""),
            suggested_orders=list(preview.get("suggested_orders") or []),
        ),
        auto_stage_status=auto_stage_status,
        auto_stage_message=auto_stage_message,
    )
    active_symbols = sorted(
        {
            str(position.get("symbol") or "").strip().upper()
            for position in positions
            if str(position.get("symbol") or "").strip()
        }
        | {
            str(target.get("symbol") or "").strip().upper()
            for target in list(preview.get("targets") or [])
            if str(target.get("symbol") or "").strip()
        }
    )
    news_review = await _build_strategy_news_review(
        strategy_id=strategy_id,
        configured_symbols=list(preview.get("configured_symbols") or []),
        active_symbols=active_symbols,
    )
    if news_review is not None:
        preview["news_review"] = news_review
        review_note = None
        if news_review.get("status") == "pause":
            review_note = "News review suggests pausing operator approval until the latest high-impact headlines are reviewed."
        elif news_review.get("status") == "review":
            review_note = "News review found recent headlines worth an operator check before the next rotation."
        if review_note and review_note not in list(preview.get("notes") or []):
            preview["notes"] = [review_note, *list(preview.get("notes") or [])]
    preview["auto_stage_enabled"] = guardrail_row.auto_stage_rebalance_plans
    return to_jsonable(preview)


@router.get("/strategies/{strategy_id}/rebalance-plan")
async def get_strategy_rebalance_plan(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    uid = _parse_user_id(user_id)
    strategy_repo = StrategyRepository(db)
    session_repo = LiveSessionRepository(db)
    snapshot_repo = LivePortfolioSnapshotRepository(db)
    plan_repo = LiveRebalancePlanRepository(db)

    strategy_row = await strategy_repo.get_for_user(strategy_id, uid)
    if strategy_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Strategy not found")

    plan_row = await plan_repo.get_latest_for_strategy(
        strategy_id=strategy_id,
        user_id=uid,
        include_terminal=True,
    )
    if strategy_row.type == "momentum" and strategy_row.current_version_id is not None:
        current_version = await strategy_repo.get_version(strategy_row.current_version_id)
        session_row = await session_repo.get_latest_for_strategy(user_id=uid, strategy_id=strategy_id)
        if current_version is not None:
            guardrail_row = await _get_or_create_guardrail_row(
                db=db,
                user_id=uid,
                strategy_id=strategy_id,
            )
            account_snapshot: dict[str, Any] | None = None
            positions: list[dict[str, Any]] = []
            broker_error: str | None = None
            open_order_count = 0
            snapshots: list[Any] = []
            if session_row is not None:
                await _sync_session_orders_from_broker(
                    db=db,
                    user_id=uid,
                    session_row=session_row,
                )
                account_snapshot, positions, broker_error = _fetch_broker_runtime_snapshot(session_row)
                open_order_count = sum(
                    1
                    for order_row in list(getattr(session_row, "orders", []) or [])
                    if getattr(order_row, "status", None) in _OPEN_ORDER_STATUSES
                )
                snapshots = await snapshot_repo.list_for_session(session_id=session_row.id, limit=500)

            preview = await _build_momentum_rebalance_preview(
                strategy_version=current_version,
                current_version_id=strategy_row.current_version_id,
                account_snapshot=account_snapshot,
                positions=positions,
            )
            recent_plans = await plan_repo.list_recent_for_strategy(
                strategy_id=strategy_id,
                user_id=uid,
                limit=25,
            )
            latest_plan = recent_plans[0] if recent_plans else None
            baseline_plan = _select_monthly_baseline_plan(
                recent_plans,
                strategy_version_id=strategy_row.current_version_id,
                session_id=session_row.id if session_row is not None else None,
                rebalance_month=str(preview.get("rebalance_month") or ""),
            )
            preview = _apply_completed_monthly_rebalance_policy(
                preview=preview,
                baseline_plan=baseline_plan,
                strategy_version_id=strategy_row.current_version_id,
                session_id=session_row.id if session_row is not None else None,
                positions=positions,
                open_order_count=open_order_count,
            )
            plan_row, _, _ = await _maybe_auto_stage_rebalance_plan(
                db=db,
                uid=uid,
                strategy_row=strategy_row,
                current_version=current_version,
                session_row=session_row,
                guardrail_row=guardrail_row,
                account_snapshot=account_snapshot,
                positions=positions,
                broker_error=broker_error,
                open_order_count=open_order_count,
                snapshots=snapshots,
                preview=preview,
            )
            if baseline_plan is not None and plan_row is not None:
                plan_row = _resolve_rebalance_plan_for_display(
                    latest_plan=plan_row,
                    baseline_plan=baseline_plan,
                    strategy_version_id=strategy_row.current_version_id,
                    session_id=session_row.id if session_row is not None else None,
                    rebalance_month=str(preview.get("rebalance_month") or ""),
                    suggested_orders=list(preview.get("suggested_orders") or []),
                )
    return {
        "plan": _rebalance_plan_to_dict(plan_row) if plan_row is not None else None,
    }


@router.get("/strategies/{strategy_id}/guardrails")
async def get_strategy_guardrails(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    uid = _parse_user_id(user_id)
    strategy_repo = StrategyRepository(db)

    strategy_row = await strategy_repo.get_for_user(strategy_id, uid)
    if strategy_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Strategy not found")

    row = await _get_or_create_guardrail_row(
        db=db,
        user_id=uid,
        strategy_id=strategy_id,
    )
    await db.commit()
    return {"guardrails": _guardrail_to_dict(row)}


@router.put("/strategies/{strategy_id}/guardrails")
async def update_strategy_guardrails(
    strategy_id: uuid.UUID,
    body: StrategyGuardrailRequest,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    uid = _parse_user_id(user_id)
    strategy_repo = StrategyRepository(db)

    strategy_row = await strategy_repo.get_for_user(strategy_id, uid)
    if strategy_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Strategy not found")

    row = await _get_or_create_guardrail_row(
        db=db,
        user_id=uid,
        strategy_id=strategy_id,
    )
    row.catastrophe_stop_pct = Decimal(str(body.catastrophe_stop_pct))
    row.max_strategy_drawdown_pct = Decimal(str(body.max_strategy_drawdown_pct))
    row.block_approval_on_broker_error = body.block_approval_on_broker_error
    row.block_approval_with_open_orders = body.block_approval_with_open_orders
    row.block_after_hours_equity_rebalance = body.block_after_hours_equity_rebalance
    row.require_rebalance_confirmation = body.require_rebalance_confirmation
    row.review_month_open_drift = body.review_month_open_drift
    row.auto_stage_rebalance_plans = body.auto_stage_rebalance_plans
    row.auto_pause_on_breach = body.auto_pause_on_breach
    row.kill_switch_active = body.kill_switch_active
    await persist_audit_entry(
        db,
        make_audit_entry(
            user_id=uid,
            entity_type="live_strategy_guardrails",
            entity_id=str(row.id),
            action="updated",
            new_value=_guardrail_to_dict(row),
            service="gateway",
        ),
    )
    await db.commit()
    return {"guardrails": _guardrail_to_dict(row)}


@router.get("/workspace/preferences")
async def get_workspace_preferences(
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    uid = _parse_user_id(user_id)
    row = await _get_or_create_workspace_preferences_row(
        db=db,
        user_id=uid,
    )
    response = _workspace_preferences_to_dict(row)
    await db.commit()
    return {"preferences": response}


@router.put("/workspace/preferences")
async def update_workspace_preferences(
    body: WorkspacePreferencesRequest,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    uid = _parse_user_id(user_id)
    row = await _get_or_create_workspace_preferences_row(
        db=db,
        user_id=uid,
    )
    row.default_landing = body.default_landing
    row.density = body.density
    row.chart_preset = body.chart_preset
    row.theme_preference = body.theme_preference
    row.notifications = body.notifications.model_dump(mode="json")
    row.updated_at = datetime.now(timezone.utc)
    response = _workspace_preferences_to_dict(row)

    await persist_audit_entry(
        db,
        make_audit_entry(
            user_id=uid,
            entity_type="workspace_preferences",
            entity_id=str(row.id),
            action="updated",
            new_value=response,
            service="gateway",
        ),
    )
    await db.commit()
    return {"preferences": response}


@router.put("/workspace/watchlist")
async def update_workspace_watchlist(
    body: WorkspaceWatchlistRequest,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    uid = _parse_user_id(user_id)
    row = await _get_or_create_workspace_preferences_row(
        db=db,
        user_id=uid,
    )
    row.watch_symbols = _normalize_watch_symbols(body.watch_symbols)
    row.updated_at = datetime.now(timezone.utc)
    response = {
        "watch_symbols": list(row.watch_symbols or []),
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }

    await persist_audit_entry(
        db,
        make_audit_entry(
            user_id=uid,
            entity_type="workspace_preferences",
            entity_id=str(row.id),
            action="watchlist_updated",
            new_value={
                "watch_symbols": list(row.watch_symbols or []),
            },
            service="gateway",
        ),
    )
    await db.commit()
    return response


@router.post("/strategies/{strategy_id}/alerts/test", response_model=TestAlertResponse)
async def send_strategy_test_alert(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> TestAlertResponse:
    uid = _parse_user_id(user_id)
    strategy_repo = StrategyRepository(db)
    session_repo = LiveSessionRepository(db)

    strategy_row = await strategy_repo.get_for_user(strategy_id, uid)
    if strategy_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Strategy not found")

    session_row = await session_repo.get_latest_for_strategy(user_id=uid, strategy_id=strategy_id)
    result = await alert_manual_test_delivery(
        strategy_row=strategy_row,
        session_row=session_row,
    )

    channel_rows = _build_test_alert_channels(result)
    sent_channels = [row.channel for row in channel_rows if row.status == "sent"]
    disabled_channels = [row for row in channel_rows if row.status == "disabled"]
    failed_channels = [row for row in channel_rows if row.status == "failed"]
    status_value = str(result.get("status") or "unknown")
    message = _build_test_alert_message(
        status_value=status_value,
        sent_channels=[row for row in channel_rows if row.status == "sent"],
        disabled_channels=disabled_channels,
        failed_channels=failed_channels,
    )

    await persist_audit_entry(
        db,
        make_audit_entry(
            user_id=uid,
            entity_type="live_alert_test",
            entity_id=str(strategy_id),
            action="triggered",
            new_value={
                "status": status_value,
                "channels": [row.model_dump() for row in channel_rows],
                "session_id": str(session_row.id) if session_row is not None else None,
            },
            service="gateway",
        ),
    )
    await db.commit()

    return TestAlertResponse(
        status=status_value,
        message=message,
        sent_at=datetime.now(timezone.utc).isoformat(),
        strategy_id=str(strategy_id),
        session_id=str(session_row.id) if session_row is not None else None,
        channels=channel_rows,
    )


@router.post("/alerts/test", response_model=TestAlertResponse)
async def send_settings_test_alert(
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> TestAlertResponse:
    uid = _parse_user_id(user_id)
    session_repo = LiveSessionRepository(db)

    latest_session = next(
        (
            session
            for session in await session_repo.list_for_user(uid)
            if getattr(session, "status", None) in _SESSION_STATUSES_WITH_BROKER_RUNTIME
        ),
        None,
    )
    result = await alert_settings_test_delivery(session_row=latest_session)

    channel_rows = _build_test_alert_channels(result)
    disabled_channels = [row for row in channel_rows if row.status == "disabled"]
    failed_channels = [row for row in channel_rows if row.status == "failed"]
    status_value = str(result.get("status") or "unknown")
    message = _build_test_alert_message(
        status_value=status_value,
        sent_channels=[row for row in channel_rows if row.status == "sent"],
        disabled_channels=disabled_channels,
        failed_channels=failed_channels,
    )

    await persist_audit_entry(
        db,
        make_audit_entry(
            user_id=uid,
            entity_type="live_alert_test",
            entity_id="settings",
            action="triggered",
            new_value={
                "status": status_value,
                "channels": [row.model_dump() for row in channel_rows],
                "session_id": str(latest_session.id) if latest_session is not None else None,
                "source": "settings",
            },
            service="gateway",
        ),
    )
    await db.commit()

    return TestAlertResponse(
        status=status_value,
        message=message,
        sent_at=datetime.now(timezone.utc).isoformat(),
        strategy_id=None,
        session_id=str(latest_session.id) if latest_session is not None else None,
        channels=channel_rows,
    )


@router.get("/alerts/history", response_model=AlertDeliveryHistoryResponse)
async def get_alert_delivery_history(
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: int = 20,
) -> AlertDeliveryHistoryResponse:
    uid = _parse_user_id(user_id)
    repo = AlertDeliveryRepository(db)
    rows = await repo.list_for_user(
        user_id=uid,
        limit=max(1, min(int(limit), 50)),
    )
    return AlertDeliveryHistoryResponse(
        deliveries=[_alert_delivery_to_dict(row) for row in rows],
    )


def _parse_acs_delivery_status(value: Any) -> str | None:
    normalized = str(value or "").strip().lower().replace(" ", "_")
    if not normalized:
        return None
    status_map = {
        "delivered": "delivered",
        "delivery_successful": "delivered",
        "sent": "accepted",
        "queued": "accepted",
        "out_for_delivery": "in_transit",
        "delivery_failed": "failed",
        "failed": "failed",
        "undeliverable": "failed",
    }
    return status_map.get(normalized, normalized)


@router.post("/alerts/providers/acs-events")
async def receive_acs_alert_events(
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    aeg_event_type: Annotated[str | None, Header(alias="aeg-event-type")] = None,
) -> dict[str, Any]:
    payload = await request.json()
    events = payload if isinstance(payload, list) else [payload]

    if aeg_event_type == "SubscriptionValidation":
        validation_event = next(
            (
                event
                for event in events
                if str((event or {}).get("eventType") or "") == "Microsoft.EventGrid.SubscriptionValidationEvent"
            ),
            None,
        )
        validation_code = (
            str(((validation_event or {}).get("data") or {}).get("validationCode") or "").strip()
        )
        if not validation_code:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Missing validation code")
        return {"validationResponse": validation_code}

    repo = AlertDeliveryRepository(db)
    updated_rows = 0
    handled_events = 0
    for event in events:
        if not isinstance(event, dict):
            continue
        event_type = str(event.get("eventType") or "").strip()
        if event_type != "Microsoft.Communication.SMSDeliveryReportReceived":
            continue
        data = dict(event.get("data") or {})
        message_id = str(data.get("messageId") or data.get("message_id") or "").strip()
        if not message_id:
            continue
        handled_events += 1
        updated_rows += await repo.update_sms_delivery_receipt(
            message_id=message_id,
            delivery_status=_parse_acs_delivery_status(
                data.get("deliveryStatus") or data.get("delivery_status")
            ),
            provider_status=str(data.get("deliveryStatus") or data.get("delivery_status") or "").strip() or None,
            reason=(
                str(data.get("statusDetails") or data.get("errorMessage") or "").strip() or None
            ),
            provider_event=event,
        )

    await db.commit()
    return {
        "status": "accepted",
        "handled_events": handled_events,
        "updated_rows": updated_rows,
    }


@router.get("/strategies/{strategy_id}/operator-journal", response_model=OperatorJournalResponse)
async def get_strategy_operator_journal(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: int = 20,
) -> OperatorJournalResponse:
    uid = _parse_user_id(user_id)
    strategy_repo = StrategyRepository(db)
    strategy_row = await strategy_repo.get_for_user(strategy_id, uid)
    if strategy_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Strategy not found")

    plan_repo = LiveRebalancePlanRepository(db)
    guardrail_repo = LiveStrategyGuardrailRepository(db)
    recent_plans = await plan_repo.list_recent_for_strategy(
        strategy_id=strategy_id,
        user_id=uid,
        limit=12,
    )
    plan_ids = [str(row.id) for row in recent_plans]
    guardrail_row = await guardrail_repo.get_for_strategy(user_id=uid, strategy_id=strategy_id)

    session_result = await db.execute(
        select(LiveSessionRow.id)
        .where(
            LiveSessionRow.user_id == uid,
            LiveSessionRow.strategy_id == strategy_id,
        )
        .order_by(LiveSessionRow.started_at.desc().nullslast(), LiveSessionRow.id.desc())
        .limit(6)
    )
    session_ids = [str(session_id) for session_id in session_result.scalars().all()]

    filters = []
    if plan_ids:
        filters.append(
            and_(
                AuditLogRow.entity_type == "live_rebalance_plan",
                AuditLogRow.entity_id.in_(plan_ids),
            )
        )
    if guardrail_row is not None:
        filters.append(
            and_(
                AuditLogRow.entity_type == "live_strategy_guardrails",
                AuditLogRow.entity_id == str(guardrail_row.id),
            )
        )
    if session_ids:
        filters.append(
            and_(
                AuditLogRow.entity_type == "live_session",
                AuditLogRow.entity_id.in_(session_ids),
            )
        )
    if not filters:
        return OperatorJournalResponse(entries=[])

    audit_result = await db.execute(
        select(AuditLogRow)
        .where(
            AuditLogRow.user_id == uid,
            or_(*filters),
        )
        .order_by(AuditLogRow.occurred_at.desc(), AuditLogRow.id.desc())
        .limit(max(1, min(int(limit), 40)))
    )
    rows = list(audit_result.scalars().all())
    return OperatorJournalResponse(entries=[_operator_journal_entry_to_dict(row) for row in rows])


@router.post("/strategies/{strategy_id}/rebalance-stage", status_code=status.HTTP_201_CREATED)
async def stage_strategy_rebalance(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    uid = _parse_user_id(user_id)
    strategy_repo = StrategyRepository(db)
    session_repo = LiveSessionRepository(db)
    plan_repo = LiveRebalancePlanRepository(db)

    strategy_row = await strategy_repo.get_for_user(strategy_id, uid)
    if strategy_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Strategy not found")
    if strategy_row.type != "momentum":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Rebalance staging is currently implemented for momentum strategies only.",
        )
    if strategy_row.current_version_id is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Strategy has no active version to stage.",
        )

    current_version = await strategy_repo.get_version(strategy_row.current_version_id)
    if current_version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Current strategy version not found",
        )

    session_row = await session_repo.get_latest_for_strategy(user_id=uid, strategy_id=strategy_id)
    if session_row is None or session_row.mode != SessionMode.PAPER.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Start a paper session before staging a rebalance plan.",
        )

    await _sync_session_orders_from_broker(
        db=db,
        user_id=uid,
        session_row=session_row,
    )
    account_snapshot, positions, broker_error = _fetch_broker_runtime_snapshot(session_row)
    preview = await _build_momentum_rebalance_preview(
        strategy_version=current_version,
        current_version_id=strategy_row.current_version_id,
        account_snapshot=account_snapshot,
        positions=positions,
    )
    preview["strategy_id"] = str(strategy_id)
    preview["session_id"] = str(session_row.id)
    preview["broker_error"] = broker_error
    preview["strategy_type"] = strategy_row.type
    preview["paper_session_active"] = True
    preview["has_open_orders"] = any(
        getattr(order_row, "status", None) in _OPEN_ORDER_STATUSES
        for order_row in list(getattr(session_row, "orders", []) or [])
    )
    recent_plans = await plan_repo.list_recent_for_strategy(
        strategy_id=strategy_id,
        user_id=uid,
        limit=25,
    )
    latest_plan = recent_plans[0] if recent_plans else None
    baseline_plan = _select_monthly_baseline_plan(
        recent_plans,
        strategy_version_id=strategy_row.current_version_id,
        session_id=session_row.id,
        rebalance_month=str(preview.get("rebalance_month") or ""),
    )
    preview = _apply_completed_monthly_rebalance_policy(
        preview=preview,
        baseline_plan=baseline_plan,
        strategy_version_id=strategy_row.current_version_id,
        session_id=session_row.id,
        positions=positions,
        open_order_count=sum(
            1
            for order_row in list(getattr(session_row, "orders", []) or [])
            if getattr(order_row, "status", None) in _OPEN_ORDER_STATUSES
        ),
    )

    suggested_orders = list(preview.get("suggested_orders", []) or [])
    if not suggested_orders:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No rebalance orders are currently suggested for the latest preview snapshot.",
        )

    plan_row = await _create_rebalance_plan_from_preview(
        db=db,
        uid=uid,
        strategy_row=strategy_row,
        session_row=session_row,
        current_version=current_version,
        plan_repo=plan_repo,
        preview=preview,
        action="staged",
    )
    await db.commit()
    return {"plan": _rebalance_plan_to_dict(plan_row)}


@router.post("/rebalance-plans/{plan_id}/approve")
async def approve_rebalance_plan(
    plan_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    uid = _parse_user_id(user_id)
    plan_repo = LiveRebalancePlanRepository(db)
    session_repo = LiveSessionRepository(db)
    snapshot_repo = LivePortfolioSnapshotRepository(db)

    plan_row = await plan_repo.get_for_user(plan_id=plan_id, user_id=uid)
    if plan_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Rebalance plan not found")
    if plan_row.status == "approved":
        return {"plan": _rebalance_plan_to_dict(plan_row), "idempotent_replay": True}
    queued_release = plan_row.status == "queued_for_open"
    if queued_release and not _is_regular_us_equity_session_open():
        return {"plan": _rebalance_plan_to_dict(plan_row), "idempotent_replay": True}
    if plan_row.status not in {"staged", "queued_for_open"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Rebalance plan is not stageable for approval (status={plan_row.status}).",
        )

    session_row = await session_repo.get_for_user(plan_row.session_id, uid)
    if session_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Live session not found")
    if session_row.mode != SessionMode.PAPER.value or session_row.status != SessionStatus.ACTIVE.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The backing session must be an active paper session before approving a rebalance plan.",
        )

    await _sync_session_orders_from_broker(
        db=db,
        user_id=uid,
        session_row=session_row,
    )
    open_order_count = sum(
        1
        for order_row in list(getattr(session_row, "orders", []) or [])
        if getattr(order_row, "status", None) in _OPEN_ORDER_STATUSES
    )
    account_snapshot, _, broker_error = _fetch_broker_runtime_snapshot(session_row)
    guardrail_row = await _get_or_create_guardrail_row(
        db=db,
        user_id=uid,
        strategy_id=plan_row.strategy_id,
    )
    snapshots = await snapshot_repo.list_for_session(session_id=session_row.id, limit=500)
    risk_state = _evaluate_guardrail_state(
        guardrails=guardrail_row,
        snapshots=snapshots,
        account_snapshot=account_snapshot,
        broker_error=broker_error,
        open_order_count=open_order_count,
    )
    if risk_state["approval_blocked"]:
        if risk_state["auto_pause_on_breach"] and (
            risk_state["catastrophe_breached"]
            or risk_state["drawdown_breached"]
            or risk_state["kill_switch_active"]
        ):
            session_row.status = SessionStatus.PAUSED.value
        await alert_guardrail_blocked_rebalance(
            strategy_row=SimpleNamespace(
                id=plan_row.strategy_id,
                name=None,
            ),
            session_row=session_row,
            blocking_reasons=list(risk_state["blocking_reasons"]),
            rebalance_month=plan_row.rebalance_month,
            source="manual_approval",
        )
        blocking_reason_text = ", ".join(str(reason) for reason in risk_state["blocking_reasons"])
        if queued_release:
            plan_row.release_error = blocking_reason_text
            await persist_audit_entry(
                db,
                make_audit_entry(
                    user_id=uid,
                    entity_type="live_rebalance_plan",
                    entity_id=str(plan_row.id),
                    action="release_blocked",
                    new_value={
                        "session_id": session_row.id,
                        "blocking_reasons": risk_state["blocking_reasons"],
                        "session_status": session_row.status,
                    },
                    service="gateway",
                ),
            )
            await db.commit()
            return {"plan": _rebalance_plan_to_dict(plan_row), "idempotent_replay": True}

        plan_row.status = "approval_failed"
        plan_row.approval_error = blocking_reason_text
        await persist_audit_entry(
            db,
            make_audit_entry(
                user_id=uid,
                entity_type="live_rebalance_plan",
                entity_id=str(plan_row.id),
                action="approval_blocked",
                new_value={
                    "session_id": session_row.id,
                    "blocking_reasons": risk_state["blocking_reasons"],
                    "session_status": session_row.status,
                },
                service="gateway",
            ),
        )
        await db.commit()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Rebalance approval blocked by guardrails: {', '.join(risk_state['blocking_reasons'])}",
        )

    pending_items = [item for item in list(plan_row.items or []) if item.status in {"staged", "queued"}]
    if not pending_items:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No staged rebalance line items remain to approve.",
        )

    block_after_hours_equity_rebalance = getattr(
        guardrail_row,
        "block_after_hours_equity_rebalance",
        _default_guardrail_values()["block_after_hours_equity_rebalance"],
    )
    has_equity_orders = any(not _is_crypto_symbol(item.symbol) for item in pending_items)
    if (
        block_after_hours_equity_rebalance
        and has_equity_orders
        and not _is_regular_us_equity_session_open()
        and not queued_release
    ):
        await _queue_rebalance_plan_for_next_open(
            db=db,
            uid=uid,
            plan_row=plan_row,
            session_row=session_row,
            item_rows=pending_items,
            source="manual_approval",
        )
        await db.commit()
        return {
            "plan": _rebalance_plan_to_dict(plan_row),
            "idempotent_replay": False,
            "queued_for_open": True,
        }

    for item_row in pending_items:
        try:
            order_row, idempotent_replay = await _submit_session_order(
                db=db,
                user_id=uid,
                session_row=session_row,
                symbol=item_row.symbol,
                side=OrderSide(item_row.side),
                order_type=OrderType.MARKET,
                quantity=item_row.quantity,
                time_in_force=TimeInForce.DAY,
                client_order_id=_rebalance_plan_client_order_id(
                    plan_id=plan_row.id,
                    sequence=item_row.sequence,
                    symbol=item_row.symbol,
                    side=item_row.side,
                ),
                strategy_signal={
                    "source": "rebalance_plan",
                    "rebalance_plan_id": str(plan_row.id),
                    "rebalance_month": plan_row.rebalance_month,
                    "reason": item_row.reason,
                    "signal_symbol": item_row.symbol,
                },
            )
        except HTTPException as exc:
            item_row.status = "rejected"
            item_row.result_message = str(exc.detail)
            plan_row.status = "approval_failed"
            plan_row.approval_error = str(exc.detail)
            plan_row.release_error = str(exc.detail) if queued_release else None
            await persist_audit_entry(
                db,
                make_audit_entry(
                    user_id=uid,
                    entity_type="live_rebalance_plan",
                    entity_id=str(plan_row.id),
                    action="release_failed" if queued_release else "approval_failed",
                    new_value={
                        "session_id": session_row.id,
                        "failed_item_id": item_row.id,
                        "failed_symbol": item_row.symbol,
                        "reason": str(exc.detail),
                    },
                    service="gateway",
                ),
            )
            await db.commit()
            raise

        item_row.status = "submitted"
        item_row.submitted_order_id = order_row.id
        item_row.submitted_at = order_row.submitted_at or datetime.now(timezone.utc)
        item_row.result_message = "existing_order_reused" if idempotent_replay else "submitted"

    plan_row.status = "approved"
    transition_at = datetime.now(timezone.utc)
    plan_row.approved_at = plan_row.approved_at or transition_at
    plan_row.released_at = transition_at
    plan_row.queued_for_release_at = None
    plan_row.approval_error = None
    plan_row.release_error = None
    await persist_audit_entry(
        db,
        make_audit_entry(
            user_id=uid,
            entity_type="live_rebalance_plan",
            entity_id=str(plan_row.id),
            action="released" if queued_release else "approved",
            new_value={
                "session_id": session_row.id,
                "approved_item_count": len(pending_items),
                "status": plan_row.status,
            },
            service="gateway",
        ),
    )
    await db.commit()
    return {"plan": _rebalance_plan_to_dict(plan_row), "idempotent_replay": False}


@router.post("/rebalance-plans/{plan_id}/reject")
async def reject_rebalance_plan(
    plan_id: uuid.UUID,
    body: RejectRebalancePlanRequest,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    uid = _parse_user_id(user_id)
    plan_repo = LiveRebalancePlanRepository(db)

    plan_row = await plan_repo.get_for_user(plan_id=plan_id, user_id=uid)
    if plan_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Rebalance plan not found")
    if plan_row.status == "approved":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Approved rebalance plans cannot be rejected retroactively.",
        )
    if plan_row.status in {"rejected", "superseded"}:
        return {"plan": _rebalance_plan_to_dict(plan_row), "idempotent_replay": True}

    plan_row.status = "rejected"
    plan_row.rejected_at = datetime.now(timezone.utc)
    plan_row.rejection_reason = (body.reason or "operator_rejected").strip() or "operator_rejected"
    plan_row.approval_error = None
    await persist_audit_entry(
        db,
        make_audit_entry(
            user_id=uid,
            entity_type="live_rebalance_plan",
            entity_id=str(plan_row.id),
            action="rejected",
            new_value={
                "session_id": plan_row.session_id,
                "reason": plan_row.rejection_reason,
                "status": plan_row.status,
            },
            service="gateway",
        ),
    )
    await db.commit()
    return {"plan": _rebalance_plan_to_dict(plan_row), "idempotent_replay": False}


@router.post("/sessions", status_code=status.HTTP_201_CREATED)
async def start_live_session(
    body: StartLiveSessionRequest,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    uid = _parse_user_id(user_id)
    strategy_repo = StrategyRepository(db)
    broker_repo = BrokerConnectionRepository(db)
    session_repo = LiveSessionRepository(db)

    strategy_row = await strategy_repo.get_for_user(body.strategy_id, uid)
    if strategy_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Strategy not found")
    if strategy_row.current_version_id is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Strategy has no active version to run live.",
        )

    strategy_version = await strategy_repo.get_version(strategy_row.current_version_id)
    broker_connection_row = await broker_repo.get_for_user(body.broker_connection_id, uid)
    if broker_connection_row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Broker connection not found",
        )

    duplicate = await session_repo.get_open_for_strategy(
        user_id=uid,
        strategy_id=body.strategy_id,
        broker_connection_id=body.broker_connection_id,
    )
    if duplicate is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A live session for this strategy and broker connection is already open.",
        )

    connector = _build_alpaca_connector(broker_connection_row)
    try:
        account_snapshot = to_jsonable(connector.get_account())
    except Exception as exc:
        broker_connection_row.status = "error"
        logger.exception("Failed to verify Alpaca paper account for connection %s", broker_connection_row.id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to verify broker connection: {exc}",
        ) from exc

    now = datetime.now(timezone.utc)
    broker_connection_row.status = "connected"
    broker_connection_row.last_verified_at = now

    session_row = LiveSessionRow(
        id=uuid.uuid4(),
        user_id=uid,
        strategy_id=strategy_row.id,
        strategy_version_id=strategy_row.current_version_id,
        broker_connection_id=broker_connection_row.id,
        mode=SessionMode.PAPER.value,
        status=SessionStatus.ACTIVE.value,
        started_at=now,
    )
    await session_repo.add(session_row)

    session_payload = _session_to_dict(session_row)
    session_payload["broker_connection"] = _broker_connection_to_dict(broker_connection_row)

    await persist_audit_entry(
        db,
        make_audit_entry(
            user_id=uid,
            entity_type="live_session",
            entity_id=str(session_row.id),
            action="started",
            new_value={
                "strategy_id": strategy_row.id,
                "strategy_version_id": strategy_row.current_version_id,
                "broker_connection_id": broker_connection_row.id,
                "mode": SessionMode.PAPER,
                "status": SessionStatus.ACTIVE,
                "account_snapshot": account_snapshot,
            },
            service="gateway",
        ),
    )

    configured_symbols = _extract_strategy_symbols(
        strategy_version.config if strategy_version is not None else None
    )
    runtime_metrics = _runtime_metrics(
        configured_symbols=configured_symbols,
        positions=[],
        open_orders=[],
        account=account_snapshot,
    )
    await persist_portfolio_snapshot(
        db=db,
        user_id=uid,
        session_row=session_row,
        account_snapshot=account_snapshot,
        positions=[],
        runtime_metrics=runtime_metrics,
        open_orders=[],
        force=True,
    )

    return {
        "session": session_payload,
        "account": account_snapshot,
    }


@router.get("/sessions/{session_id}")
async def get_live_session(
    session_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    repo = LiveSessionRepository(db)
    session_row = await repo.get_for_user(session_id, _parse_user_id(user_id))
    if session_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Live session not found")
    return {"session": _session_to_dict(session_row)}


@router.get("/sessions/{session_id}/orders")
async def list_session_orders(
    session_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[dict[str, Any]]:
    session_repo = LiveSessionRepository(db)
    order_repo = OrderRepository(db)
    session_row = await session_repo.get_for_user(session_id, _parse_user_id(user_id))
    if session_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Live session not found")
    await _sync_session_orders_from_broker(
        db=db,
        user_id=_parse_user_id(user_id),
        session_row=session_row,
    )
    orders = await order_repo.list_for_session(session_id)
    return [_order_to_dict(order) for order in orders]


@router.post("/sessions/{session_id}/orders", status_code=status.HTTP_201_CREATED)
async def submit_manual_order(
    session_id: uuid.UUID,
    body: SubmitOrderRequest,
    response: Response,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    uid = _parse_user_id(user_id)
    session_repo = LiveSessionRepository(db)

    session_row = await session_repo.get_for_user(session_id, uid)
    if session_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Live session not found")
    if session_row.status != SessionStatus.ACTIVE.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Live session is not active (status={session_row.status})",
        )

    order_row, idempotent_replay = await _submit_session_order(
        db=db,
        user_id=uid,
        session_row=session_row,
        symbol=body.symbol,
        side=body.side,
        order_type=body.type,
        quantity=body.quantity,
        time_in_force=body.time_in_force,
        limit_price=body.limit_price,
        stop_price=body.stop_price,
        client_order_id=body.client_order_id,
        strategy_signal=body.strategy_signal,
    )
    if idempotent_replay:
        response.status_code = status.HTTP_200_OK
        return {
            "order": _order_to_dict(order_row),
            "idempotent_replay": True,
        }

    return {
        "order": _order_to_dict(order_row),
        "idempotent_replay": False,
    }


@router.post("/sessions/{session_id}/stop")
async def stop_live_session(
    session_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    uid = _parse_user_id(user_id)
    session_repo = LiveSessionRepository(db)
    order_repo = OrderRepository(db)

    session_row = await session_repo.get_for_user(session_id, uid)
    if session_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Live session not found")

    if session_row.status == SessionStatus.STOPPED.value:
        return {
            "session": _session_to_dict(session_row),
            "cancelled_orders": 0,
            "positions_closed": False,
            "idempotent_replay": True,
        }

    connector = _build_alpaca_connector(session_row.broker_connection)
    session_row.status = SessionStatus.STOPPING.value
    await db.commit()

    try:
        cancelled_broker_orders = connector.cancel_all_orders()
        connector.close_all_positions()
    except Exception as exc:
        logger.exception("Failed to stop live session %s cleanly", session_id)
        session_row.status = SessionStatus.ERROR.value
        await persist_audit_entry(
            db,
            make_audit_entry(
                user_id=uid,
                entity_type="live_session",
                entity_id=str(session_id),
                action="stop_failed",
                new_value={"status": SessionStatus.ERROR, "reason": str(exc)},
                service="gateway",
            ),
        )
        await db.commit()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to stop live session cleanly: {exc}",
        ) from exc

    cancelled_local_orders = await order_repo.cancel_open_orders_for_session(
        session_id=session_id,
        reason="session_stopped",
    )
    session_row.status = SessionStatus.STOPPED.value
    session_row.ended_at = datetime.now(timezone.utc)

    await persist_audit_entry(
        db,
        make_audit_entry(
            user_id=uid,
            entity_type="live_session",
            entity_id=str(session_id),
            action="stopped",
            new_value={
                "status": SessionStatus.STOPPED,
                "cancelled_broker_orders": cancelled_broker_orders,
                "cancelled_local_orders": cancelled_local_orders,
                "positions_closed": True,
            },
            service="gateway",
        ),
    )
    await db.commit()

    return {
        "session": _session_to_dict(session_row),
        "cancelled_orders": max(cancelled_broker_orders, cancelled_local_orders),
        "positions_closed": True,
        "idempotent_replay": False,
    }
