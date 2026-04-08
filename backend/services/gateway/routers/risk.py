"""Risk management endpoints — session limits, events, and kill switch."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from decimal import Decimal
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from core.audit import make_audit_entry, persist_audit_entry, to_jsonable
from core.config import get_settings
from core.db import get_db
from core.models.enums import SessionMode, SessionStatus
from core.repositories.live_portfolio_snapshot_repository import LivePortfolioSnapshotRepository
from core.repositories.live_session_repository import LiveSessionRepository
from core.repositories.strategy_repository import StrategyRepository
from ..middleware.auth import get_current_user
from . import live as live_router

router = APIRouter()
settings = get_settings()
logger = logging.getLogger(__name__)


class RiskLimitsRequest(BaseModel):
    max_daily_loss_pct: float = Field(ge=0.1, le=50)
    max_position_size_pct: float = Field(ge=0.1, le=100)
    max_positions: int = Field(ge=1, le=250)


def _to_decimal(value: Any) -> Decimal:
    try:
        return Decimal(str(value))
    except Exception:
        return Decimal("0")


def _config_node(config: dict[str, Any] | None, *path: str, default: Any = None) -> Any:
    node: Any = config or {}
    for key in path:
        if not isinstance(node, dict):
            return default
        node = node.get(key)
        if node is None:
            return default
    return node if node is not None else default


def _strategy_max_position_size_pct(config: dict[str, Any] | None) -> float:
    raw = (
        _config_node(config, "risk", "maxPositionPercentOfAccount", default=None)
        if config
        else None
    )
    if raw is None:
        raw = (config or {}).get("position_size_pct")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = live_router._default_guardrail_values()["max_position_size_pct"]
    return max(0.1, min(value, 100.0))


def _strategy_max_positions(config: dict[str, Any] | None) -> int:
    candidates: list[int] = []
    for raw in (
        _config_node(config, "risk", "maxOpenPositions", default=None),
        _config_node(config, "universe", "maxConcurrentSymbols", default=None),
    ):
        try:
            value = int(raw)
        except (TypeError, ValueError):
            continue
        if value > 0:
            candidates.append(value)
    if not candidates:
        return int(live_router._default_guardrail_values()["max_positions"])
    return min(candidates)


def _effective_limits(
    *,
    guardrail_row: Any,
    strategy_version: Any | None,
) -> dict[str, float | int]:
    config = strategy_version.config if strategy_version is not None else {}
    return {
        "max_daily_loss_pct": float(
            to_jsonable(guardrail_row.max_daily_loss_pct)
            if getattr(guardrail_row, "max_daily_loss_pct", None) is not None
            else live_router._default_guardrail_values()["max_daily_loss_pct"]
        ),
        "max_position_size_pct": float(
            to_jsonable(guardrail_row.max_position_size_pct)
            if getattr(guardrail_row, "max_position_size_pct", None) is not None
            else _strategy_max_position_size_pct(config)
        ),
        "max_positions": int(
            guardrail_row.max_positions
            if getattr(guardrail_row, "max_positions", None) is not None
            else _strategy_max_positions(config)
        ),
    }


def _open_order_count(session_row: Any) -> int:
    return sum(
        1
        for order_row in list(getattr(session_row, "orders", []) or [])
        if getattr(order_row, "status", None) in live_router._OPEN_ORDER_STATUSES
    )


def _daily_loss_pct(
    *,
    snapshots: list[Any],
    account_snapshot: dict[str, Any] | None,
) -> float:
    ordered_snapshots = sorted(
        list(snapshots or []),
        key=lambda snapshot: (
            snapshot.snapshot_at.isoformat() if getattr(snapshot, "snapshot_at", None) else "",
            str(getattr(snapshot, "id", "")),
        ),
    )
    if not ordered_snapshots and account_snapshot is None:
        return 0.0

    latest_snapshot = ordered_snapshots[-1] if ordered_snapshots else None
    latest_timestamp = getattr(latest_snapshot, "snapshot_at", None)
    latest_day = latest_timestamp.date() if latest_timestamp is not None else datetime.now(timezone.utc).date()
    current_equity = float(
        to_jsonable(account_snapshot.get("equity")) if account_snapshot else to_jsonable(getattr(latest_snapshot, "equity", 0))
    )
    day_snapshots = [
        snapshot
        for snapshot in ordered_snapshots
        if getattr(snapshot, "snapshot_at", None) is not None
        and snapshot.snapshot_at.date() == latest_day
    ]
    start_equity = float(
        to_jsonable(day_snapshots[0].equity)
        if day_snapshots
        else current_equity
    )
    if start_equity <= 0:
        return 0.0
    return max(0.0, ((start_equity - current_equity) / start_equity) * 100.0)


def _position_weight_pct(position: dict[str, Any], equity: float) -> float:
    if equity <= 0:
        return 0.0
    market_value = abs(float(to_jsonable(position.get("market_value", 0))))
    return (market_value / equity) * 100.0


async def _load_session_context(
    *,
    session_id: UUID,
    user_id: str,
    db: AsyncSession,
) -> tuple[UUID, Any, Any | None, Any]:
    uid = live_router._parse_user_id(user_id)
    session_repo = LiveSessionRepository(db)
    strategy_repo = StrategyRepository(db)
    session_row = await session_repo.get_for_user(session_id, uid)
    if session_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Live session not found")

    strategy_version = (
        await strategy_repo.get_version(session_row.strategy_version_id)
        if getattr(session_row, "strategy_version_id", None) is not None
        else None
    )
    guardrail_row = await live_router._get_or_create_guardrail_row(
        db=db,
        user_id=uid,
        strategy_id=session_row.strategy_id,
    )
    return uid, session_row, strategy_version, guardrail_row


def _risk_event(
    *,
    event_type: str,
    severity: str,
    title: str,
    detail: str,
    observed_at: str | None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "type": event_type,
        "severity": severity,
        "title": title,
        "detail": detail,
        "observed_at": observed_at,
        "details": details or {},
    }


@router.get("/sessions/{session_id}/limits")
async def get_risk_limits(
    session_id: UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict:
    """Current effective risk limits for a live session."""
    _, session_row, strategy_version, guardrail_row = await _load_session_context(
        session_id=session_id,
        user_id=user_id,
        db=db,
    )
    limits = _effective_limits(guardrail_row=guardrail_row, strategy_version=strategy_version)
    return {
        "session_id": str(session_id),
        "strategy_id": str(session_row.strategy_id),
        "strategy_version_id": str(session_row.strategy_version_id),
        **limits,
    }


@router.put("/sessions/{session_id}/limits")
async def update_risk_limits(
    session_id: UUID,
    body: RiskLimitsRequest,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict:
    """Persist session-level risk limits on the live strategy guardrail record."""
    uid, session_row, _, guardrail_row = await _load_session_context(
        session_id=session_id,
        user_id=user_id,
        db=db,
    )

    guardrail_row.max_daily_loss_pct = Decimal(str(body.max_daily_loss_pct))
    guardrail_row.max_position_size_pct = Decimal(str(body.max_position_size_pct))
    guardrail_row.max_positions = int(body.max_positions)
    await db.flush()

    await persist_audit_entry(
        db,
        make_audit_entry(
            user_id=uid,
            entity_type="risk_session_limits",
            entity_id=str(session_id),
            action="updated",
            new_value={
                "strategy_id": str(session_row.strategy_id),
                "max_daily_loss_pct": body.max_daily_loss_pct,
                "max_position_size_pct": body.max_position_size_pct,
                "max_positions": body.max_positions,
            },
            service="gateway",
        ),
    )

    return {
        "session_id": str(session_id),
        "strategy_id": str(session_row.strategy_id),
        "strategy_version_id": str(session_row.strategy_version_id),
        "max_daily_loss_pct": body.max_daily_loss_pct,
        "max_position_size_pct": body.max_position_size_pct,
        "max_positions": body.max_positions,
    }


@router.get("/sessions/{session_id}/events")
async def get_risk_events(
    session_id: UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[dict]:
    """Live risk events derived from broker state, snapshots, and guardrail limits."""
    uid, session_row, strategy_version, guardrail_row = await _load_session_context(
        session_id=session_id,
        user_id=user_id,
        db=db,
    )
    snapshot_repo = LivePortfolioSnapshotRepository(db)

    await live_router._sync_session_orders_from_broker(
        db=db,
        user_id=uid,
        session_row=session_row,
    )
    account_snapshot, positions, broker_error = live_router._fetch_broker_runtime_snapshot(session_row)
    snapshots = await snapshot_repo.list_for_session(session_id=session_id, limit=500)
    open_order_count = _open_order_count(session_row)
    risk_state = live_router._evaluate_guardrail_state(
        guardrails=guardrail_row,
        snapshots=snapshots,
        account_snapshot=account_snapshot,
        broker_error=broker_error,
        open_order_count=open_order_count,
    )
    limits = _effective_limits(guardrail_row=guardrail_row, strategy_version=strategy_version)

    observed_at = (
        account_snapshot.get("updated_at")
        if isinstance(account_snapshot, dict) and account_snapshot.get("updated_at")
        else (
            snapshots[-1].snapshot_at.isoformat()
            if snapshots and getattr(snapshots[-1], "snapshot_at", None) is not None
            else datetime.now(timezone.utc).isoformat()
        )
    )
    events: list[dict[str, Any]] = []

    if risk_state["kill_switch_active"]:
        events.append(
            _risk_event(
                event_type="kill_switch_active",
                severity="critical",
                title="Kill switch is active",
                detail="The strategy is hard-blocked until the kill switch is released.",
                observed_at=observed_at,
            )
        )

    if broker_error:
        events.append(
            _risk_event(
                event_type="broker_error",
                severity="critical",
                title="Broker runtime error",
                detail=str(broker_error),
                observed_at=observed_at,
            )
        )

    configured_symbols = live_router._extract_strategy_symbols(
        strategy_version.config if strategy_version is not None else None
    )
    active_symbols = [
        str(position.get("symbol", "")).strip().upper()
        for position in positions
        if str(position.get("symbol", "")).strip()
    ]
    news_review = await live_router._build_strategy_news_review(
        strategy_id=session_row.strategy_id,
        configured_symbols=configured_symbols,
        active_symbols=active_symbols,
    )
    if news_review is not None and news_review.get("status") in {"review", "pause"}:
        events.append(
            _risk_event(
                event_type="news_review_signal",
                severity="critical" if news_review.get("status") == "pause" else "warning",
                title="Recent news needs operator review",
                detail=str(news_review.get("summary") or "Recent headlines warrant a manual review."),
                observed_at=str(news_review.get("checked_at") or observed_at),
                details=news_review,
            )
        )

    if risk_state["drawdown_breached"]:
        events.append(
            _risk_event(
                event_type="max_drawdown_breached",
                severity="critical",
                title="Strategy drawdown limit breached",
                detail=(
                    f"Current drawdown is {risk_state['current_drawdown_pct']:.2f}% against a "
                    f"{risk_state['max_strategy_drawdown_pct']:.2f}% limit."
                ),
                observed_at=observed_at,
            )
        )
    elif risk_state["current_drawdown_pct"] >= risk_state["max_strategy_drawdown_pct"] * 0.8 > 0:
        events.append(
            _risk_event(
                event_type="max_drawdown_warning",
                severity="warning",
                title="Strategy drawdown approaching limit",
                detail=(
                    f"Current drawdown is {risk_state['current_drawdown_pct']:.2f}% of a "
                    f"{risk_state['max_strategy_drawdown_pct']:.2f}% limit."
                ),
                observed_at=observed_at,
            )
        )

    daily_loss_pct = _daily_loss_pct(snapshots=snapshots, account_snapshot=account_snapshot)
    if daily_loss_pct >= float(limits["max_daily_loss_pct"]):
        events.append(
            _risk_event(
                event_type="daily_loss_breached",
                severity="critical",
                title="Session daily loss limit breached",
                detail=(
                    f"Estimated daily loss is {daily_loss_pct:.2f}% against a "
                    f"{float(limits['max_daily_loss_pct']):.2f}% limit."
                ),
                observed_at=observed_at,
            )
        )
    elif daily_loss_pct >= float(limits["max_daily_loss_pct"]) * 0.8 > 0:
        events.append(
            _risk_event(
                event_type="daily_loss_warning",
                severity="warning",
                title="Session daily loss approaching limit",
                detail=(
                    f"Estimated daily loss is {daily_loss_pct:.2f}% of a "
                    f"{float(limits['max_daily_loss_pct']):.2f}% limit."
                ),
                observed_at=observed_at,
            )
        )

    max_positions_limit = int(limits["max_positions"])
    if len(positions) > max_positions_limit:
        events.append(
            _risk_event(
                event_type="position_count_limit",
                severity="critical",
                title="Position count exceeds configured cap",
                detail=(
                    f"The session is carrying {len(positions)} positions against a "
                    f"{max_positions_limit} position limit."
                ),
                observed_at=observed_at,
            )
        )

    current_equity = float(risk_state["current_equity"])
    overweight_positions = [
        {
            "symbol": str(position.get("symbol", "")).upper(),
            "weight_pct": _position_weight_pct(position, current_equity),
        }
        for position in positions
        if _position_weight_pct(position, current_equity) > float(limits["max_position_size_pct"])
    ]
    if overweight_positions:
        label = ", ".join(
            f"{item['symbol']} ({item['weight_pct']:.1f}%)"
            for item in sorted(overweight_positions, key=lambda item: item["weight_pct"], reverse=True)[:3]
        )
        events.append(
            _risk_event(
                event_type="position_size_limit",
                severity="critical",
                title="One or more positions exceed size limit",
                detail=(
                    f"Configured max position size is {float(limits['max_position_size_pct']):.1f}%. "
                    f"Breaches: {label}."
                ),
                observed_at=observed_at,
            )
        )

    if (
        guardrail_row.block_approval_with_open_orders
        and open_order_count > 0
    ):
        events.append(
            _risk_event(
                event_type="open_orders_block",
                severity="warning",
                title="Open orders are blocking fresh approvals",
                detail=(
                    f"{open_order_count} routed order(s) are still open, so fresh rebalances remain blocked."
                ),
                observed_at=observed_at,
            )
        )

    severity_rank = {"critical": 0, "warning": 1, "info": 2}
    return sorted(
        events,
        key=lambda event: (
            severity_rank.get(str(event.get("severity")), 3),
            str(event.get("title", "")),
        ),
    )


@router.post("/sessions/{session_id}/kill-switch", status_code=status.HTTP_200_OK)
async def trigger_kill_switch(
    session_id: UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: AsyncSession = Depends(get_db),
) -> dict:
    """
    Emergency kill switch — cancels all open orders and closes all positions.
    Paper sessions are always allowed; true live sessions require LIVE_TRADING_ENABLED.
    """
    uid, session_row, _, guardrail_row = await _load_session_context(
        session_id=session_id,
        user_id=user_id,
        db=db,
    )

    if session_row.mode == SessionMode.LIVE.value and not settings.live_trading_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Live trading is not enabled.",
        )

    logger.critical("KILL SWITCH triggered by user %s for session %s", user_id, session_id)

    try:
        connector = live_router._build_alpaca_connector(session_row.broker_connection)
        cancelled_orders = int(connector.cancel_all_orders() or 0)
        connector.close_all_positions()
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Kill switch failed for session %s", session_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Kill switch failed at broker layer: {exc}",
        ) from exc

    guardrail_row.kill_switch_active = True
    session_row.status = SessionStatus.PAUSED.value
    await db.flush()

    await persist_audit_entry(
        db,
        make_audit_entry(
            user_id=uid,
            entity_type="risk_session",
            entity_id=str(session_id),
            action="kill_switch_triggered",
            new_value={
                "status": "kill_switch_triggered",
                "session_status": session_row.status,
                "cancelled_orders": cancelled_orders,
                "kill_switch_active": True,
                "message": "All open orders were cancelled and broker positions were sent to flatten.",
            },
            service="gateway",
        ),
    )

    return {
        "session_id": str(session_id),
        "status": "kill_switch_triggered",
        "session_status": session_row.status,
        "cancelled_orders": cancelled_orders,
        "kill_switch_active": True,
        "message": "All open orders were cancelled and broker positions were sent to flatten.",
    }
