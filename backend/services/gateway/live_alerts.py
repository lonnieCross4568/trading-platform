"""Operational alert helpers for live and paper strategy runtime events."""
from __future__ import annotations

import logging
import uuid
from typing import Any

from core.alerts import dispatch_alert

logger = logging.getLogger(__name__)


def _strategy_label(strategy_row: Any) -> str:
    name = str(getattr(strategy_row, "name", "") or "").strip()
    return name or f"strategy {getattr(strategy_row, 'id', 'unknown')}"


async def _safe_dispatch(**kwargs: Any) -> dict[str, Any]:
    try:
        return await dispatch_alert(**kwargs)
    except Exception as exc:  # pragma: no cover - defensive alert path
        logger.warning("Failed to dispatch live runtime alert: %s", exc)
        return {"status": "failed", "reason": str(exc)}


async def alert_broker_runtime_degraded(
    *,
    strategy_row: Any,
    session_row: Any,
    broker_error: str,
) -> dict[str, Any]:
    return await _safe_dispatch(
        title="Paper session broker runtime degraded",
        message=(
            f"{_strategy_label(strategy_row)} session {session_row.id} could not refresh broker runtime state: "
            f"{broker_error}"
        ),
        severity="warning",
        service="gateway",
        details={
            "user_id": str(getattr(strategy_row, "user_id", "")) if getattr(strategy_row, "user_id", None) else None,
            "strategy_id": str(getattr(strategy_row, "id", "")),
            "strategy_name": getattr(strategy_row, "name", None),
            "session_id": str(getattr(session_row, "id", "")),
            "broker_connection_id": str(getattr(session_row, "broker_connection_id", "")),
            "broker_error": broker_error,
        },
        dedupe_key=f"live-runtime:broker-error:{session_row.id}:{broker_error}",
    )


async def alert_rebalance_plan_staged(
    *,
    strategy_row: Any,
    session_row: Any,
    plan_row: Any,
    auto_staged: bool,
) -> dict[str, Any]:
    staged_label = "Auto-staged" if auto_staged else "Staged"
    return await _safe_dispatch(
        title=f"{staged_label} momentum rebalance plan",
        message=(
            f"{staged_label.lower()} {len(list(getattr(plan_row, 'items', []) or []))} rebalance line item(s) "
            f"for {_strategy_label(strategy_row)} in {getattr(plan_row, 'rebalance_month', 'unknown month')}."
        ),
        severity="info",
        service="gateway",
        details={
            "user_id": str(getattr(strategy_row, "user_id", "")) if getattr(strategy_row, "user_id", None) else None,
            "strategy_id": str(getattr(strategy_row, "id", "")),
            "strategy_name": getattr(strategy_row, "name", None),
            "session_id": str(getattr(session_row, "id", "")),
            "plan_id": str(getattr(plan_row, "id", "")),
            "rebalance_month": getattr(plan_row, "rebalance_month", None),
            "status": getattr(plan_row, "status", None),
            "item_count": len(list(getattr(plan_row, "items", []) or [])),
            "auto_staged": auto_staged,
        },
        dedupe_key=f"live-runtime:rebalance-plan:{plan_row.id}:staged",
    )


async def alert_guardrail_blocked_rebalance(
    *,
    strategy_row: Any,
    session_row: Any,
    blocking_reasons: list[str],
    rebalance_month: str | None,
    source: str,
) -> dict[str, Any]:
    reasons_text = ", ".join(blocking_reasons) if blocking_reasons else "unknown reasons"
    return await _safe_dispatch(
        title="Momentum rebalance blocked by guardrails",
        message=(
            f"{_strategy_label(strategy_row)} could not proceed with the current rebalance "
            f"for {rebalance_month or 'the active month'} because guardrails blocked it: {reasons_text}."
        ),
        severity="warning",
        service="gateway",
        details={
            "user_id": str(getattr(strategy_row, "user_id", "")) if getattr(strategy_row, "user_id", None) else None,
            "strategy_id": str(getattr(strategy_row, "id", "")),
            "strategy_name": getattr(strategy_row, "name", None),
            "session_id": str(getattr(session_row, "id", "")),
            "blocking_reasons": blocking_reasons,
            "rebalance_month": rebalance_month,
            "source": source,
        },
        dedupe_key=(
            f"live-runtime:rebalance-blocked:{session_row.id}:{rebalance_month or 'unknown'}:"
            f"{'-'.join(sorted(blocking_reasons))}"
        ),
    )


async def alert_session_auto_paused(
    *,
    strategy_row: Any,
    session_row: Any,
    blocking_reasons: list[str],
    current_drawdown_pct: float,
    current_loss_pct: float,
) -> dict[str, Any]:
    reasons_text = ", ".join(blocking_reasons) if blocking_reasons else "risk breach"
    return await _safe_dispatch(
        title="Paper session auto-paused by guardrails",
        message=(
            f"{_strategy_label(strategy_row)} session {session_row.id} was auto-paused after a hard guardrail breach "
            f"({reasons_text}). Drawdown {current_drawdown_pct:.2f}% | loss {current_loss_pct:.2f}%."
        ),
        severity="critical",
        service="gateway",
        details={
            "user_id": str(getattr(strategy_row, "user_id", "")) if getattr(strategy_row, "user_id", None) else None,
            "strategy_id": str(getattr(strategy_row, "id", "")),
            "strategy_name": getattr(strategy_row, "name", None),
            "session_id": str(getattr(session_row, "id", "")),
            "blocking_reasons": blocking_reasons,
            "current_drawdown_pct": current_drawdown_pct,
            "current_loss_pct": current_loss_pct,
        },
        dedupe_key=f"live-runtime:auto-pause:{session_row.id}:{'-'.join(sorted(blocking_reasons))}",
    )


async def alert_manual_test_delivery(
    *,
    strategy_row: Any,
    session_row: Any | None,
) -> dict[str, Any]:
    session_text = (
        f" Runtime session: {getattr(session_row, 'id', 'unknown')}."
        if session_row is not None
        else " No active runtime session is attached right now."
    )
    return await _safe_dispatch(
        title="Manual alert delivery test",
        message=(
            f"This is a manual operator test alert for {_strategy_label(strategy_row)}."
            f"{session_text} Verify that webhook and SMS destinations receive it."
        ),
        severity="info",
        service="gateway",
        details={
            "user_id": str(getattr(strategy_row, "user_id", "")) if getattr(strategy_row, "user_id", None) else None,
            "strategy_id": str(getattr(strategy_row, "id", "")),
            "strategy_name": getattr(strategy_row, "name", None),
            "session_id": str(getattr(session_row, "id", "")) if session_row is not None else None,
            "manual_test": True,
        },
        dedupe_key=f"live-runtime:manual-test:{getattr(strategy_row, 'id', 'unknown')}:{uuid.uuid4()}",
    )


async def alert_settings_test_delivery(
    *,
    session_row: Any | None,
) -> dict[str, Any]:
    session_text = (
        f" Latest runtime session: {getattr(session_row, 'id', 'unknown')}."
        if session_row is not None
        else " No runtime session is attached right now."
    )
    return await _safe_dispatch(
        title="Manual alert delivery test",
        message=(
            "This is a manual alert delivery test from Settings."
            f"{session_text} Verify that webhook and SMS destinations receive it."
        ),
        severity="info",
        service="gateway",
        details={
            "user_id": str(getattr(session_row, "user_id", "")) if getattr(session_row, "user_id", None) else None,
            "session_id": str(getattr(session_row, "id", "")) if session_row is not None else None,
            "manual_test": True,
            "source": "settings",
        },
        dedupe_key=f"live-runtime:manual-test:settings:{uuid.uuid4()}",
    )
