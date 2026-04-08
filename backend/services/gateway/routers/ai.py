"""AI recommendation endpoints."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from core.audit import make_audit_entry, persist_audit_entry
from core.config import get_settings
from core.correlation import correlation_headers
from core.db import AsyncSessionFactory, get_db
from core.orm_models import (
    AIRecommendationRow,
    BacktestJobRow,
    OptimizationRunRow,
    StrategyRow,
    StrategyVersionRow,
)
from core.repositories.ai_recommendation_repository import AIRecommendationRepository
from core.repositories.backtest_repository import BacktestRepository
from ..middleware.auth import get_current_user

router = APIRouter()
logger = logging.getLogger(__name__)
settings = get_settings()

# ── In-memory loop registry (one loop per strategy at a time) ─────────────────
_active_loops: dict[str, "OptimizationLoopState"] = {}


@dataclass
class OptimizationLoopState:
    loop_id: str
    strategy_id: str
    user_id: str
    status: str                             # running | completed | cancelled | failed
    max_iterations: int
    iteration: int = 0
    stop_reason: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    started_at: str = ""
    completed_at: str | None = None
    history_run_id: str | None = None
    task: asyncio.Task | None = field(default=None, repr=False)


# ── Helpers ───────────────────────────────────────────────────────────────────

class RejectRequest(BaseModel):
    reason: str = ""


_ML_INTRADAY_OPTIMIZATION_GRANULARITIES = {
    "5m",
    "5min",
    "15m",
    "15min",
    "30m",
    "30min",
    "1h",
    "1hour",
    "4h",
    "4hour",
}


def _normalize_optimization_granularity(value: Any) -> str:
    return str(value or "").strip().lower()


def _validate_optimization_backtest_config(
    strategy_type: str,
    backtest_config: dict[str, Any],
) -> None:
    granularity = _normalize_optimization_granularity(backtest_config.get("data_granularity"))

    if strategy_type == "ml_signal_intraday" and granularity not in _ML_INTRADAY_OPTIMIZATION_GRANULARITIES:
        raise HTTPException(
            status_code=400,
            detail=(
                "ML Signal Intraday optimization requires intraday bars "
                "(5Min, 15Min, 30Min, 1Hour, or 4Hour). "
                f"Received {backtest_config.get('data_granularity') or 'unknown'}."
            ),
        )


def _rec_to_dict(row: AIRecommendationRow) -> dict:
    return {
        "id": str(row.id),
        "user_id": str(row.user_id),
        "strategy_id": str(row.strategy_id),
        "strategy_version": row.strategy_version,
        "type": row.type,
        "status": row.status,
        "priority": row.priority,
        "title": row.title,
        "summary": row.summary,
        "reasoning": row.reasoning,
        "evidence": row.evidence,
        "proposed_changes": row.proposed_changes,
        "risk_assessment": row.risk_assessment,
        "explainability": row.explainability,
        "rejection_reason": row.rejection_reason,
        "created_at": row.created_at.isoformat(),
        "reviewed_at": row.reviewed_at.isoformat() if row.reviewed_at else None,
        "applied_at": row.applied_at.isoformat() if row.applied_at else None,
        "expires_at": row.expires_at.isoformat() if row.expires_at else None,
    }


async def _fire_and_forget_ai(url: str) -> None:
    """POST to the AI service without blocking the response."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(url, headers=correlation_headers())
    except Exception:
        pass  # Non-critical internal signal


async def _wait_for_backtest_job_terminal(
    job_id: uuid.UUID,
    user_id: str,
) -> BacktestJobRow | None:
    deadline = (
        asyncio.get_running_loop().time()
        + settings.backtest_task_queue_timeout_seconds
    )

    while True:
        async with AsyncSessionFactory() as session:
            job = await BacktestRepository(session).get_for_user(
                job_id,
                uuid.UUID(user_id),
            )
        if job is not None and job.status in {"completed", "failed", "cancelled"}:
            return job

        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for queued backtest {job_id} to reach a terminal state."
            )
        await asyncio.sleep(settings.backtest_task_poll_interval_seconds)


def _iso_or_none(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _coerce_symbols(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if item is not None]


def _coerce_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _optimization_run_to_dict(row: OptimizationRunRow) -> dict:
    return {
        "id": str(row.id),
        "strategy_id": str(row.strategy_id),
        "strategy_version_id": str(row.strategy_version_id) if row.strategy_version_id else None,
        "strategy_version": row.strategy_version,
        "resulting_strategy_version_id": (
            str(row.resulting_strategy_version_id) if row.resulting_strategy_version_id else None
        ),
        "resulting_strategy_version": row.resulting_strategy_version,
        "method": row.method,
        "status": row.status,
        "objective": row.objective,
        "start_date": row.start_date,
        "end_date": row.end_date,
        "symbols": row.symbols,
        "data_granularity": row.data_granularity,
        "initial_capital": row.initial_capital,
        "n_trials": row.n_trials,
        "max_iterations": row.max_iterations,
        "walk_forward_folds": row.walk_forward_folds,
        "apply_best": row.apply_best,
        "best_metrics": row.best_metrics,
        "validation_metrics": row.validation_metrics,
        "error_message": row.error_message,
        "created_at": row.created_at.isoformat(),
        "started_at": _iso_or_none(row.started_at),
        "completed_at": _iso_or_none(row.completed_at),
    }


async def _create_optimization_run_record(
    *,
    user_id: str,
    strategy_id: uuid.UUID,
    strategy_version_id: uuid.UUID | None,
    strategy_version: int | None,
    method: str,
    status: str,
    backtest_config: dict[str, Any],
    objective: str | None = None,
    n_trials: int | None = None,
    max_iterations: int | None = None,
    walk_forward_folds: int | None = None,
    apply_best: bool | None = None,
    started_at: datetime | None = None,
) -> str:
    row = OptimizationRunRow(
        user_id=uuid.UUID(user_id),
        strategy_id=strategy_id,
        strategy_version_id=strategy_version_id,
        strategy_version=strategy_version,
        method=method,
        status=status,
        objective=objective,
        start_date=str(backtest_config.get("start_date") or "") or None,
        end_date=str(backtest_config.get("end_date") or "") or None,
        symbols=_coerce_symbols(backtest_config.get("symbols")),
        data_granularity=str(backtest_config.get("data_granularity") or "") or None,
        initial_capital=_coerce_float(backtest_config.get("initial_capital")),
        n_trials=n_trials,
        max_iterations=max_iterations,
        walk_forward_folds=walk_forward_folds,
        apply_best=apply_best,
        started_at=started_at,
    )
    async with AsyncSessionFactory() as session:
        session.add(row)
        await session.commit()
        await session.refresh(row)
    return str(row.id)


async def _update_optimization_run_record(run_id: str | None, **fields: Any) -> None:
    if not run_id:
        return
    async with AsyncSessionFactory() as session:
        row = await session.get(OptimizationRunRow, uuid.UUID(run_id))
        if row is None:
            return
        for key, value in fields.items():
            if not hasattr(row, key):
                continue
            setattr(row, key, value)
        await session.commit()


def _best_loop_metrics(loop: OptimizationLoopState) -> dict[str, Any]:
    if not loop.history:
        return {}
    best_row = max(
        loop.history,
        key=lambda row: float(((row.get("metrics") or {}).get("sharpe_ratio")) or float("-inf")),
    )
    return dict(best_row.get("metrics") or {})


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/analyze/{strategy_id}", status_code=status.HTTP_202_ACCEPTED)
async def trigger_analysis(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Trigger an AI analysis for a strategy. Returns 202 immediately."""
    from sqlalchemy import select

    # Verify ownership
    result = await db.execute(
        select(StrategyRow).where(
            StrategyRow.id == strategy_id,
            StrategyRow.user_id == uuid.UUID(user_id),
        )
    )
    strategy = result.scalar_one_or_none()
    if strategy is None:
        raise HTTPException(status_code=404, detail="Strategy not found")

    # Load recent backtest results for context
    bt_repo = BacktestRepository(db)
    recent = await bt_repo.list_recent_for_strategy(strategy_id, limit=3)
    backtest_payload = [
        {
            "id": str(r.id),
            "job_id": str(r.job_id),
            "strategy_id": str(r.strategy_id),
            "strategy_version": r.strategy_version,
            "config": None,
            "metrics": r.metrics,
            "trade_records": (r.trade_records or [])[-25:],
            "per_symbol_metrics": r.per_symbol_metrics,
            "monthly_returns": r.monthly_returns,
            "risk_warnings": r.risk_warnings,
            "created_at": r.created_at.isoformat(),
        }
        for r in recent
    ]

    # Load strategy config from latest version
    from sqlalchemy import select as sel
    from core.orm_models import StrategyVersionRow
    ver_result = await db.execute(
        sel(StrategyVersionRow)
        .where(StrategyVersionRow.strategy_id == strategy_id)
        .order_by(StrategyVersionRow.version.desc())
        .limit(1)
    )
    version_row = ver_result.scalar_one_or_none()
    strategy_config = dict(version_row.config) if version_row else {}
    # parameters are stored in a separate column — merge them in for the AI context
    if version_row and version_row.parameters:
        strategy_config["parameters"] = version_row.parameters
    # ensure name/type are visible to the context builder
    if version_row and "name" not in strategy_config:
        strategy_config["name"] = strategy.name
    if version_row and "type" not in strategy_config:
        strategy_config["type"] = strategy.type

    payload = {
        "strategy_config": strategy_config,
        "user_id": user_id,
        "backtest_results": backtest_payload,
        "force": True,  # manual trigger always bypasses cooldown
    }

    # Fire off to AI service (non-blocking)
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{settings.ai_service_url}/analyze/{strategy_id}",
                json=payload,
                headers=correlation_headers(),
            )
            resp.raise_for_status()
            ai_result = resp.json()
    except Exception as exc:
        logger.warning("AI service call failed for strategy %s: %s", strategy_id, exc)
        ai_result = {"status": "error"}

    return {
        "strategy_id": str(strategy_id),
        "status": "analysis_queued",
        "recommendation_id": ai_result.get("recommendation_id"),
    }


@router.get("/recommendations")
async def list_recommendations(
    user_id: Annotated[str, Depends(get_current_user)],
    strategy_id: uuid.UUID | None = None,
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> list[dict]:
    repo = AIRecommendationRepository(db)
    rows = await repo.list_for_user(
        user_id=uuid.UUID(user_id),
        strategy_id=strategy_id,
        status=status_filter,
        limit=limit,
    )
    return [_rec_to_dict(r) for r in rows]


@router.get("/recommendations/{rec_id}")
async def get_recommendation(
    rec_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: AsyncSession = Depends(get_db),
) -> dict:
    repo = AIRecommendationRepository(db)
    row = await repo.get_for_user(rec_id, uuid.UUID(user_id))
    if row is None:
        raise HTTPException(status_code=404, detail="Recommendation not found")
    return _rec_to_dict(row)


def _apply_dot_path(config: dict, path: str, value: object) -> None:
    """Set a nested config value using dot-notation path, mutating config in place."""
    keys = path.split(".")
    node = config
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], dict):
            node[key] = {}
        node = node[key]
    node[keys[-1]] = value


@router.post("/recommendations/{rec_id}/approve")
async def approve_recommendation(
    rec_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: AsyncSession = Depends(get_db),
) -> dict:
    from sqlalchemy import select as sel
    from core.orm_models import StrategyRow, StrategyVersionRow
    import copy, hashlib, json

    repo = AIRecommendationRepository(db)
    row = await repo.get_for_user(rec_id, uuid.UUID(user_id))
    if row is None:
        raise HTTPException(status_code=404, detail="Recommendation not found")
    if row.status != "pending":
        raise HTTPException(status_code=409, detail=f"Cannot approve a '{row.status}' recommendation")

    # Apply proposed parameter changes to a new strategy version
    current_version = None
    new_version = None
    if row.proposed_changes:
        ver_result = await db.execute(
            sel(StrategyVersionRow)
            .where(StrategyVersionRow.strategy_id == row.strategy_id)
            .order_by(StrategyVersionRow.version.desc())
            .limit(1)
        )
        current_version = ver_result.scalar_one_or_none()
        if current_version:
            new_config = copy.deepcopy(current_version.config)
            for change in row.proposed_changes:
                param = change.get("parameter") if isinstance(change, dict) else change.parameter
                value = change.get("proposed_value") if isinstance(change, dict) else change.proposed_value
                if param and value is not None:
                    _apply_dot_path(new_config, param, value)

            config_hash = hashlib.sha256(
                json.dumps(new_config, sort_keys=True).encode()
            ).hexdigest()
            new_version = StrategyVersionRow(
                id=uuid.uuid4(),
                strategy_id=row.strategy_id,
                version=current_version.version + 1,
                config=new_config,
                parameters=current_version.parameters,
                created_by=uuid.UUID(user_id),
                change_summary=f"AI recommendation applied: {row.title}",
                config_hash=config_hash,
            )
            db.add(new_version)
            await db.flush()

            # Update strategy's current version pointer
            await db.execute(
                sel(StrategyRow).where(StrategyRow.id == row.strategy_id)
            )
            strat_result = await db.execute(
                sel(StrategyRow).where(StrategyRow.id == row.strategy_id)
            )
            strat = strat_result.scalar_one_or_none()
            if strat:
                strat.current_version_id = new_version.id

            logger.info(
                "Applied recommendation %s to strategy %s — created version %d",
                rec_id, row.strategy_id, new_version.version,
            )

    now = datetime.now(timezone.utc)
    await repo.update_status(rec_id, "applied", applied_at=now, reviewed_at=now)
    await persist_audit_entry(
        db,
        make_audit_entry(
            user_id=uuid.UUID(user_id),
            entity_type="ai_recommendation",
            entity_id=str(rec_id),
            action="recommendation_applied",
            old_value={
                "status": row.status,
                "strategy_version": row.strategy_version,
            },
            new_value={
                "status": "applied",
                "strategy_version": row.strategy_version,
                "new_version_id": str(new_version.id) if row.proposed_changes and current_version else None,
                "proposed_changes": row.proposed_changes,
            },
            service="gateway",
        ),
    )
    await db.commit()

    # Notify AI service to reset rejection counter (fire-and-forget)
    await _fire_and_forget_ai(
        f"{settings.ai_service_url}/internal/record-acceptance/{row.strategy_id}"
    )

    row.status = "applied"
    row.applied_at = now
    row.reviewed_at = now
    return _rec_to_dict(row)


@router.post("/recommendations/{rec_id}/reject")
async def reject_recommendation(
    rec_id: uuid.UUID,
    body: RejectRequest,
    user_id: Annotated[str, Depends(get_current_user)],
    db: AsyncSession = Depends(get_db),
) -> dict:
    repo = AIRecommendationRepository(db)
    row = await repo.get_for_user(rec_id, uuid.UUID(user_id))
    if row is None:
        raise HTTPException(status_code=404, detail="Recommendation not found")
    if row.status != "pending":
        raise HTTPException(status_code=409, detail=f"Cannot reject a '{row.status}' recommendation")

    now = datetime.now(timezone.utc)
    await repo.update_status(
        rec_id, "rejected",
        rejection_reason=body.reason or None,
        reviewed_at=now,
    )
    await persist_audit_entry(
        db,
        make_audit_entry(
            user_id=uuid.UUID(user_id),
            entity_type="ai_recommendation",
            entity_id=str(rec_id),
            action="recommendation_rejected",
            old_value={"status": row.status},
            new_value={
                "status": "rejected",
                "rejection_reason": body.reason or None,
            },
            service="gateway",
        ),
    )
    await db.commit()

    # Notify AI service to increment rejection counter (fire-and-forget)
    await _fire_and_forget_ai(
        f"{settings.ai_service_url}/internal/record-rejection/{row.strategy_id}"
    )

    row.status = "rejected"
    row.rejection_reason = body.reason or None
    row.reviewed_at = now
    return _rec_to_dict(row)


@router.get("/regime")
async def get_current_regime(
    user_id: Annotated[str, Depends(get_current_user)],
) -> dict:
    return {"regime": "unknown", "confidence": 0.0, "updated_at": None}


# ── Self-tuning optimization loop ─────────────────────────────────────────────

class OptimizeRequest(BaseModel):
    backtest_config: dict[str, Any]   # start_date, end_date, symbols, data_granularity, etc.
    max_iterations: int = 10
    target_sharpe: float | None = None
    target_win_rate: float | None = None   # 0.0–1.0
    max_drawdown_pct: float | None = None  # stop when drawdown is ≤ this %
    no_improvement_rounds: int = 3         # stop if Sharpe doesn't improve for N rounds


def _loop_to_dict(loop: OptimizationLoopState) -> dict:
    return {
        "loop_id": loop.loop_id,
        "strategy_id": loop.strategy_id,
        "status": loop.status,
        "iteration": loop.iteration,
        "max_iterations": loop.max_iterations,
        "stop_reason": loop.stop_reason,
        "history": loop.history,
        "started_at": loop.started_at,
        "completed_at": loop.completed_at,
    }


@router.post("/optimize/{strategy_id}", status_code=status.HTTP_202_ACCEPTED)
async def start_optimization_loop(
    strategy_id: uuid.UUID,
    body: OptimizeRequest,
    user_id: Annotated[str, Depends(get_current_user)],
    db: AsyncSession = Depends(get_db),
) -> dict:
    """
    Start a self-tuning loop: run backtest → AI analysis → apply changes → repeat.
    Stops when target metrics are reached, no improvement for N rounds, or max_iterations hit.
    """
    result = await db.execute(
        select(StrategyRow).where(
            StrategyRow.id == strategy_id,
            StrategyRow.user_id == uuid.UUID(user_id),
        )
    )
    strategy_row = result.scalar_one_or_none()
    if strategy_row is None:
        raise HTTPException(status_code=404, detail="Strategy not found")
    _validate_optimization_backtest_config(strategy_row.type, body.backtest_config)

    version_result = await db.execute(
        select(StrategyVersionRow)
        .where(StrategyVersionRow.strategy_id == strategy_id)
        .order_by(StrategyVersionRow.version.desc())
        .limit(1)
    )
    current_version = version_result.scalar_one_or_none()
    if current_version is None:
        raise HTTPException(status_code=404, detail="Strategy version not found")

    existing = _active_loops.get(str(strategy_id))
    if existing and existing.status == "running":
        raise HTTPException(
            status_code=409,
            detail="An optimization loop is already running for this strategy",
        )

    started_at = datetime.now(timezone.utc)
    history_run_id = await _create_optimization_run_record(
        user_id=user_id,
        strategy_id=strategy_id,
        strategy_version_id=current_version.id,
        strategy_version=current_version.version,
        method="self_tune",
        status="running",
        backtest_config=body.backtest_config,
        max_iterations=body.max_iterations,
        started_at=started_at,
    )

    loop = OptimizationLoopState(
        loop_id=str(uuid.uuid4()),
        strategy_id=str(strategy_id),
        user_id=user_id,
        status="running",
        max_iterations=body.max_iterations,
        started_at=started_at.isoformat(),
        history_run_id=history_run_id,
    )
    _active_loops[str(strategy_id)] = loop
    loop.task = asyncio.create_task(_run_optimization_loop(loop, body))

    return _loop_to_dict(loop)


@router.get("/optimize/{strategy_id}/status")
async def get_optimization_status(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
) -> dict:
    loop = _active_loops.get(str(strategy_id))
    if loop is None or loop.user_id != user_id:
        raise HTTPException(status_code=404, detail="No optimization loop found for this strategy")
    return _loop_to_dict(loop)


@router.delete("/optimize/{strategy_id}")
async def stop_optimization_loop(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
) -> dict:
    loop = _active_loops.get(str(strategy_id))
    if loop is None or loop.user_id != user_id:
        raise HTTPException(status_code=404, detail="No optimization loop found for this strategy")
    if loop.status != "running":
        raise HTTPException(status_code=409, detail=f"Loop is not running (status={loop.status})")
    loop.status = "cancelled"
    loop.stop_reason = "user_cancelled"
    loop.completed_at = datetime.now(timezone.utc).isoformat()
    if loop.task:
        loop.task.cancel()
    return _loop_to_dict(loop)


# ── Loop internals ────────────────────────────────────────────────────────────

def _meets_targets(metrics: dict, body: OptimizeRequest) -> bool:
    if body.target_sharpe is not None and float(metrics.get("sharpe_ratio") or 0) >= body.target_sharpe:
        return True
    if body.target_win_rate is not None and float(metrics.get("win_rate") or 0) >= body.target_win_rate:
        return True
    if body.max_drawdown_pct is not None and float(metrics.get("max_drawdown_pct") or 100) <= body.max_drawdown_pct:
        return True
    return False


def _apply_dot_path(config: dict, path: str, value: object) -> None:
    keys = path.split(".")
    node = config
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], dict):
            node[key] = {}
        node = node[key]
    node[keys[-1]] = value


async def _apply_recommendation_changes(rec_row: AIRecommendationRow) -> list[dict]:
    """Create a new strategy version with the recommendation's proposed changes applied."""
    async with AsyncSessionFactory() as session:
        ver_result = await session.execute(
            select(StrategyVersionRow)
            .where(StrategyVersionRow.strategy_id == rec_row.strategy_id)
            .order_by(StrategyVersionRow.version.desc())
            .limit(1)
        )
        current = ver_result.scalar_one_or_none()
        if not current or not rec_row.proposed_changes:
            return []

        new_config = copy.deepcopy(current.config)
        for ch in rec_row.proposed_changes:
            param = ch.get("parameter") if isinstance(ch, dict) else None
            value = ch.get("proposed_value") if isinstance(ch, dict) else None
            if param and value is not None:
                _apply_dot_path(new_config, param, value)

        config_hash = hashlib.sha256(json.dumps(new_config, sort_keys=True).encode()).hexdigest()
        new_version = StrategyVersionRow(
            id=uuid.uuid4(),
            strategy_id=current.strategy_id,
            version=current.version + 1,
            config=new_config,
            parameters=current.parameters,
            created_by=rec_row.user_id,
            change_summary=f"Self-tuning: {rec_row.title}",
            config_hash=config_hash,
        )
        session.add(new_version)
        await session.flush()

        strat_result = await session.execute(
            select(StrategyRow).where(StrategyRow.id == current.strategy_id)
        )
        strat = strat_result.scalar_one_or_none()
        if strat:
            strat.current_version_id = new_version.id

        now = datetime.now(timezone.utc)
        repo = AIRecommendationRepository(session)
        await repo.update_status(rec_row.id, "applied", applied_at=now, reviewed_at=now)
        await persist_audit_entry(
            session,
            make_audit_entry(
                user_id=rec_row.user_id,
                entity_type="ai_recommendation",
                entity_id=str(rec_row.id),
                action="recommendation_applied",
                old_value={
                    "status": rec_row.status,
                    "strategy_version": current.version,
                },
                new_value={
                    "status": "applied",
                    "strategy_version": current.version + 1,
                    "new_version_id": str(new_version.id),
                    "proposed_changes": rec_row.proposed_changes,
                },
                service="gateway",
            ),
        )
        await session.commit()

        logger.info(
            "Loop applied recommendation %s → strategy version %d",
            rec_row.id, new_version.version,
        )
        return rec_row.proposed_changes


async def _run_optimization_loop(loop: OptimizationLoopState, body: OptimizeRequest) -> None:
    """
    Core self-tuning loop:
      1. Load current strategy version
      2. Run backtest with that version
      3. Check stop conditions
      4. Call AI analysis (no_auto_apply=True — loop owns the apply step)
      5. Apply parameter changes
      6. Repeat
    """
    from services.gateway.routers.backtests import _run_backtest_bg
    from core.models.entities import BacktestConfig

    no_improvement_count = 0
    best_sharpe = float("-inf")

    try:
        for i in range(loop.max_iterations):
            if loop.status != "running":
                break

            loop.iteration = i + 1
            logger.info(
                "Self-tuning loop %s: iteration %d/%d",
                loop.loop_id, loop.iteration, loop.max_iterations,
            )

            # ── Step 1: load current strategy version ─────────────────────────
            async with AsyncSessionFactory() as session:
                ver_result = await session.execute(
                    select(StrategyVersionRow)
                    .join(StrategyRow, StrategyVersionRow.strategy_id == StrategyRow.id)
                    .where(StrategyRow.id == uuid.UUID(loop.strategy_id))
                    .order_by(StrategyVersionRow.version.desc())
                    .limit(1)
                )
                current_version = ver_result.scalar_one_or_none()
                if current_version is None:
                    loop.status = "failed"
                    loop.stop_reason = "strategy_version_not_found"
                    break
                strategy_version_id = current_version.id
                strategy_config = dict(current_version.config)
                if current_version.parameters:
                    strategy_config["parameters"] = current_version.parameters

            # ── Step 2: run backtest ──────────────────────────────────────────
            bt_dict = dict(body.backtest_config)
            bt_dict["strategy_version_id"] = str(strategy_version_id)
            bt_config = BacktestConfig.model_validate(bt_dict)

            job_id = uuid.uuid4()
            async with AsyncSessionFactory() as session:
                job_row = BacktestJobRow(
                    id=job_id,
                    user_id=uuid.UUID(loop.user_id),
                    strategy_id=uuid.UUID(loop.strategy_id),
                    strategy_version_id=strategy_version_id,
                    config=bt_config.model_dump(mode="json"),
                    status="queued",
                )
                session.add(job_row)
                await session.commit()

            task_enqueued = False
            if settings.backtest_task_queue_enabled:
                try:
                    from services.backtest.task_queue import enqueue_backtest_job

                    enqueue_backtest_job(str(job_id), loop.user_id)
                    task_enqueued = True
                except Exception:
                    logger.exception(
                        "Failed to enqueue optimization-loop backtest %s. "
                        "Falling back to in-process execution.",
                        job_id,
                    )

            if task_enqueued:
                try:
                    await _wait_for_backtest_job_terminal(job_id, loop.user_id)
                except TimeoutError:
                    loop.status = "failed"
                    loop.stop_reason = "backtest_timeout"
                    loop.completed_at = datetime.now(timezone.utc).isoformat()
                    logger.error(
                        "Self-tuning loop %s timed out waiting for backtest %s",
                        loop.loop_id,
                        job_id,
                    )
                    break
            else:
                await _run_backtest_bg(str(job_id), loop.user_id)

            # ── Step 3: read metrics ──────────────────────────────────────────
            async with AsyncSessionFactory() as session:
                job = await session.get(BacktestJobRow, job_id)
                if job is None or job.status == "failed":
                    loop.status = "failed"
                    loop.stop_reason = f"backtest_failed: {getattr(job, 'error_message', 'unknown')}"
                    break
                result_row = await BacktestRepository(session).get_result(job_id)
                metrics = result_row.metrics if result_row else {}

            iteration_record: dict[str, Any] = {
                "iteration": loop.iteration,
                "strategy_version": current_version.version,
                "metrics": {
                    "sharpe_ratio": float(metrics.get("sharpe_ratio") or 0),
                    "win_rate": float(metrics.get("win_rate") or 0),
                    "total_return_pct": float(metrics.get("total_return_pct") or 0),
                    "max_drawdown_pct": float(metrics.get("max_drawdown_pct") or 0),
                    "total_trades": int(metrics.get("total_trades") or 0),
                    "profit_factor": float(metrics.get("profit_factor") or 0),
                },
                "changes_applied": [],
            }

            # ── Step 4: check stop conditions ─────────────────────────────────
            if _meets_targets(metrics, body):
                loop.history.append(iteration_record)
                loop.status = "completed"
                loop.stop_reason = "targets_met"
                loop.completed_at = datetime.now(timezone.utc).isoformat()
                logger.info("Self-tuning loop %s: targets met", loop.loop_id)
                break

            # Track Sharpe improvement
            current_sharpe = float(metrics.get("sharpe_ratio") or 0)
            if current_sharpe > best_sharpe + 0.05:
                best_sharpe = current_sharpe
                no_improvement_count = 0
            else:
                no_improvement_count += 1

            if no_improvement_count >= body.no_improvement_rounds:
                loop.history.append(iteration_record)
                loop.status = "completed"
                loop.stop_reason = "no_improvement"
                loop.completed_at = datetime.now(timezone.utc).isoformat()
                logger.info(
                    "Self-tuning loop %s: no improvement for %d rounds",
                    loop.loop_id, body.no_improvement_rounds,
                )
                break

            # ── Step 5: AI analysis (loop owns apply — bypasses global auto-apply) ──
            async with AsyncSessionFactory() as session:
                recent = await BacktestRepository(session).list_recent_for_strategy(
                    uuid.UUID(loop.strategy_id), limit=3
                )
                backtest_payload = [
                    {
                        "id": str(r.id),
                        "job_id": str(r.job_id),
                        "strategy_id": str(r.strategy_id),
                        "strategy_version": r.strategy_version,
                        "config": None,
                        "metrics": r.metrics,
                        "trade_records": (r.trade_records or [])[-25:],
                        "per_symbol_metrics": r.per_symbol_metrics,
                        "monthly_returns": r.monthly_returns,
                        "risk_warnings": r.risk_warnings,
                        "created_at": r.created_at.isoformat(),
                    }
                    for r in recent
                ]

            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(
                    f"{settings.ai_service_url}/analyze/{loop.strategy_id}",
                    json={
                        "strategy_config": strategy_config,
                        "user_id": loop.user_id,
                        "backtest_results": backtest_payload,
                        "force": True,
                        "no_auto_apply": True,  # loop applies changes itself
                    },
                    headers=correlation_headers(),
                )
                resp.raise_for_status()
                ai_result = resp.json()

            rec_id_str = ai_result.get("recommendation_id")
            if not rec_id_str:
                loop.history.append(iteration_record)
                loop.status = "completed"
                loop.stop_reason = "no_recommendation_generated"
                loop.completed_at = datetime.now(timezone.utc).isoformat()
                break

            # ── Step 6: apply changes ─────────────────────────────────────────
            async with AsyncSessionFactory() as session:
                rec_row = await session.get(AIRecommendationRow, uuid.UUID(rec_id_str))

            if rec_row is None or rec_row.type not in ("parameter_adjustment", "risk_rule_change"):
                # AI suggested pause or something non-tunable — stop
                iteration_record["stop_signal"] = rec_row.type if rec_row else "unknown"
                loop.history.append(iteration_record)
                loop.status = "completed"
                loop.stop_reason = f"non_tunable_recommendation:{getattr(rec_row, 'type', 'unknown')}"
                loop.completed_at = datetime.now(timezone.utc).isoformat()
                break

            changes = await _apply_recommendation_changes(rec_row)
            if not changes:
                loop.history.append(iteration_record)
                loop.status = "completed"
                loop.stop_reason = "no_parameter_changes_proposed"
                loop.completed_at = datetime.now(timezone.utc).isoformat()
                break

            iteration_record["changes_applied"] = changes
            loop.history.append(iteration_record)

        else:
            if loop.status == "running":
                loop.status = "completed"
                loop.stop_reason = "max_iterations_reached"
                loop.completed_at = datetime.now(timezone.utc).isoformat()

    except asyncio.CancelledError:
        if loop.status == "running":
            loop.status = "cancelled"
            loop.completed_at = datetime.now(timezone.utc).isoformat()
    except Exception:
        logger.exception("Self-tuning loop %s failed", loop.loop_id)
        if loop.status == "running":
            loop.status = "failed"
            loop.completed_at = datetime.now(timezone.utc).isoformat()
    finally:
        await _update_optimization_run_record(
            loop.history_run_id,
            status=loop.status,
            best_metrics=_best_loop_metrics(loop),
            error_message=(
                None if loop.status not in {"failed", "cancelled"} else (loop.stop_reason or loop.status)
            ),
            completed_at=_parse_iso_datetime(loop.completed_at),
        )


# ── Bayesian (Optuna) optimization ────────────────────────────────────────────

# In-memory state for running Optuna jobs (one per strategy at a time)
_active_optuna_jobs: dict[str, "OptunaJobState"] = {}


@dataclass
class OptunaJobState:
    job_id: str
    strategy_id: str
    user_id: str
    status: str           # running | completed | cancelled | failed
    n_trials: int
    trials_done: int = 0
    trials: list[dict[str, Any]] = field(default_factory=list)
    best_params: dict[str, Any] = field(default_factory=dict)
    best_metrics: dict[str, Any] = field(default_factory=dict)
    parameter_importances: dict[str, float] = field(default_factory=dict)
    validation_metrics: dict[str, float] = field(default_factory=dict)
    objective_value: float = 0.0
    ai_analysis: str = ""        # Claude's interpretation of the results
    error: str | None = None
    started_at: str = ""
    completed_at: str | None = None
    history_run_id: str | None = None
    task: asyncio.Task | None = field(default=None, repr=False)


def _optuna_job_to_dict(job: OptunaJobState) -> dict:
    return {
        "job_id": job.job_id,
        "strategy_id": job.strategy_id,
        "status": job.status,
        "n_trials": job.n_trials,
        "trials_done": job.trials_done,
        "trials": job.trials,
        "best_params": job.best_params,
        "best_metrics": job.best_metrics,
        "parameter_importances": job.parameter_importances,
        "validation_metrics": job.validation_metrics,
        "objective_value": job.objective_value,
        "ai_analysis": job.ai_analysis,
        "error": job.error,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
    }


class BayesianOptimizeRequest(BaseModel):
    backtest_config: dict[str, Any]   # start_date, end_date, symbols, data_granularity, etc.
    n_trials: int = 30
    objective: str = "sharpe_ratio"   # sharpe_ratio | sortino_ratio | profit_factor
    apply_best: bool = True           # create a new strategy version from the best params
    walk_forward_folds: int = 1       # 1 = full period; >1 splits bars into N sequential folds


@router.post("/bayesian-optimize/{strategy_id}", status_code=status.HTTP_202_ACCEPTED)
async def start_bayesian_optimization(
    strategy_id: uuid.UUID,
    body: BayesianOptimizeRequest,
    user_id: Annotated[str, Depends(get_current_user)],
    db: AsyncSession = Depends(get_db),
) -> dict:
    """
    Start a Bayesian (Optuna TPE) optimization run for a strategy.
    Each trial runs a real backtest with sampled parameters.
    Returns immediately — poll GET /bayesian-optimize/{strategy_id}/status.
    """
    result = await db.execute(
        select(StrategyRow).where(
            StrategyRow.id == strategy_id,
            StrategyRow.user_id == uuid.UUID(user_id),
        )
    )
    strategy_row = result.scalar_one_or_none()
    if strategy_row is None:
        raise HTTPException(status_code=404, detail="Strategy not found")
    _validate_optimization_backtest_config(strategy_row.type, body.backtest_config)

    version_result = await db.execute(
        select(StrategyVersionRow)
        .where(StrategyVersionRow.strategy_id == strategy_id)
        .order_by(StrategyVersionRow.version.desc())
        .limit(1)
    )
    current_version = version_result.scalar_one_or_none()
    if current_version is None:
        raise HTTPException(status_code=404, detail="Strategy version not found")

    existing = _active_optuna_jobs.get(str(strategy_id))
    if existing and existing.status == "running":
        raise HTTPException(
            status_code=409,
            detail="A Bayesian optimization job is already running for this strategy",
        )

    started_at = datetime.now(timezone.utc)
    history_run_id = await _create_optimization_run_record(
        user_id=user_id,
        strategy_id=strategy_id,
        strategy_version_id=current_version.id,
        strategy_version=current_version.version,
        method="bayesian",
        status="running",
        backtest_config=body.backtest_config,
        objective=body.objective,
        n_trials=body.n_trials,
        walk_forward_folds=body.walk_forward_folds,
        apply_best=body.apply_best,
        started_at=started_at,
    )

    job = OptunaJobState(
        job_id=str(uuid.uuid4()),
        strategy_id=str(strategy_id),
        user_id=user_id,
        status="running",
        n_trials=body.n_trials,
        started_at=started_at.isoformat(),
        history_run_id=history_run_id,
    )
    _active_optuna_jobs[str(strategy_id)] = job
    job.task = asyncio.create_task(_run_bayesian_optimization(job, body))

    return _optuna_job_to_dict(job)


@router.get("/optimization-history/{strategy_id}")
async def get_optimization_history(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: AsyncSession = Depends(get_db),
    strategy_version_id: uuid.UUID | None = Query(default=None),
    limit: int = Query(default=12, ge=1, le=50),
) -> list[dict]:
    result = await db.execute(
        select(StrategyRow).where(
            StrategyRow.id == strategy_id,
            StrategyRow.user_id == uuid.UUID(user_id),
        )
    )
    if result.scalar_one_or_none() is None:
        raise HTTPException(status_code=404, detail="Strategy not found")

    stmt = (
        select(OptimizationRunRow)
        .where(
            OptimizationRunRow.strategy_id == strategy_id,
            OptimizationRunRow.user_id == uuid.UUID(user_id),
        )
        .order_by(OptimizationRunRow.created_at.desc())
        .limit(limit)
    )
    if strategy_version_id is not None:
        stmt = stmt.where(
            or_(
                OptimizationRunRow.strategy_version_id == strategy_version_id,
                OptimizationRunRow.resulting_strategy_version_id == strategy_version_id,
            )
        )

    rows = (await db.execute(stmt)).scalars().all()
    return [_optimization_run_to_dict(row) for row in rows]


@router.get("/bayesian-optimize/{strategy_id}/status")
async def get_bayesian_optimization_status(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
) -> dict:
    job = _active_optuna_jobs.get(str(strategy_id))
    if job is None or job.user_id != user_id:
        raise HTTPException(status_code=404, detail="No optimization job found for this strategy")
    return _optuna_job_to_dict(job)


@router.delete("/bayesian-optimize/{strategy_id}")
async def cancel_bayesian_optimization(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
) -> dict:
    job = _active_optuna_jobs.get(str(strategy_id))
    if job is None or job.user_id != user_id:
        raise HTTPException(status_code=404, detail="No optimization job found for this strategy")
    if job.status != "running":
        raise HTTPException(status_code=409, detail=f"Job is not running (status={job.status})")
    if job.task:
        job.task.cancel()
    job.status = "cancelled"
    job.completed_at = datetime.now(timezone.utc).isoformat()
    return _optuna_job_to_dict(job)


@router.post("/bayesian-optimize/{strategy_id}/apply")
async def apply_bayesian_best_params(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
) -> dict:
    """
    Apply the best parameters from the last completed Bayesian optimization run
    as a new strategy version.  Useful when apply_best=false was used at job
    start, or when the user wants a fresh manual apply after reviewing results.
    """
    job = _active_optuna_jobs.get(str(strategy_id))
    if job is None or job.user_id != user_id:
        raise HTTPException(status_code=404, detail="No optimization job found for this strategy")
    if job.status != "completed":
        raise HTTPException(status_code=409, detail=f"Job has not completed (status={job.status})")
    if not job.best_params:
        raise HTTPException(status_code=422, detail="No best parameters to apply")

    async with AsyncSessionFactory() as session:
        ver_result = await session.execute(
            select(StrategyVersionRow)
            .where(StrategyVersionRow.strategy_id == strategy_id)
            .order_by(StrategyVersionRow.version.desc())
            .limit(1)
        )
        current = ver_result.scalar_one_or_none()
        if current is None:
            raise HTTPException(status_code=404, detail="Strategy version not found")

        new_config = copy.deepcopy(current.config)
        for path, value in job.best_params.items():
            _apply_dot_path(new_config, path, value)

        config_hash = hashlib.sha256(
            json.dumps(new_config, sort_keys=True).encode()
        ).hexdigest()
        new_version = StrategyVersionRow(
            id=uuid.uuid4(),
            strategy_id=strategy_id,
            version=current.version + 1,
            config=new_config,
            parameters=current.parameters,
            created_by=uuid.UUID(user_id),
            change_summary=(
                f"Bayesian optimization applied: Sharpe {job.best_metrics.get('sharpe_ratio', 0):.2f}, "
                f"{job.best_metrics.get('total_trades', 0)} trades"
            ),
            config_hash=config_hash,
        )
        session.add(new_version)
        await session.flush()

        strat_result = await session.execute(
            select(StrategyRow).where(StrategyRow.id == strategy_id)
        )
        strat = strat_result.scalar_one_or_none()
        if strat:
            strat.current_version_id = new_version.id
        await session.commit()

    await _update_optimization_run_record(
        job.history_run_id,
        resulting_strategy_version_id=new_version.id,
        resulting_strategy_version=new_version.version,
    )

    logger.info(
        "Manual apply: Bayesian best params → strategy %s version %d",
        strategy_id, new_version.version,
    )
    return {"applied": True, "new_version": new_version.version}


@router.post("/bayesian-optimize/{strategy_id}/parse-analysis")
async def parse_bayesian_analysis(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: AsyncSession = Depends(get_db),
) -> list[dict]:
    """
    Parse the AI analysis text from the last Bayesian run into structured
    AIRecommendationRow records.  Extracts any follow-up parameter/risk changes
    the analysis mentions beyond the best parameters already applied.
    The resulting records appear as pending recommendations for user approval.
    """
    import anthropic

    job = _active_optuna_jobs.get(str(strategy_id))
    if job is None or job.user_id != user_id:
        raise HTTPException(status_code=404, detail="No optimization job found for this strategy")
    if job.status != "completed":
        raise HTTPException(status_code=409, detail=f"Job has not completed (status={job.status})")
    if not job.ai_analysis:
        raise HTTPException(status_code=422, detail="No AI analysis text available")

    # Get current strategy version for context
    ver_result = await db.execute(
        select(StrategyVersionRow)
        .where(StrategyVersionRow.strategy_id == strategy_id)
        .order_by(StrategyVersionRow.version.desc())
        .limit(1)
    )
    current_version = ver_result.scalar_one_or_none()
    current_config = dict(current_version.config) if current_version else {}

    prompt = f"""You previously analyzed a Bayesian optimization run and wrote this analysis:

---
{job.ai_analysis}
---

The best parameters already applied from the optimization are:
{json.dumps(job.best_params, indent=2)}

Extract ONLY the follow-up suggestions from the analysis that are NOT already captured by the best parameters above.
These might include things like: adding a stop-loss, reducing position size, adding a volume filter, etc.

Output a JSON array of parameter or risk rule changes. Each object must match this schema exactly:
{{
  "type": "parameter_adjustment" | "risk_rule_change",
  "title": "short name for the change (5-8 words)",
  "summary": "one sentence describing what to change",
  "reasoning": "one to two sentences explaining why",
  "priority": "high" | "medium" | "low",
  "proposed_changes": [
    {{
      "parameter": "dot.notation.path.in.config",
      "current_value": <current value or null if new>,
      "proposed_value": <specific numeric or string value>,
      "reasoning": "brief reason"
    }}
  ]
}}

Rules:
- Only include changes with specific, actionable values (not vague suggestions like "consider X")
- Do not duplicate the best_params already applied
- If there are no additional actionable changes, output an empty array: []
- Output ONLY the JSON array, no other text"""

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key.get_secret_value())
    try:
        message = client.messages.create(
            model=settings.ai_model_fast,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        raw_text = message.content[0].text.strip()
        # Strip markdown code fences if present
        if raw_text.startswith("```"):
            raw_text = raw_text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        suggestions: list[dict] = json.loads(raw_text)
    except Exception as exc:
        logger.warning("Failed to parse analysis into recommendations: %s", exc)
        return []

    if not suggestions:
        return []

    repo = AIRecommendationRepository(db)
    await repo.expire_pending_for_strategy(strategy_id)

    saved_recs = []
    for s in suggestions[:5]:  # cap at 5
        if not isinstance(s, dict) or not s.get("proposed_changes"):
            continue
        row = AIRecommendationRow(
            id=uuid.uuid4(),
            user_id=uuid.UUID(user_id),
            strategy_id=strategy_id,
            strategy_version=current_version.version if current_version else 1,
            type=s.get("type", "parameter_adjustment"),
            status="pending",
            priority=s.get("priority", "medium"),
            title=s.get("title", "AI follow-up suggestion"),
            summary=s.get("summary", ""),
            reasoning=s.get("reasoning", ""),
            evidence={},
            proposed_changes=s.get("proposed_changes", []),
            risk_assessment={},
            explainability={"source": f"bayesian_analysis:{job.job_id[:8]}"},
        )
        await repo.save(row)
        saved_recs.append(_rec_to_dict(row))

    await db.commit()
    logger.info(
        "Parsed %d recommendations from Bayesian analysis for strategy %s",
        len(saved_recs), strategy_id,
    )
    return saved_recs


async def _run_bayesian_optimization(job: OptunaJobState, body: BayesianOptimizeRequest) -> None:
    resulting_version_id: uuid.UUID | None = None
    resulting_version: int | None = None
    try:
        # Load current strategy config
        async with AsyncSessionFactory() as session:
            ver_result = await session.execute(
                select(StrategyVersionRow)
                .join(StrategyRow, StrategyVersionRow.strategy_id == StrategyRow.id)
                .where(StrategyRow.id == uuid.UUID(job.strategy_id))
                .order_by(StrategyVersionRow.version.desc())
                .limit(1)
            )
            current_version = ver_result.scalar_one_or_none()
            if current_version is None:
                job.status = "failed"
                job.error = "Strategy version not found"
                return

            strat_result = await session.execute(
                select(StrategyRow).where(StrategyRow.id == uuid.UUID(job.strategy_id))
            )
            strategy_row = strat_result.scalar_one_or_none()
            strategy_type = strategy_row.type if strategy_row else "sma_crossover"

        base_config = dict(current_version.config)
        if current_version.parameters:
            base_config["parameters"] = current_version.parameters

        async def _on_trial_complete(trial_num: int, total: int, record: dict) -> None:
            job.trials_done = trial_num
            job.trials = list(job.trials) + [record] if record not in job.trials else job.trials

        from services.optimization.optuna_optimizer import run_optimization
        bt_config_with_folds = {**body.backtest_config, "walk_forward_folds": body.walk_forward_folds}
        result = await run_optimization(
            base_config=base_config,
            backtest_config=bt_config_with_folds,
            strategy_type=strategy_type,
            n_trials=body.n_trials,
            objective=body.objective,
            progress_callback=_on_trial_complete,
        )

        job.trials = result.all_trials
        job.trials_done = result.n_trials
        job.best_params = result.best_params
        job.best_metrics = result.best_metrics
        job.parameter_importances = result.parameter_importances
        job.validation_metrics = result.validation_metrics
        job.objective_value = result.objective_value

        # Ask Claude to interpret the optimization results
        job.ai_analysis = await _analyze_optimization_results(
            strategy_type=strategy_type,
            base_config=base_config,
            result=result,
        )

        # Apply best params as new strategy version if requested
        if body.apply_best and result.best_params:
            async with AsyncSessionFactory() as session:
                ver_result = await session.execute(
                    select(StrategyVersionRow)
                    .where(StrategyVersionRow.strategy_id == uuid.UUID(job.strategy_id))
                    .order_by(StrategyVersionRow.version.desc())
                    .limit(1)
                )
                current = ver_result.scalar_one_or_none()
                if current:
                    new_config = copy.deepcopy(current.config)
                    for path, value in result.best_params.items():
                        _apply_dot_path(new_config, path, value)

                    config_hash = hashlib.sha256(
                        json.dumps(new_config, sort_keys=True).encode()
                    ).hexdigest()
                    new_version = StrategyVersionRow(
                        id=uuid.uuid4(),
                        strategy_id=uuid.UUID(job.strategy_id),
                        version=current.version + 1,
                        config=new_config,
                        parameters=current.parameters,
                        created_by=uuid.UUID(job.user_id),
                        change_summary=(
                            f"Bayesian optimization: Sharpe {result.best_metrics.get('sharpe_ratio', 0):.2f}, "
                            f"{result.best_metrics.get('total_trades', 0)} trades"
                        ),
                        config_hash=config_hash,
                    )
                    session.add(new_version)
                    await session.flush()

                    strat_result = await session.execute(
                        select(StrategyRow).where(StrategyRow.id == uuid.UUID(job.strategy_id))
                    )
                    strat = strat_result.scalar_one_or_none()
                    if strat:
                        strat.current_version_id = new_version.id
                    await session.commit()
                    resulting_version_id = new_version.id
                    resulting_version = new_version.version

                    logger.info(
                        "Bayesian optimization: applied best params to strategy %s → version %d",
                        job.strategy_id, new_version.version,
                    )

        job.status = "completed"
        job.completed_at = datetime.now(timezone.utc).isoformat()

    except asyncio.CancelledError:
        job.status = "cancelled"
        job.completed_at = datetime.now(timezone.utc).isoformat()
    except Exception as exc:
        logger.exception("Bayesian optimization failed for strategy %s", job.strategy_id)
        job.status = "failed"
        job.error = str(exc)
        job.completed_at = datetime.now(timezone.utc).isoformat()
    finally:
        await _update_optimization_run_record(
            job.history_run_id,
            status=job.status,
            best_metrics=job.best_metrics,
            validation_metrics=job.validation_metrics,
            error_message=job.error,
            completed_at=_parse_iso_datetime(job.completed_at),
            resulting_strategy_version_id=resulting_version_id,
            resulting_strategy_version=resulting_version,
        )


async def _analyze_optimization_results(
    strategy_type: str,
    base_config: dict[str, Any],
    result: Any,
) -> str:
    """Ask Claude to interpret what the optimization found and why the best params work."""
    import anthropic

    # Build a concise summary of top 5 trials by objective
    top_trials = sorted(result.all_trials, key=lambda t: t["objective_value"], reverse=True)[:5]

    prompt = f"""You are analyzing the results of a Bayesian hyperparameter optimization run on a {strategy_type} trading strategy.

## Optimization Summary
- Trials run: {result.n_trials}
- Objective: maximize Sharpe ratio
- Best Sharpe achieved: {result.best_metrics.get('sharpe_ratio', 0):.3f}
- Best win rate: {result.best_metrics.get('win_rate', 0):.1%}
- Best total return: {result.best_metrics.get('total_return_pct', 0):.1f}%
- Best max drawdown: {result.best_metrics.get('max_drawdown_pct', 0):.1f}%
- Best trade count: {result.best_metrics.get('total_trades', 0)}

## Best Parameters Found
{json.dumps(result.best_params, indent=2)}

## Parameter Importances (which params moved the needle most)
{json.dumps(result.parameter_importances, indent=2)}

## Top 5 Trials
{json.dumps(top_trials, indent=2)}

In 3-4 concise paragraphs:
1. Explain what the optimizer found — which parameter values work best and why they make sense for this strategy type
2. Highlight which parameters had the highest importance and what that tells us about the strategy's sensitivity
3. Note any risks or caveats (e.g. if the best Sharpe is still low, if trades are too few, if drawdown is high)
4. Suggest any follow-up refinements a trader should consider

Be specific and cite the numbers. Do not use generic advice."""

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key.get_secret_value())
    try:
        message = client.messages.create(
            model=settings.ai_model_fast,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text
    except Exception as exc:
        logger.warning("Claude analysis of optimization results failed: %s", exc)
        return ""
