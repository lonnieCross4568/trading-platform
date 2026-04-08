"""Backtest job submission and results endpoints."""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from core.audit import persist_audit_entries, to_jsonable
from core.config import get_settings
from core.db import AsyncSessionFactory, get_db
from core.models.entities import BacktestConfig, BacktestJob, BacktestStatus
from core.models.enums import OrderSide
from core.orm_models import BacktestJobRow, BacktestResultRow
from core.repositories.backtest_repository import BacktestRepository
from core.repositories.strategy_repository import StrategyRepository
from services.strategy.loader import load_strategy_from_db
from ..middleware.auth import get_current_user

router = APIRouter()
logger = logging.getLogger(__name__)
settings = get_settings()


# ── Serialisation helpers ──────────────────────────────────────────────────────

def _job_to_dict(row: BacktestJobRow) -> dict:
    return {
        "id": str(row.id),
        "strategy_id": str(row.strategy_id),
        "strategy_version_id": str(row.strategy_version_id),
        "config": row.config,
        "status": row.status,
        "progress_percent": row.progress_percent,
        "error_message": row.error_message,
        "created_at": row.created_at.isoformat(),
        "started_at": row.started_at.isoformat() if row.started_at else None,
        "completed_at": row.completed_at.isoformat() if row.completed_at else None,
    }


def _result_to_dict(row: BacktestResultRow, job: BacktestJobRow) -> dict:
    return {
        "id": str(row.id),
        "job_id": str(row.job_id),
        "strategy_id": str(row.strategy_id),
        "strategy_version": row.strategy_version,
        "config": job.config,
        "metrics": row.metrics,
        "equity_curve": row.equity_curve,
        "per_symbol_metrics": row.per_symbol_metrics,
        "monthly_returns": row.monthly_returns,
        "risk_warnings": row.risk_warnings,
        "created_at": row.created_at.isoformat(),
    }


def _sanitize_backtest_payload(value):
    return to_jsonable(value)


def _opposite_side_value(side: str | None) -> str | None:
    if side == OrderSide.BUY.value:
        return OrderSide.SELL.value
    if side == OrderSide.SELL.value:
        return OrderSide.BUY.value
    return side


def _normalize_trade_record_dict(raw: dict) -> dict:
    trade = dict(raw)
    side = str(trade.get("side", "")).lower() or None
    exit_side_raw = trade.get("exit_side")
    exit_side = str(exit_side_raw).lower() if exit_side_raw is not None else None

    if exit_side in {OrderSide.BUY.value, OrderSide.SELL.value}:
        if side not in {OrderSide.BUY.value, OrderSide.SELL.value}:
            trade["side"] = _opposite_side_value(exit_side)
        else:
            trade["side"] = side
        trade["exit_side"] = exit_side
        return trade

    if side in {OrderSide.BUY.value, OrderSide.SELL.value}:
        # Legacy payloads stored the close fill action in `side`.
        trade["exit_side"] = side
        trade["side"] = _opposite_side_value(side)
    trade.setdefault("entry_signal_quality", None)
    trade.setdefault("exit_timing_quality", None)
    trade.setdefault("slippage_drag_bps", 0.0)
    trade.setdefault("regime_at_entry", None)
    return trade


def _trade_record_to_dict(trade) -> dict:
    exit_side = trade.exit_side
    if exit_side is None:
        exit_side = (
            OrderSide.SELL
            if trade.side == OrderSide.BUY
            else OrderSide.BUY
        )
    return {
        "trade_id": trade.trade_id,
        "symbol": trade.symbol,
        "entry_time": trade.entry_time.isoformat(),
        "exit_time": trade.exit_time.isoformat() if trade.exit_time else None,
        "side": trade.side.value,
        "exit_side": exit_side.value,
        "quantity": float(trade.quantity),
        "entry_price": float(trade.entry_price),
        "exit_price": float(trade.exit_price) if trade.exit_price else None,
        "gross_pnl": float(trade.gross_pnl),
        "commission": float(trade.commission),
        "net_pnl": float(trade.net_pnl),
        "hold_duration_minutes": trade.hold_duration_minutes,
        "exit_reason": trade.exit_reason,
        "entry_signal_quality": trade.entry_signal_quality,
        "exit_timing_quality": trade.exit_timing_quality,
        "slippage_drag_bps": trade.slippage_drag_bps,
        "regime_at_entry": trade.regime_at_entry,
    }


def _try_enqueue_backtest_job(job_id_str: str, user_id_str: str) -> str | None:
    if not settings.backtest_task_queue_enabled:
        return None

    try:
        from services.backtest.task_queue import enqueue_backtest_job

        return enqueue_backtest_job(job_id_str, user_id_str)
    except Exception:
        logger.exception(
            "Failed to enqueue backtest %s on Celery queue. Falling back to "
            "FastAPI background task execution.",
            job_id_str,
        )
        return None


def _schedule_backtest_job(
    background_tasks: BackgroundTasks,
    job_id_str: str,
    user_id_str: str,
) -> dict[str, str | None]:
    task_id = _try_enqueue_backtest_job(job_id_str, user_id_str)
    if task_id is not None:
        return {
            "dispatch_mode": "celery",
            "worker_task_id": task_id,
        }

    background_tasks.add_task(_run_backtest_bg, job_id_str, user_id_str)
    return {
        "dispatch_mode": "fastapi_background",
        "worker_task_id": None,
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def submit_backtest(
    config: BacktestConfig,
    background_tasks: BackgroundTasks,
    user_id: Annotated[str, Depends(get_current_user)],
    db: AsyncSession = Depends(get_db),
) -> dict:
    """
    Submit a backtest job. Returns job_id immediately — poll GET /backtests/{id}.
    """
    repo = BacktestRepository(db)
    strat_repo = StrategyRepository(db)

    # Verify strategy version belongs to user
    from sqlalchemy import select
    from core.orm_models import StrategyVersionRow, StrategyRow
    result = await db.execute(
        select(StrategyVersionRow, StrategyRow)
        .join(StrategyRow, StrategyVersionRow.strategy_id == StrategyRow.id)
        .where(
            StrategyVersionRow.id == config.strategy_version_id,
            StrategyRow.user_id == uuid.UUID(user_id),
        )
    )
    row = result.one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Strategy version not found")
    version_row, strategy_row = row

    # Create the job row
    job_row = BacktestJobRow(
        id=uuid.uuid4(),
        user_id=uuid.UUID(user_id),
        strategy_id=strategy_row.id,
        strategy_version_id=config.strategy_version_id,
        config=config.model_dump(mode="json"),
        status="queued",
    )
    await repo.add(job_row)
    await db.commit()

    dispatch = _schedule_backtest_job(
        background_tasks,
        str(job_row.id),
        user_id,
    )

    return {
        "job_id": str(job_row.id),
        "status": "queued",
        "message": "Backtest queued. Poll /api/v1/backtests/{job_id} for status.",
        "dispatch_mode": dispatch["dispatch_mode"],
        "worker_task_id": dispatch["worker_task_id"],
    }


@router.get("")
async def list_backtests(
    user_id: Annotated[str, Depends(get_current_user)],
    strategy_id: uuid.UUID | None = None,
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
) -> list[dict]:
    repo = BacktestRepository(db)
    jobs = await repo.list_for_user(
        user_id=uuid.UUID(user_id),
        strategy_id=strategy_id,
        status=status_filter,
        limit=limit,
        offset=offset,
    )
    return [_job_to_dict(j) for j in jobs]


@router.get("/{job_id}")
async def get_backtest_status(
    job_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: AsyncSession = Depends(get_db),
) -> dict:
    repo = BacktestRepository(db)
    job = await repo.get_for_user(job_id, uuid.UUID(user_id))
    if job is None:
        raise HTTPException(status_code=404, detail="Backtest job not found")
    return _job_to_dict(job)


@router.get("/{job_id}/results")
async def get_backtest_results(
    job_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: AsyncSession = Depends(get_db),
) -> dict:
    repo = BacktestRepository(db)
    job = await repo.get_for_user(job_id, uuid.UUID(user_id))
    if job is None:
        raise HTTPException(status_code=404, detail="Backtest job not found")
    if job.status != "completed":
        raise HTTPException(
            status_code=409,
            detail=f"Backtest is not complete (status={job.status})",
        )
    result_row = await repo.get_result(job_id)
    if result_row is None:
        raise HTTPException(status_code=404, detail="Backtest results not found")
    return _result_to_dict(result_row, job)


@router.get("/{job_id}/trades")
async def get_backtest_trades(
    job_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    symbol: str | None = None,
    db: AsyncSession = Depends(get_db),
) -> dict:
    repo = BacktestRepository(db)
    job = await repo.get_for_user(job_id, uuid.UUID(user_id))
    if job is None:
        raise HTTPException(status_code=404, detail="Backtest job not found")
    result_row = await repo.get_result(job_id)
    if result_row is None:
        return {"trades": [], "total": 0, "limit": limit, "offset": offset}

    trades: list[dict] = [
        _normalize_trade_record_dict(trade)
        for trade in (result_row.trade_records or [])
    ]
    if symbol:
        trades = [t for t in trades if t.get("symbol") == symbol]
    total = len(trades)
    page = trades[offset: offset + limit]
    return {"trades": page, "total": total, "limit": limit, "offset": offset}


@router.post("/{job_id}/cancel")
async def cancel_backtest(
    job_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: AsyncSession = Depends(get_db),
) -> dict:
    repo = BacktestRepository(db)
    job = await repo.get_for_user(job_id, uuid.UUID(user_id))
    if job is None:
        raise HTTPException(status_code=404, detail="Backtest job not found")
    if job.status not in ("queued", "running"):
        raise HTTPException(
            status_code=409,
            detail=f"Cannot cancel a job with status '{job.status}'",
        )
    await repo.update_status(job_id, "cancelled")
    await db.commit()
    return {"job_id": str(job_id), "status": "cancelled"}


# ── Background runner ─────────────────────────────────────────────────────────

async def _run_backtest_bg(job_id_str: str, user_id_str: str) -> None:
    """
    Runs the backtest engine in the background.
    Opens its own DB session (FastAPI background tasks run after response is sent).
    """
    job_id = uuid.UUID(job_id_str)

    async with AsyncSessionFactory() as session:
        repo = BacktestRepository(session)
        try:
            await repo.update_status(job_id, "running")
            await session.commit()

            # Load strategy and config from DB
            job_row = await session.get(BacktestJobRow, job_id)
            if job_row is None:
                return

            from core.models.entities import BacktestConfig
            config = BacktestConfig.model_validate(job_row.config)

            strategy = await load_strategy_from_db(job_row.strategy_version_id, session)

            from core.models.entities import BacktestJob
            job = BacktestJob(
                id=job_row.id,
                user_id=job_row.user_id,
                strategy_id=job_row.strategy_id,
                strategy_version_id=job_row.strategy_version_id,
                config=config,
                status=BacktestStatus.RUNNING,
            )

            from services.backtest.engine import BacktestEngine
            engine = BacktestEngine(
                strategy=strategy,
                config=config,
            )
            result = await engine.run(job)

            # Persist result — deduplicate by timestamp (keep last value per ts)
            _eq_map: dict[str, float] = {}
            for ts, eq in engine.portfolio.equity_history:
                _eq_map[ts.isoformat()] = float(eq)
            equity_curve = [{"t": t, "v": v} for t, v in sorted(_eq_map.items())]
            trade_records = [
                _trade_record_to_dict(t)
                for t in engine.portfolio.closed_trades
            ]

            # Fetch strategy version number
            from core.orm_models import StrategyVersionRow
            version_row = await session.get(StrategyVersionRow, job_row.strategy_version_id)
            strategy_version = version_row.version if version_row else 0

            result_row = BacktestResultRow(
                id=uuid.uuid4(),
                job_id=job_id,
                strategy_id=job_row.strategy_id,
                strategy_version=strategy_version,
                metrics=_sanitize_backtest_payload(
                    result.metrics.model_dump(mode="json")
                ),
                equity_curve=_sanitize_backtest_payload(equity_curve),
                trade_records=_sanitize_backtest_payload(trade_records),
                per_symbol_metrics=_sanitize_backtest_payload(
                    result.per_symbol_metrics
                ),
                monthly_returns=_sanitize_backtest_payload(result.monthly_returns),
                risk_warnings=_sanitize_backtest_payload(result.risk_warnings),
            )
            await repo.save_result(result_row)
            await persist_audit_entries(session, engine.audit_log)
            await repo.update_status(job_id, "completed", progress_percent=100.0)
            await session.commit()
            logger.info("Backtest %s completed successfully", job_id)

        except Exception as exc:
            logger.exception("Backtest %s failed", job_id)
            try:
                await session.rollback()
                async with AsyncSessionFactory() as err_session:
                    err_repo = BacktestRepository(err_session)
                    await err_repo.update_status(
                        job_id, "failed", error_message=str(exc)
                    )
                    await err_session.commit()
            except Exception:
                logger.exception("Failed to persist error status for job %s", job_id)


@router.post("/optimizations", status_code=status.HTTP_202_ACCEPTED)
async def submit_optimization(
    param_grid: dict,
    user_id: Annotated[str, Depends(get_current_user)],
    strategy_id: uuid.UUID = Query(...),
    method: str = Query(default="grid"),
    objective: str = Query(default="sharpe_ratio"),
) -> dict:
    """Submit a parameter optimization job."""
    return {
        "optimization_id": str(uuid.uuid4()),
        "strategy_id": str(strategy_id),
        "status": "queued",
        "method": method,
        "objective": objective,
    }


# ── AI analysis trigger ───────────────────────────────────────────────────────
