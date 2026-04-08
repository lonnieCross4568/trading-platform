"""Autonomous live-session runtime worker for paper/live session upkeep."""
from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from core.audit import make_audit_entry, persist_audit_entry
from core.config import get_settings
from core.db import AsyncSessionFactory
from core.models.enums import SessionMode, SessionStatus
from core.orm_models import LiveSessionRow
from core.repositories.live_portfolio_snapshot_repository import LivePortfolioSnapshotRepository
from core.repositories.live_session_repository import LiveSessionRepository
from core.repositories.strategy_repository import StrategyRepository
from .live_alerts import (
    alert_broker_runtime_degraded,
    alert_guardrail_blocked_rebalance,
    alert_rebalance_plan_staged,
    alert_session_auto_paused,
)
from .runtime_persistence import persist_portfolio_snapshot
from .routers import live as live_router

logger = logging.getLogger(__name__)
settings = get_settings()


class LiveRuntimeWorker:
    """Timer-driven upkeep for active paper/live sessions."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession] = AsyncSessionFactory,
        poll_interval_seconds: float | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._poll_interval_seconds = (
            float(poll_interval_seconds)
            if poll_interval_seconds is not None
            else float(settings.live_runtime_poll_interval_seconds)
        )
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._last_tick_started_at: datetime | None = None
        self._last_tick_completed_at: datetime | None = None
        self._last_error: str | None = None
        self._last_processed_sessions = 0
        self._last_error_count = 0

    async def start(self) -> None:
        if not settings.live_runtime_worker_enabled:
            logger.info("Live runtime worker disabled by configuration")
            return
        if self._task is not None and not self._task.done():
            return
        self._running = True
        self._task = asyncio.create_task(
            self._run_loop(),
            name="gateway-live-runtime-worker",
        )
        logger.info(
            "Live runtime worker started with poll interval %.1fs",
            self._poll_interval_seconds,
        )

    async def stop(self) -> None:
        self._running = False
        if self._task is None:
            return
        self._task.cancel()
        with suppress(asyncio.CancelledError):
            await self._task
        self._task = None
        logger.info("Live runtime worker stopped")

    def snapshot(self) -> dict[str, Any]:
        status = "disabled" if not settings.live_runtime_worker_enabled else (
            "running" if self._task is not None and not self._task.done() else "idle"
        )
        return {
            "status": status,
            "poll_interval_seconds": self._poll_interval_seconds,
            "last_tick_started_at": self._last_tick_started_at.isoformat() if self._last_tick_started_at else None,
            "last_tick_completed_at": self._last_tick_completed_at.isoformat() if self._last_tick_completed_at else None,
            "last_processed_sessions": self._last_processed_sessions,
            "last_error_count": self._last_error_count,
            "last_error": self._last_error,
        }

    async def run_once(self) -> None:
        self._last_tick_started_at = datetime.now(timezone.utc)
        self._last_error = None
        session_refs = await self._list_active_session_refs()
        self._last_processed_sessions = len(session_refs)
        error_count = 0

        for session_id, user_id in session_refs:
            try:
                await self._process_session_ref(session_id=session_id, user_id=user_id)
            except Exception as exc:  # pragma: no cover - defensive logging path
                error_count += 1
                self._last_error = str(exc)
                logger.exception(
                    "Live runtime worker failed while processing session %s",
                    session_id,
                )

        self._last_error_count = error_count
        self._last_tick_completed_at = datetime.now(timezone.utc)

    async def _run_loop(self) -> None:
        try:
            while self._running:
                await self.run_once()
                await asyncio.sleep(self._poll_interval_seconds)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pragma: no cover - catastrophic worker failure
            self._last_error = str(exc)
            logger.exception("Live runtime worker crashed")

    async def _list_active_session_refs(self) -> list[tuple[UUID, UUID]]:
        async with self._session_factory() as db:
            result = await db.execute(
                select(LiveSessionRow.id, LiveSessionRow.user_id)
                .where(LiveSessionRow.status.in_(tuple(live_router._SESSION_STATUSES_WITH_BROKER_RUNTIME)))
                .order_by(LiveSessionRow.started_at.asc().nullslast(), LiveSessionRow.id.asc())
            )
            return [
                (session_id, user_id)
                for session_id, user_id in result.all()
            ]

    async def _process_session_ref(self, *, session_id: UUID, user_id: UUID) -> None:
        async with self._session_factory() as db:
            session_repo = LiveSessionRepository(db)
            strategy_repo = StrategyRepository(db)
            snapshot_repo = LivePortfolioSnapshotRepository(db)

            session_row = await session_repo.get_for_user(session_id, user_id)
            if session_row is None:
                return
            if session_row.status not in live_router._SESSION_STATUSES_WITH_BROKER_RUNTIME:
                return

            strategy_row = await strategy_repo.get_for_user(session_row.strategy_id, user_id)
            if strategy_row is None:
                await db.commit()
                return

            running_version_id = session_row.strategy_version_id or strategy_row.current_version_id
            running_version = (
                await strategy_repo.get_version(running_version_id)
                if running_version_id is not None
                else None
            )

            await live_router._sync_session_orders_from_broker(
                db=db,
                user_id=user_id,
                session_row=session_row,
            )
            account_snapshot, positions, broker_error = live_router._fetch_broker_runtime_snapshot(session_row)
            if broker_error:
                await alert_broker_runtime_degraded(
                    strategy_row=strategy_row,
                    session_row=session_row,
                    broker_error=broker_error,
                )

            open_orders = [
                live_router._order_to_dict(order_row)
                for order_row in list(getattr(session_row, "orders", []) or [])
                if getattr(order_row, "status", None) in live_router._OPEN_ORDER_STATUSES
            ]
            configured_symbols = live_router._extract_strategy_symbols(
                running_version.config if running_version is not None else None
            )
            runtime_metrics = live_router._runtime_metrics(
                configured_symbols=configured_symbols,
                positions=positions,
                open_orders=open_orders,
                account=account_snapshot,
            )

            await persist_portfolio_snapshot(
                db=db,
                user_id=user_id,
                session_row=session_row,
                account_snapshot=account_snapshot,
                positions=positions,
                runtime_metrics=runtime_metrics,
                open_orders=open_orders,
            )

            if strategy_row.type == "momentum" and running_version is not None:
                guardrail_row = await live_router._get_or_create_guardrail_row(
                    db=db,
                    user_id=user_id,
                    strategy_id=strategy_row.id,
                )
                snapshots = await snapshot_repo.list_for_session(
                    session_id=session_row.id,
                    limit=500,
                )
                plan_repo = live_router.LiveRebalancePlanRepository(db)
                latest_plan = await plan_repo.get_latest_for_strategy(
                    strategy_id=strategy_row.id,
                    user_id=user_id,
                    include_terminal=True,
                )
                if (
                    latest_plan is not None
                    and latest_plan.status == "queued_for_open"
                    and live_router._is_regular_us_equity_session_open()
                ):
                    try:
                        await live_router.approve_rebalance_plan(
                            latest_plan.id,
                            str(user_id),
                            db,
                        )
                    except Exception:
                        logger.exception(
                            "Live runtime worker could not release queued rebalance plan %s",
                            latest_plan.id,
                        )
                    await db.commit()
                    return

                preview = await live_router._build_momentum_rebalance_preview(
                    strategy_version=running_version,
                    current_version_id=running_version.id,
                    account_snapshot=account_snapshot,
                    positions=positions,
                )
                preview["strategy_id"] = str(strategy_row.id)
                preview["session_id"] = str(session_row.id)
                preview["broker_error"] = broker_error
                preview["strategy_type"] = strategy_row.type
                preview["paper_session_active"] = (
                    session_row.mode == SessionMode.PAPER.value
                    and session_row.status == SessionStatus.ACTIVE.value
                )
                preview["has_open_orders"] = len(open_orders) > 0
                risk_state = live_router._evaluate_guardrail_state(
                    guardrails=guardrail_row,
                    snapshots=snapshots,
                    account_snapshot=account_snapshot,
                    broker_error=broker_error,
                    open_order_count=len(open_orders),
                )

                hard_breach = (
                    risk_state["kill_switch_active"]
                    or risk_state["catastrophe_breached"]
                    or risk_state["drawdown_breached"]
                )
                if (
                    hard_breach
                    and risk_state["auto_pause_on_breach"]
                    and session_row.status == SessionStatus.ACTIVE.value
                ):
                    session_row.status = SessionStatus.PAUSED.value
                    await persist_audit_entry(
                        db,
                        make_audit_entry(
                            user_id=user_id,
                            entity_type="live_session",
                            entity_id=str(session_row.id),
                            action="auto_paused",
                            new_value={
                                "strategy_id": str(strategy_row.id),
                                "strategy_name": getattr(strategy_row, "name", None),
                                "blocking_reasons": risk_state["blocking_reasons"],
                                "current_drawdown_pct": risk_state["current_drawdown_pct"],
                                "current_loss_pct": risk_state["current_loss_pct"],
                            },
                            service="gateway",
                        ),
                    )
                    await alert_session_auto_paused(
                        strategy_row=strategy_row,
                        session_row=session_row,
                        blocking_reasons=list(risk_state["blocking_reasons"]),
                        current_drawdown_pct=float(risk_state["current_drawdown_pct"]),
                        current_loss_pct=float(risk_state["current_loss_pct"]),
                    )
                    preview["paper_session_active"] = False

                if (
                    list(preview.get("suggested_orders") or [])
                    and risk_state["approval_blocked"]
                    and any(
                        reason in {"manual_kill_switch", "broker_error", "catastrophe_stop", "max_drawdown"}
                        for reason in list(risk_state["blocking_reasons"])
                    )
                ):
                    await alert_guardrail_blocked_rebalance(
                        strategy_row=strategy_row,
                        session_row=session_row,
                        blocking_reasons=list(risk_state["blocking_reasons"]),
                        rebalance_month=preview.get("rebalance_month"),
                        source="runtime_worker",
                    )

                plan_row, auto_stage_status, _ = await live_router._maybe_auto_stage_rebalance_plan(
                    db=db,
                    uid=user_id,
                    strategy_row=strategy_row,
                    current_version=running_version,
                    session_row=session_row,
                    guardrail_row=guardrail_row,
                    account_snapshot=account_snapshot,
                    positions=positions,
                    broker_error=broker_error,
                    open_order_count=len(open_orders),
                    snapshots=snapshots,
                    preview=preview,
                )
                if auto_stage_status == "staged" and plan_row is not None:
                    await alert_rebalance_plan_staged(
                        strategy_row=strategy_row,
                        session_row=session_row,
                        plan_row=plan_row,
                        auto_staged=True,
                    )
                if (
                    plan_row is not None
                    and plan_row.status == "staged"
                    and guardrail_row is not None
                    and not getattr(guardrail_row, "require_rebalance_confirmation", True)
                ):
                    try:
                        await live_router.approve_rebalance_plan(
                            plan_row.id,
                            str(user_id),
                            db,
                        )
                    except Exception:
                        logger.exception(
                            "Live runtime worker could not auto-approve rebalance plan %s",
                            plan_row.id,
                        )

            await db.commit()
