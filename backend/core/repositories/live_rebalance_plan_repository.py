"""Persistence helpers for staged live rebalance plans."""
from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from core.orm_models import LiveRebalancePlanItemRow, LiveRebalancePlanRow, LiveSessionRow
from core.repositories.base import BaseRepository


class LiveRebalancePlanRepository(BaseRepository[LiveRebalancePlanRow]):
    model = LiveRebalancePlanRow

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def get_for_user(
        self,
        *,
        plan_id: UUID,
        user_id: UUID,
    ) -> LiveRebalancePlanRow | None:
        result = await self._session.execute(
            select(LiveRebalancePlanRow)
            .options(
                selectinload(LiveRebalancePlanRow.items).selectinload(LiveRebalancePlanItemRow.submitted_order),
                selectinload(LiveRebalancePlanRow.session).selectinload(LiveSessionRow.broker_connection),
            )
            .where(
                LiveRebalancePlanRow.id == plan_id,
                LiveRebalancePlanRow.user_id == user_id,
            )
        )
        return result.scalar_one_or_none()

    async def get_latest_for_strategy(
        self,
        *,
        strategy_id: UUID,
        user_id: UUID,
        include_terminal: bool = False,
    ) -> LiveRebalancePlanRow | None:
        stmt = (
            select(LiveRebalancePlanRow)
            .options(
                selectinload(LiveRebalancePlanRow.items).selectinload(LiveRebalancePlanItemRow.submitted_order),
                selectinload(LiveRebalancePlanRow.session).selectinload(LiveSessionRow.broker_connection),
            )
            .where(
                LiveRebalancePlanRow.strategy_id == strategy_id,
                LiveRebalancePlanRow.user_id == user_id,
            )
            .order_by(LiveRebalancePlanRow.staged_at.desc(), LiveRebalancePlanRow.id.desc())
        )
        if not include_terminal:
            stmt = stmt.where(LiveRebalancePlanRow.status != "superseded")
        result = await self._session.execute(stmt)
        return result.scalars().first()

    async def list_pending_for_session(
        self,
        *,
        session_id: UUID,
    ) -> list[LiveRebalancePlanRow]:
        result = await self._session.execute(
            select(LiveRebalancePlanRow)
            .where(
                LiveRebalancePlanRow.session_id == session_id,
                LiveRebalancePlanRow.status.in_(("staged", "approval_failed", "queued_for_open")),
            )
            .order_by(LiveRebalancePlanRow.staged_at.desc(), LiveRebalancePlanRow.id.desc())
        )
        return list(result.scalars().all())

    async def list_recent_for_strategy(
        self,
        *,
        strategy_id: UUID,
        user_id: UUID,
        limit: int = 12,
    ) -> list[LiveRebalancePlanRow]:
        result = await self._session.execute(
            select(LiveRebalancePlanRow)
            .where(
                LiveRebalancePlanRow.strategy_id == strategy_id,
                LiveRebalancePlanRow.user_id == user_id,
            )
            .order_by(LiveRebalancePlanRow.staged_at.desc(), LiveRebalancePlanRow.id.desc())
            .limit(limit)
        )
        return list(result.scalars().all())
