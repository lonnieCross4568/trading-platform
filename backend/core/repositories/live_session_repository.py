"""Live-session persistence helpers."""
from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from core.orm_models import LiveSessionRow
from core.repositories.base import BaseRepository

_OPEN_SESSION_STATUSES = ("starting", "active", "paused", "stopping", "error")


class LiveSessionRepository(BaseRepository[LiveSessionRow]):
    model = LiveSessionRow

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def list_for_user(self, user_id: UUID) -> list[LiveSessionRow]:
        result = await self._session.execute(
            select(LiveSessionRow)
            .options(
                selectinload(LiveSessionRow.broker_connection),
                selectinload(LiveSessionRow.orders),
            )
            .where(LiveSessionRow.user_id == user_id)
            .order_by(
                LiveSessionRow.started_at.desc().nullslast(),
                LiveSessionRow.id.desc(),
            )
        )
        return list(result.scalars().all())

    async def get_for_user(
        self,
        session_id: UUID,
        user_id: UUID,
    ) -> LiveSessionRow | None:
        result = await self._session.execute(
            select(LiveSessionRow)
            .options(
                selectinload(LiveSessionRow.broker_connection),
                selectinload(LiveSessionRow.orders),
            )
            .where(
                LiveSessionRow.id == session_id,
                LiveSessionRow.user_id == user_id,
            )
        )
        return result.scalar_one_or_none()

    async def get_open_for_strategy(
        self,
        *,
        user_id: UUID,
        strategy_id: UUID,
        broker_connection_id: UUID,
    ) -> LiveSessionRow | None:
        result = await self._session.execute(
            select(LiveSessionRow)
            .where(
                LiveSessionRow.user_id == user_id,
                LiveSessionRow.strategy_id == strategy_id,
                LiveSessionRow.broker_connection_id == broker_connection_id,
                LiveSessionRow.status.in_(_OPEN_SESSION_STATUSES),
            )
            .order_by(LiveSessionRow.started_at.desc().nullslast())
        )
        return result.scalars().first()

    async def get_latest_for_strategy(
        self,
        *,
        user_id: UUID,
        strategy_id: UUID,
    ) -> LiveSessionRow | None:
        result = await self._session.execute(
            select(LiveSessionRow)
            .options(
                selectinload(LiveSessionRow.broker_connection),
                selectinload(LiveSessionRow.orders),
            )
            .where(
                LiveSessionRow.user_id == user_id,
                LiveSessionRow.strategy_id == strategy_id,
            )
            .order_by(
                LiveSessionRow.started_at.desc().nullslast(),
                LiveSessionRow.id.desc(),
            )
        )
        return result.scalars().first()
