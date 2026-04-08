"""Fill persistence helpers for live-session order updates."""
from __future__ import annotations

from decimal import Decimal
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.orm_models import LiveFillRow
from core.repositories.base import BaseRepository


class LiveFillRepository(BaseRepository[LiveFillRow]):
    model = LiveFillRow

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def list_for_session(
        self,
        *,
        session_id: UUID,
        limit: int = 200,
    ) -> list[LiveFillRow]:
        result = await self._session.execute(
            select(LiveFillRow)
            .where(LiveFillRow.session_id == session_id)
            .order_by(LiveFillRow.filled_at.desc(), LiveFillRow.observed_at.desc(), LiveFillRow.id.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_by_cumulative_quantity(
        self,
        *,
        order_id: UUID,
        cumulative_quantity: Decimal,
    ) -> LiveFillRow | None:
        result = await self._session.execute(
            select(LiveFillRow).where(
                LiveFillRow.order_id == order_id,
                LiveFillRow.cumulative_quantity == cumulative_quantity,
            )
        )
        return result.scalar_one_or_none()
