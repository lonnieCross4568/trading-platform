"""Broker connection persistence helpers."""
from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.orm_models import BrokerConnectionRow
from core.repositories.base import BaseRepository


class BrokerConnectionRepository(BaseRepository[BrokerConnectionRow]):
    model = BrokerConnectionRow

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def get_for_user(
        self,
        connection_id: UUID,
        user_id: UUID,
    ) -> BrokerConnectionRow | None:
        result = await self._session.execute(
            select(BrokerConnectionRow).where(
                BrokerConnectionRow.id == connection_id,
                BrokerConnectionRow.user_id == user_id,
            )
        )
        return result.scalar_one_or_none()

    async def list_for_user(self, user_id: UUID) -> list[BrokerConnectionRow]:
        result = await self._session.execute(
            select(BrokerConnectionRow)
            .where(BrokerConnectionRow.user_id == user_id)
            .order_by(BrokerConnectionRow.created_at.desc())
        )
        return list(result.scalars().all())
