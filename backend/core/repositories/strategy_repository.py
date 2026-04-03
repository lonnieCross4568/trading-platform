"""Strategy + StrategyVersion persistence."""
from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.orm_models import StrategyRow, StrategyVersionRow
from core.repositories.base import BaseRepository


class StrategyRepository(BaseRepository[StrategyRow]):
    model = StrategyRow

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def list_for_user(self, user_id: UUID) -> list[StrategyRow]:
        result = await self._session.execute(
            select(StrategyRow).where(StrategyRow.user_id == user_id)
        )
        return list(result.scalars().all())

    async def get_for_user(self, strategy_id: UUID, user_id: UUID) -> StrategyRow | None:
        """Fetch a strategy only if it belongs to user_id — prevents privilege escalation."""
        result = await self._session.execute(
            select(StrategyRow).where(
                StrategyRow.id == strategy_id,
                StrategyRow.user_id == user_id,
            )
        )
        return result.scalar_one_or_none()

    async def add_version(self, version: StrategyVersionRow) -> StrategyVersionRow:
        self._session.add(version)
        await self._session.flush()
        return version

    async def list_versions(self, strategy_id: UUID) -> list[StrategyVersionRow]:
        result = await self._session.execute(
            select(StrategyVersionRow)
            .where(StrategyVersionRow.strategy_id == strategy_id)
            .order_by(StrategyVersionRow.version)
        )
        return list(result.scalars().all())

    async def get_version(self, version_id: UUID) -> StrategyVersionRow | None:
        result = await self._session.execute(
            select(StrategyVersionRow).where(StrategyVersionRow.id == version_id)
        )
        return result.scalar_one_or_none()

    async def get_next_version_number(self, strategy_id: UUID) -> int:
        versions = await self.list_versions(strategy_id)
        return (max((v.version for v in versions), default=0)) + 1
