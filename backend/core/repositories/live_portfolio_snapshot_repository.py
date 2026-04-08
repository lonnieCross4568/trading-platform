"""Portfolio snapshot persistence helpers for live sessions."""
from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.orm_models import LivePortfolioSnapshotRow
from core.repositories.base import BaseRepository


class LivePortfolioSnapshotRepository(BaseRepository[LivePortfolioSnapshotRow]):
    model = LivePortfolioSnapshotRow

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def get_latest_for_session(self, session_id: UUID) -> LivePortfolioSnapshotRow | None:
        result = await self._session.execute(
            select(LivePortfolioSnapshotRow)
            .where(LivePortfolioSnapshotRow.session_id == session_id)
            .order_by(LivePortfolioSnapshotRow.snapshot_at.desc(), LivePortfolioSnapshotRow.id.desc())
        )
        return result.scalars().first()

    async def list_for_session(
        self,
        *,
        session_id: UUID,
        limit: int = 288,
    ) -> list[LivePortfolioSnapshotRow]:
        result = await self._session.execute(
            select(LivePortfolioSnapshotRow)
            .where(LivePortfolioSnapshotRow.session_id == session_id)
            .order_by(LivePortfolioSnapshotRow.snapshot_at.desc(), LivePortfolioSnapshotRow.id.desc())
            .limit(limit)
        )
        return list(result.scalars().all())
