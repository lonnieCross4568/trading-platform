"""AIRecommendation persistence."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.orm_models import AIRecommendationRow
from core.repositories.base import BaseRepository


class AIRecommendationRepository(BaseRepository[AIRecommendationRow]):
    model = AIRecommendationRow

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def expire_pending_for_strategy(self, strategy_id: uuid.UUID) -> None:
        """Mark all pending recommendations for a strategy as superseded before saving a new one."""
        from sqlalchemy import update
        await self._session.execute(
            update(AIRecommendationRow)
            .where(
                AIRecommendationRow.strategy_id == strategy_id,
                AIRecommendationRow.status == "pending",
            )
            .values(status="superseded")
        )

    async def save(self, row: AIRecommendationRow) -> AIRecommendationRow:
        self._session.add(row)
        await self._session.flush()
        return row

    async def list_for_user(
        self,
        user_id: uuid.UUID,
        strategy_id: uuid.UUID | None = None,
        status: str | None = None,
        limit: int = 20,
    ) -> list[AIRecommendationRow]:
        q = (
            select(AIRecommendationRow)
            .where(AIRecommendationRow.user_id == user_id)
            .where(AIRecommendationRow.status != "superseded")
            .order_by(AIRecommendationRow.created_at.desc())
            .limit(limit)
        )
        if strategy_id is not None:
            q = q.where(AIRecommendationRow.strategy_id == strategy_id)
        if status is not None:
            q = q.where(AIRecommendationRow.status == status)
        result = await self._session.execute(q)
        return list(result.scalars().all())

    async def get_for_user(
        self, rec_id: uuid.UUID, user_id: uuid.UUID
    ) -> AIRecommendationRow | None:
        result = await self._session.execute(
            select(AIRecommendationRow).where(
                AIRecommendationRow.id == rec_id,
                AIRecommendationRow.user_id == user_id,
            )
        )
        return result.scalar_one_or_none()

    async def update_status(
        self,
        rec_id: uuid.UUID,
        status: str,
        rejection_reason: str | None = None,
        reviewed_at: datetime | None = None,
        applied_at: datetime | None = None,
    ) -> None:
        row = await self._session.get(AIRecommendationRow, rec_id)
        if row is None:
            return
        row.status = status
        if rejection_reason is not None:
            row.rejection_reason = rejection_reason
        if reviewed_at is not None:
            row.reviewed_at = reviewed_at
        if applied_at is not None:
            row.applied_at = applied_at
        await self._session.flush()
