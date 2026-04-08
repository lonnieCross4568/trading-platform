"""Persistence helpers for per-strategy live guardrails."""
from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.orm_models import LiveStrategyGuardrailRow
from core.repositories.base import BaseRepository


class LiveStrategyGuardrailRepository(BaseRepository[LiveStrategyGuardrailRow]):
    model = LiveStrategyGuardrailRow

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def get_for_strategy(
        self,
        *,
        user_id: UUID,
        strategy_id: UUID,
    ) -> LiveStrategyGuardrailRow | None:
        result = await self._session.execute(
            select(LiveStrategyGuardrailRow).where(
                LiveStrategyGuardrailRow.user_id == user_id,
                LiveStrategyGuardrailRow.strategy_id == strategy_id,
            )
        )
        return result.scalar_one_or_none()
