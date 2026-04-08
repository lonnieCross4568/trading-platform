"""Persistence helpers for account-level workspace preferences."""
from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.orm_models import UserWorkspacePreferenceRow
from core.repositories.base import BaseRepository


class UserWorkspacePreferenceRepository(BaseRepository[UserWorkspacePreferenceRow]):
    model = UserWorkspacePreferenceRow

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def get_for_user(self, user_id: UUID) -> UserWorkspacePreferenceRow | None:
        result = await self._session.execute(
            select(UserWorkspacePreferenceRow).where(UserWorkspacePreferenceRow.user_id == user_id)
        )
        return result.scalar_one_or_none()
