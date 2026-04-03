"""Generic async repository base."""
from __future__ import annotations

from typing import Any, Generic, TypeVar
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.orm_models import Base

ModelT = TypeVar("ModelT", bound=Base)


class BaseRepository(Generic[ModelT]):
    """Provides common CRUD operations for a single ORM model type."""

    model: type[ModelT]

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get(self, id: UUID) -> ModelT | None:
        return await self._session.get(self.model, id)

    async def add(self, row: ModelT) -> ModelT:
        self._session.add(row)
        await self._session.flush()  # assign server defaults; caller owns commit
        return row

    async def delete(self, row: ModelT) -> None:
        await self._session.delete(row)
        await self._session.flush()
