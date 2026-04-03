"""BacktestJob and BacktestResult persistence."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from core.orm_models import BacktestJobRow, BacktestResultRow
from core.repositories.base import BaseRepository


class BacktestRepository(BaseRepository[BacktestJobRow]):
    model = BacktestJobRow

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    # ── Jobs ──────────────────────────────────────────────────────────────────

    async def list_for_user(
        self,
        user_id: uuid.UUID,
        strategy_id: uuid.UUID | None = None,
        status: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[BacktestJobRow]:
        q = (
            select(BacktestJobRow)
            .where(BacktestJobRow.user_id == user_id)
            .order_by(BacktestJobRow.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        if strategy_id is not None:
            q = q.where(BacktestJobRow.strategy_id == strategy_id)
        if status is not None:
            q = q.where(BacktestJobRow.status == status)
        result = await self._session.execute(q)
        return list(result.scalars().all())

    async def get_for_user(
        self, job_id: uuid.UUID, user_id: uuid.UUID
    ) -> BacktestJobRow | None:
        result = await self._session.execute(
            select(BacktestJobRow).where(
                BacktestJobRow.id == job_id,
                BacktestJobRow.user_id == user_id,
            )
        )
        return result.scalar_one_or_none()

    async def update_status(
        self,
        job_id: uuid.UUID,
        status: str,
        progress_percent: float = 0.0,
        error_message: str | None = None,
    ) -> None:
        job = await self._session.get(BacktestJobRow, job_id)
        if job is None:
            return
        job.status = status
        job.progress_percent = progress_percent
        if error_message is not None:
            job.error_message = error_message
        if status == "running" and job.started_at is None:
            job.started_at = datetime.now(timezone.utc)
        if status in ("completed", "failed", "cancelled"):
            job.completed_at = datetime.now(timezone.utc)
            job.progress_percent = 100.0 if status == "completed" else progress_percent
        await self._session.flush()

    # ── Results ───────────────────────────────────────────────────────────────

    async def save_result(self, row: BacktestResultRow) -> BacktestResultRow:
        self._session.add(row)
        await self._session.flush()
        return row

    async def get_result(self, job_id: uuid.UUID) -> BacktestResultRow | None:
        result = await self._session.execute(
            select(BacktestResultRow).where(BacktestResultRow.job_id == job_id)
        )
        return result.scalar_one_or_none()

    async def list_recent_for_strategy(
        self, strategy_id: uuid.UUID, limit: int = 3
    ) -> list[BacktestResultRow]:
        result = await self._session.execute(
            select(BacktestResultRow)
            .where(BacktestResultRow.strategy_id == strategy_id)
            .order_by(BacktestResultRow.created_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())
