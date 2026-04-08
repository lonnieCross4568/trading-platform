"""Audit log persistence."""
from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from core.models.entities import AuditLogEntry
from core.orm_models import AuditLogRow
from core.repositories.base import BaseRepository


class AuditLogRepository(BaseRepository[AuditLogRow]):
    model = AuditLogRow

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def save_entry(self, entry: AuditLogEntry) -> AuditLogRow:
        row = AuditLogRow(
            id=entry.id,
            user_id=entry.user_id,
            entity_type=entry.entity_type,
            entity_id=entry.entity_id,
            action=entry.action,
            old_value=entry.old_value,
            new_value=entry.new_value,
            occurred_at=entry.occurred_at,
            ip_address=entry.ip_address,
            service=entry.service,
        )
        return await self.add(row)

    async def save_entries(self, entries: list[AuditLogEntry]) -> None:
        for entry in entries:
            await self.save_entry(entry)
