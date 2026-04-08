"""Shared audit-log helpers."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from core.models.entities import AuditLogEntry
from core.repositories.audit_log_repository import AuditLogRepository


def to_jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    if isinstance(value, Decimal):
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    if hasattr(value, "model_dump"):
        return to_jsonable(value.model_dump(mode="json"))
    if hasattr(value, "__dict__"):
        return {
            key: to_jsonable(val)
            for key, val in vars(value).items()
            if not key.startswith("_")
        }
    return str(value)


def make_audit_entry(
    *,
    entity_type: str,
    entity_id: str,
    action: str,
    user_id: UUID | None = None,
    old_value: dict[str, Any] | None = None,
    new_value: dict[str, Any] | None = None,
    ip_address: str | None = None,
    service: str = "",
    occurred_at: datetime | None = None,
) -> AuditLogEntry:
    return AuditLogEntry(
        user_id=user_id,
        entity_type=entity_type,
        entity_id=entity_id,
        action=action,
        old_value=to_jsonable(old_value),
        new_value=to_jsonable(new_value),
        occurred_at=occurred_at or datetime.now(timezone.utc),
        ip_address=ip_address,
        service=service,
    )


async def persist_audit_entry(session: AsyncSession, entry: AuditLogEntry) -> None:
    await AuditLogRepository(session).save_entry(entry)


async def persist_audit_entries(session: AsyncSession, entries: list[AuditLogEntry]) -> None:
    if not entries:
        return
    await AuditLogRepository(session).save_entries(entries)
