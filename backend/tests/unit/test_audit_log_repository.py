"""Unit tests for AuditLogRepository."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from core.models.entities import AuditLogEntry
from core.repositories.audit_log_repository import AuditLogRepository


def _mock_session():
    session = MagicMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    return session


def _entry(**kwargs) -> AuditLogEntry:
    defaults = dict(
        id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        entity_type="order",
        entity_id="order-123",
        action="order_submitted",
        old_value=None,
        new_value={"symbol": "AAPL"},
        occurred_at=datetime.now(timezone.utc),
        ip_address=None,
        service="backtest",
    )
    defaults.update(kwargs)
    return AuditLogEntry(**defaults)


class TestAuditLogRepository:
    @pytest.mark.asyncio
    async def test_save_entry_adds_row_and_flushes(self):
        session = _mock_session()
        repo = AuditLogRepository(session)
        entry = _entry()

        row = await repo.save_entry(entry)

        session.add.assert_called_once()
        session.flush.assert_awaited_once()
        assert row.entity_type == "order"
        assert row.entity_id == "order-123"
        assert row.action == "order_submitted"

    @pytest.mark.asyncio
    async def test_save_entries_persists_each_entry(self):
        session = _mock_session()
        repo = AuditLogRepository(session)
        entries = [_entry(entity_id="one"), _entry(entity_id="two")]

        await repo.save_entries(entries)

        assert session.add.call_count == 2
        assert session.flush.await_count == 2
