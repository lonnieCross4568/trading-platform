"""Unit tests for AIRecommendationRepository."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.orm_models import AIRecommendationRow
from core.repositories.ai_recommendation_repository import AIRecommendationRepository


def _make_row(**kwargs) -> AIRecommendationRow:
    defaults = dict(
        id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        strategy_id=uuid.uuid4(),
        strategy_version=1,
        type="parameter_adjustment",
        status="pending",
        priority="medium",
        title="Test rec",
        summary="A test recommendation",
        reasoning="Because testing",
        evidence={},
        proposed_changes=[],
        risk_assessment={},
        explainability={},
        created_at=datetime.now(timezone.utc),
    )
    defaults.update(kwargs)
    row = MagicMock(spec=AIRecommendationRow)
    for k, v in defaults.items():
        setattr(row, k, v)
    return row


def _mock_session():
    session = MagicMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    session.execute = AsyncMock()
    session.get = AsyncMock()
    return session


class TestAIRecommendationRepositorySave:
    @pytest.mark.asyncio
    async def test_save_adds_row_and_flushes(self):
        session = _mock_session()
        repo = AIRecommendationRepository(session)
        row = _make_row()
        result = await repo.save(row)
        session.add.assert_called_once_with(row)
        session.flush.assert_awaited_once()
        assert result is row


class TestAIRecommendationRepositoryList:
    @pytest.mark.asyncio
    async def test_list_for_user_returns_rows(self):
        session = _mock_session()
        user_id = uuid.uuid4()
        rows = [_make_row(user_id=user_id), _make_row(user_id=user_id)]
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = rows
        session.execute.return_value = mock_result

        repo = AIRecommendationRepository(session)
        result = await repo.list_for_user(user_id)

        session.execute.assert_awaited_once()
        assert result == rows

    @pytest.mark.asyncio
    async def test_list_for_user_with_strategy_filter(self):
        session = _mock_session()
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        session.execute.return_value = mock_result

        repo = AIRecommendationRepository(session)
        await repo.list_for_user(uuid.uuid4(), strategy_id=uuid.uuid4())
        session.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_list_for_user_with_status_filter(self):
        session = _mock_session()
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        session.execute.return_value = mock_result

        repo = AIRecommendationRepository(session)
        await repo.list_for_user(uuid.uuid4(), status="pending")
        session.execute.assert_awaited_once()


class TestAIRecommendationRepositoryGet:
    @pytest.mark.asyncio
    async def test_get_for_user_returns_row(self):
        session = _mock_session()
        row = _make_row()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = row
        session.execute.return_value = mock_result

        repo = AIRecommendationRepository(session)
        result = await repo.get_for_user(row.id, row.user_id)
        assert result is row

    @pytest.mark.asyncio
    async def test_get_for_user_returns_none_when_not_found(self):
        session = _mock_session()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        session.execute.return_value = mock_result

        repo = AIRecommendationRepository(session)
        result = await repo.get_for_user(uuid.uuid4(), uuid.uuid4())
        assert result is None


class TestAIRecommendationRepositoryUpdateStatus:
    @pytest.mark.asyncio
    async def test_update_status_sets_status(self):
        session = _mock_session()
        row = _make_row(status="pending")
        session.get.return_value = row

        repo = AIRecommendationRepository(session)
        await repo.update_status(row.id, "applied")

        assert row.status == "applied"
        session.flush.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_update_status_sets_rejection_reason(self):
        session = _mock_session()
        row = _make_row(status="pending")
        session.get.return_value = row

        repo = AIRecommendationRepository(session)
        await repo.update_status(row.id, "rejected", rejection_reason="Not relevant")

        assert row.status == "rejected"
        assert row.rejection_reason == "Not relevant"

    @pytest.mark.asyncio
    async def test_update_status_sets_timestamps(self):
        session = _mock_session()
        row = _make_row(status="pending")
        session.get.return_value = row
        now = datetime.now(timezone.utc)

        repo = AIRecommendationRepository(session)
        await repo.update_status(row.id, "applied", applied_at=now, reviewed_at=now)

        assert row.applied_at == now
        assert row.reviewed_at == now

    @pytest.mark.asyncio
    async def test_update_status_noop_when_not_found(self):
        session = _mock_session()
        session.get.return_value = None

        repo = AIRecommendationRepository(session)
        # Should not raise
        await repo.update_status(uuid.uuid4(), "applied")
        session.flush.assert_not_awaited()
