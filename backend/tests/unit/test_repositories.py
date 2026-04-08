"""Unit tests for repository layer — uses AsyncMock to avoid a real DB."""
from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.orm_models import StrategyRow, StrategyVersionRow, UserRow
from core.repositories.base import BaseRepository
from core.repositories.strategy_repository import StrategyRepository
from core.repositories.user_repository import UserRepository


# ── Helpers ────────────────────────────────────────────────────────────────────

def _mock_session() -> MagicMock:
    session = MagicMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    session.delete = AsyncMock()
    session.get = AsyncMock()
    session.execute = AsyncMock()
    return session


def _make_user(email: str = "test@example.com") -> UserRow:
    return UserRow(
        id=uuid.uuid4(),
        email=email,
        name="Test User",
        password_hash="$2b$12$hashed",
    )


def _make_strategy(user_id: uuid.UUID | None = None) -> StrategyRow:
    return StrategyRow(
        id=uuid.uuid4(),
        user_id=user_id or uuid.uuid4(),
        name="RSI Strategy",
        type="mean_reversion",
    )


def _make_version(strategy_id: uuid.UUID | None = None, version: int = 1) -> StrategyVersionRow:
    return StrategyVersionRow(
        id=uuid.uuid4(),
        strategy_id=strategy_id or uuid.uuid4(),
        version=version,
        config={"rsi_period": 14},
        created_by=uuid.uuid4(),
    )


# ── BaseRepository ─────────────────────────────────────────────────────────────

class TestBaseRepository:
    def test_cannot_instantiate_without_model(self):
        """BaseRepository.model is not set on the base class; subclasses must define it."""
        session = _mock_session()
        # Instantiation itself doesn't fail, but using generic methods would need model
        repo = BaseRepository(session)
        assert repo._session is session

    @pytest.mark.asyncio
    async def test_get_delegates_to_session_get(self):
        session = _mock_session()
        user = _make_user()
        session.get.return_value = user

        # Use a concrete subclass
        repo = UserRepository(session)
        result = await repo.get(user.id)

        session.get.assert_called_once_with(UserRow, user.id)
        assert result is user

    @pytest.mark.asyncio
    async def test_get_returns_none_when_not_found(self):
        session = _mock_session()
        session.get.return_value = None

        repo = UserRepository(session)
        result = await repo.get(uuid.uuid4())
        assert result is None

    @pytest.mark.asyncio
    async def test_add_adds_and_flushes(self):
        session = _mock_session()
        user = _make_user()

        repo = UserRepository(session)
        result = await repo.add(user)

        session.add.assert_called_once_with(user)
        session.flush.assert_awaited_once()
        assert result is user

    @pytest.mark.asyncio
    async def test_delete_deletes_and_flushes(self):
        session = _mock_session()
        user = _make_user()

        repo = UserRepository(session)
        await repo.delete(user)

        session.delete.assert_awaited_once_with(user)
        session.flush.assert_awaited_once()


# ── UserRepository ─────────────────────────────────────────────────────────────

class TestUserRepository:
    @pytest.mark.asyncio
    async def test_get_by_email_returns_user(self):
        session = _mock_session()
        user = _make_user("alice@example.com")

        scalar_result = MagicMock()
        scalar_result.scalar_one_or_none.return_value = user
        session.execute.return_value = scalar_result

        repo = UserRepository(session)
        result = await repo.get_by_email("alice@example.com")

        assert result is user
        session.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_get_by_email_returns_none_when_missing(self):
        session = _mock_session()
        scalar_result = MagicMock()
        scalar_result.scalar_one_or_none.return_value = None
        session.execute.return_value = scalar_result

        repo = UserRepository(session)
        result = await repo.get_by_email("ghost@example.com")
        assert result is None

    @pytest.mark.asyncio
    async def test_email_exists_true_when_user_found(self):
        session = _mock_session()
        user = _make_user("bob@example.com")
        scalar_result = MagicMock()
        scalar_result.scalar_one_or_none.return_value = user
        session.execute.return_value = scalar_result

        repo = UserRepository(session)
        assert await repo.email_exists("bob@example.com") is True

    @pytest.mark.asyncio
    async def test_email_exists_false_when_not_found(self):
        session = _mock_session()
        scalar_result = MagicMock()
        scalar_result.scalar_one_or_none.return_value = None
        session.execute.return_value = scalar_result

        repo = UserRepository(session)
        assert await repo.email_exists("nobody@example.com") is False


# ── StrategyRepository ────────────────────────────────────────────────────────

class TestStrategyRepository:
    @pytest.mark.asyncio
    async def test_list_for_user_returns_rows(self):
        session = _mock_session()
        uid = uuid.uuid4()
        strategies = [_make_strategy(uid), _make_strategy(uid)]

        scalars_mock = MagicMock()
        scalars_mock.all.return_value = strategies
        result_mock = MagicMock()
        result_mock.scalars.return_value = scalars_mock
        session.execute.return_value = result_mock

        repo = StrategyRepository(session)
        result = await repo.list_for_user(uid)

        assert len(result) == 2
        session.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_list_for_user_returns_empty_list(self):
        session = _mock_session()
        scalars_mock = MagicMock()
        scalars_mock.all.return_value = []
        result_mock = MagicMock()
        result_mock.scalars.return_value = scalars_mock
        session.execute.return_value = result_mock

        repo = StrategyRepository(session)
        result = await repo.list_for_user(uuid.uuid4())
        assert result == []

    @pytest.mark.asyncio
    async def test_get_for_user_returns_strategy(self):
        session = _mock_session()
        uid = uuid.uuid4()
        strategy = _make_strategy(uid)

        scalar_result = MagicMock()
        scalar_result.scalar_one_or_none.return_value = strategy
        session.execute.return_value = scalar_result

        repo = StrategyRepository(session)
        result = await repo.get_for_user(strategy.id, uid)
        assert result is strategy

    @pytest.mark.asyncio
    async def test_get_for_user_returns_none_wrong_owner(self):
        session = _mock_session()
        scalar_result = MagicMock()
        scalar_result.scalar_one_or_none.return_value = None
        session.execute.return_value = scalar_result

        repo = StrategyRepository(session)
        result = await repo.get_for_user(uuid.uuid4(), uuid.uuid4())
        assert result is None

    @pytest.mark.asyncio
    async def test_add_version_adds_and_flushes(self):
        session = _mock_session()
        version = _make_version()

        repo = StrategyRepository(session)
        result = await repo.add_version(version)

        session.add.assert_called_once_with(version)
        session.flush.assert_awaited_once()
        assert result is version

    @pytest.mark.asyncio
    async def test_list_versions_returns_ordered(self):
        session = _mock_session()
        sid = uuid.uuid4()
        versions = [_make_version(sid, 1), _make_version(sid, 2)]

        scalars_mock = MagicMock()
        scalars_mock.all.return_value = versions
        result_mock = MagicMock()
        result_mock.scalars.return_value = scalars_mock
        session.execute.return_value = result_mock

        repo = StrategyRepository(session)
        result = await repo.list_versions(sid)
        assert len(result) == 2
        assert result[0].version == 1

    @pytest.mark.asyncio
    async def test_get_next_version_number_no_versions(self):
        session = _mock_session()
        scalars_mock = MagicMock()
        scalars_mock.all.return_value = []
        result_mock = MagicMock()
        result_mock.scalars.return_value = scalars_mock
        session.execute.return_value = result_mock

        repo = StrategyRepository(session)
        result = await repo.get_next_version_number(uuid.uuid4())
        assert result == 1

    @pytest.mark.asyncio
    async def test_get_next_version_number_with_existing(self):
        session = _mock_session()
        sid = uuid.uuid4()
        scalars_mock = MagicMock()
        scalars_mock.all.return_value = [_make_version(sid, 1), _make_version(sid, 2)]
        result_mock = MagicMock()
        result_mock.scalars.return_value = scalars_mock
        session.execute.return_value = result_mock

        repo = StrategyRepository(session)
        result = await repo.get_next_version_number(sid)
        assert result == 3
