"""Unit tests for core/db.py."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch, call
import pytest


class TestGetDb:
    @pytest.mark.asyncio
    async def test_get_db_yields_session_and_commits(self):
        mock_session = MagicMock()
        mock_session.commit = AsyncMock()
        mock_session.rollback = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        mock_factory = MagicMock(return_value=mock_session)

        with patch("core.db.AsyncSessionFactory", mock_factory):
            from core.db import get_db
            gen = get_db()
            session = await gen.__anext__()
            assert session is mock_session
            # Simulate clean exit
            try:
                await gen.asend(None)
            except StopAsyncIteration:
                pass
            mock_session.commit.assert_awaited_once()
            mock_session.rollback.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_get_db_rolls_back_on_exception(self):
        mock_session = MagicMock()
        mock_session.commit = AsyncMock(side_effect=Exception("DB error"))
        mock_session.rollback = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        mock_factory = MagicMock(return_value=mock_session)

        with patch("core.db.AsyncSessionFactory", mock_factory):
            from core.db import get_db
            gen = get_db()
            session = await gen.__anext__()
            with pytest.raises(Exception, match="DB error"):
                try:
                    await gen.asend(None)
                except StopAsyncIteration:
                    pass
            mock_session.rollback.assert_awaited_once()

    def test_engine_is_created(self):
        """Engine and factory should be module-level singletons."""
        from core.db import engine, AsyncSessionFactory
        assert engine is not None
        assert AsyncSessionFactory is not None
