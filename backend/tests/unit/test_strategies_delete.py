"""Unit tests for strategy DELETE endpoint."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jose import jwt
from datetime import timedelta

SECRET_KEY = "test_secret_key_32chars_minimum!!"
ALGORITHM = "HS256"
USER_ID = "00000000-0000-0000-0000-000000000001"


def _make_token() -> str:
    payload = {
        "sub": USER_ID,
        "exp": datetime.now(timezone.utc) + timedelta(minutes=60),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def _auth_headers() -> dict:
    return {"Authorization": f"Bearer {_make_token()}"}


def _mock_session():
    session = MagicMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    return session


def _make_strategy_row():
    from core.orm_models import StrategyRow
    row = StrategyRow(
        id=uuid.uuid4(),
        user_id=uuid.UUID(USER_ID),
        name="Test Strategy",
        type="mean_reversion",
        tags=[],
    )
    row.current_version_id = None
    row.created_at = datetime(2024, 1, 1, tzinfo=timezone.utc)
    row.updated_at = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return row


def _build_app(session):
    from core.db import get_db
    from services.gateway.routers.strategies import router

    app = FastAPI()
    app.include_router(router, prefix="/strategies")
    app.dependency_overrides[get_db] = lambda: session
    return app


class TestDeleteStrategy:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.session = _mock_session()

    def test_delete_existing_strategy_returns_204(self):
        strategy = _make_strategy_row()
        strategy.current_version_id = uuid.uuid4()  # has a version pointer
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            repo = MagicMock()
            repo.get_for_user = AsyncMock(return_value=strategy)
            repo.delete = AsyncMock()
            MockRepo.return_value = repo
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.delete(f"/strategies/{strategy.id}", headers=_auth_headers())
                assert resp.status_code == 204
                repo.delete.assert_awaited_once_with(strategy)
                # Circular FK must be cleared before delete
                assert strategy.current_version_id is None
                # Transaction must be committed
                self.session.commit.assert_awaited_once()

    def test_delete_nonexistent_strategy_returns_404(self):
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            repo = MagicMock()
            repo.get_for_user = AsyncMock(return_value=None)
            MockRepo.return_value = repo
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.delete(f"/strategies/{uuid.uuid4()}", headers=_auth_headers())
                assert resp.status_code == 404
                assert "not found" in resp.json()["detail"].lower()

    def test_delete_other_users_strategy_returns_404(self):
        """get_for_user with wrong owner returns None → 404, not 403 (no info leak)."""
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            repo = MagicMock()
            repo.get_for_user = AsyncMock(return_value=None)
            MockRepo.return_value = repo
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.delete(f"/strategies/{uuid.uuid4()}", headers=_auth_headers())
                assert resp.status_code == 404

    def test_delete_no_auth_returns_401(self):
        with patch("services.gateway.routers.strategies.StrategyRepository"):
            app = _build_app(self.session)
            client = TestClient(app, raise_server_exceptions=False)
            resp = client.delete(f"/strategies/{uuid.uuid4()}")
            assert resp.status_code in (401, 403)
