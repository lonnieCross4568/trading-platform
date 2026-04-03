"""Tests for DB-backed strategies router."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jose import jwt

SECRET_KEY = "test_secret_key_32chars_minimum!!"
ALGORITHM = "HS256"
USER_ID = "00000000-0000-0000-0000-000000000001"


def _make_token(user_id: str = USER_ID, expire_minutes: int = 60) -> str:
    payload = {
        "sub": user_id,
        "exp": datetime.now(timezone.utc) + timedelta(minutes=expire_minutes),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def _auth_headers() -> dict:
    return {"Authorization": f"Bearer {_make_token()}"}


def _mock_session():
    session = MagicMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=False)
    return session


def _make_strategy_row(name: str = "Test Strategy", status: str = "draft"):
    from core.orm_models import StrategyRow
    row = StrategyRow(
        id=uuid.uuid4(),
        user_id=uuid.UUID(USER_ID),
        name=name,
        type="mean_reversion",
        status=status,
        tags=[],
    )
    row.current_version_id = None
    row.created_at = datetime(2024, 1, 1, tzinfo=timezone.utc)
    row.updated_at = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return row


def _make_version_row(strategy_id: uuid.UUID, version: int = 1):
    from core.orm_models import StrategyVersionRow
    row = StrategyVersionRow(
        id=uuid.uuid4(),
        strategy_id=strategy_id,
        version=version,
        config={"rsi_period": 14},
        created_by=uuid.UUID(USER_ID),
    )
    row.config_hash = "abc123"
    row.change_summary = ""
    row.created_at = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return row


def _build_app(session):
    from core.db import get_db
    from services.gateway.routers.strategies import router

    app = FastAPI()
    app.include_router(router, prefix="/strategies")
    app.dependency_overrides[get_db] = lambda: session
    return app


class TestStrategiesRouterDB:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.session = _mock_session()

    def _mock_repo(self, **overrides):
        repo = MagicMock()
        repo.add = AsyncMock(side_effect=lambda row: row)
        repo.add_version = AsyncMock(side_effect=lambda row: row)
        repo.list_for_user = AsyncMock(return_value=[])
        repo.get_for_user = AsyncMock(return_value=None)
        repo.list_versions = AsyncMock(return_value=[])
        repo.get_next_version_number = AsyncMock(return_value=2)
        for k, v in overrides.items():
            setattr(repo, k, v)
        return repo

    def test_create_strategy_returns_201(self):
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            MockRepo.return_value = self._mock_repo()
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.post("/strategies", json={
                    "name": "RSI Strategy",
                    "type": "mean_reversion",
                    "config": {"rsi_period": 14},
                }, headers=_auth_headers())

                assert resp.status_code == 201
                data = resp.json()
                assert data["name"] == "RSI Strategy"
                assert data["version"] == 1
                assert "config_hash" in data
                assert "id" in data

    def test_create_strategy_no_auth_returns_401_or_403(self):
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            MockRepo.return_value = self._mock_repo()
            app = _build_app(self.session)
            client = TestClient(app, raise_server_exceptions=False)
            resp = client.post("/strategies", json={
                "name": "S", "type": "T", "config": {}
            })
            assert resp.status_code in (401, 403, 422)

    def test_list_strategies_empty(self):
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            MockRepo.return_value = self._mock_repo(list_for_user=AsyncMock(return_value=[]))
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.get("/strategies", headers=_auth_headers())
                assert resp.status_code == 200
                assert resp.json() == []

    def test_list_strategies_returns_rows(self):
        strategy = _make_strategy_row()
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            MockRepo.return_value = self._mock_repo(
                list_for_user=AsyncMock(return_value=[strategy])
            )
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.get("/strategies", headers=_auth_headers())
                assert resp.status_code == 200
                data = resp.json()
                assert len(data) == 1
                assert data[0]["name"] == "Test Strategy"

    def test_get_strategy_not_found_returns_404(self):
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            MockRepo.return_value = self._mock_repo(get_for_user=AsyncMock(return_value=None))
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.get(f"/strategies/{uuid.uuid4()}", headers=_auth_headers())
                assert resp.status_code == 404

    def test_get_strategy_found_returns_200(self):
        strategy = _make_strategy_row()
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            MockRepo.return_value = self._mock_repo(
                get_for_user=AsyncMock(return_value=strategy)
            )
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.get(f"/strategies/{strategy.id}", headers=_auth_headers())
                assert resp.status_code == 200
                assert resp.json()["name"] == "Test Strategy"

    def test_update_strategy_not_found_returns_404(self):
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            MockRepo.return_value = self._mock_repo(get_for_user=AsyncMock(return_value=None))
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.put(
                    f"/strategies/{uuid.uuid4()}",
                    json={"config": {"k": 1}, "change_summary": "change"},
                    headers=_auth_headers(),
                )
                assert resp.status_code == 404

    def test_update_strategy_creates_new_version(self):
        strategy = _make_strategy_row()
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            MockRepo.return_value = self._mock_repo(
                get_for_user=AsyncMock(return_value=strategy),
                get_next_version_number=AsyncMock(return_value=2),
            )
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.put(
                    f"/strategies/{strategy.id}",
                    json={"config": {"rsi_period": 20}, "change_summary": "increased period"},
                    headers=_auth_headers(),
                )
                assert resp.status_code == 200
                data = resp.json()
                assert data["version"] == 2
                assert data["change_summary"] == "increased period"
                assert "config_hash" in data

    def test_list_versions_not_found_returns_404(self):
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            MockRepo.return_value = self._mock_repo(get_for_user=AsyncMock(return_value=None))
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.get(
                    f"/strategies/{uuid.uuid4()}/versions",
                    headers=_auth_headers(),
                )
                assert resp.status_code == 404

    def test_list_versions_returns_list(self):
        strategy = _make_strategy_row()
        versions = [_make_version_row(strategy.id, 1), _make_version_row(strategy.id, 2)]
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            MockRepo.return_value = self._mock_repo(
                get_for_user=AsyncMock(return_value=strategy),
                list_versions=AsyncMock(return_value=versions),
            )
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.get(
                    f"/strategies/{strategy.id}/versions",
                    headers=_auth_headers(),
                )
                assert resp.status_code == 200
                data = resp.json()
                assert len(data) == 2
                assert data[0]["version"] == 1

    def test_activate_strategy_not_found_returns_404(self):
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            MockRepo.return_value = self._mock_repo(get_for_user=AsyncMock(return_value=None))
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.post(
                    f"/strategies/{uuid.uuid4()}/activate",
                    params={"version_id": str(uuid.uuid4())},
                    headers=_auth_headers(),
                )
                assert resp.status_code == 404

    def test_activate_strategy_updates_current_version(self):
        strategy = _make_strategy_row()
        version_id = uuid.uuid4()
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            MockRepo.return_value = self._mock_repo(
                get_for_user=AsyncMock(return_value=strategy)
            )
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.post(
                    f"/strategies/{strategy.id}/activate",
                    params={"version_id": str(version_id)},
                    headers=_auth_headers(),
                )
                assert resp.status_code == 200
                data = resp.json()
                assert data["strategy_id"] == str(strategy.id)
                assert data["active_version_id"] == str(version_id)

    def test_clone_strategy_not_found_returns_404(self):
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            MockRepo.return_value = self._mock_repo(get_for_user=AsyncMock(return_value=None))
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.post(
                    f"/strategies/{uuid.uuid4()}/clone",
                    params={"new_name": "Clone"},
                    headers=_auth_headers(),
                )
                assert resp.status_code == 404

    def test_clone_strategy_returns_new_id(self):
        strategy = _make_strategy_row()
        version = _make_version_row(strategy.id)
        with patch("services.gateway.routers.strategies.StrategyRepository") as MockRepo:
            MockRepo.return_value = self._mock_repo(
                get_for_user=AsyncMock(return_value=strategy),
                list_versions=AsyncMock(return_value=[version]),
            )
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.post(
                    f"/strategies/{strategy.id}/clone",
                    params={"new_name": "Clone Strategy"},
                    headers=_auth_headers(),
                )
                assert resp.status_code == 200
                data = resp.json()
                assert data["name"] == "Clone Strategy"
                assert data["cloned_from"] == str(strategy.id)
                assert "id" in data
                assert data["id"] != str(strategy.id)


class TestConfigHash:
    def test_same_config_same_hash(self):
        from services.gateway.routers.strategies import _config_hash
        assert _config_hash({"a": 1, "b": 2}) == _config_hash({"b": 2, "a": 1})

    def test_different_config_different_hash(self):
        from services.gateway.routers.strategies import _config_hash
        assert _config_hash({"a": 1}) != _config_hash({"a": 2})

    def test_hash_is_16_chars(self):
        from services.gateway.routers.strategies import _config_hash
        assert len(_config_hash({"x": 42})) == 16
