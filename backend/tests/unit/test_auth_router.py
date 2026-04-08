"""Unit tests for the auth router — signup, login, me."""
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


def _make_token(user_id: str, expire_minutes: int = 60) -> str:
    payload = {
        "sub": user_id,
        "exp": datetime.now(timezone.utc) + timedelta(minutes=expire_minutes),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def _auth_headers(user_id: str = "00000000-0000-0000-0000-000000000001") -> dict:
    return {"Authorization": f"Bearer {_make_token(user_id)}"}


def _make_user_row(email: str = "test@example.com", is_active: bool = True):
    from core.orm_models import UserRow
    row = UserRow(
        id=uuid.UUID("00000000-0000-0000-0000-000000000001"),
        email=email,
        name="Test User",
        password_hash="$2b$12$placeholder",
        is_active=is_active,
    )
    row.created_at = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return row


def _build_app(mock_db_session):
    """Build a minimal FastAPI app with the auth router and overridden get_db."""
    from services.gateway.routers.auth import router
    from core.db import get_db

    app = FastAPI()
    app.include_router(router, prefix="/auth")
    app.dependency_overrides[get_db] = lambda: mock_db_session
    return app


class TestSignup:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.session = MagicMock()
        self.session.flush = AsyncMock()
        self.session.commit = AsyncMock()
        self.session.rollback = AsyncMock()
        self.session.__aenter__ = AsyncMock(return_value=self.session)
        self.session.__aexit__ = AsyncMock(return_value=False)
        self._patchers: list = []
        yield
        for p in self._patchers:
            p.stop()

    def _client_with_no_existing_user(self):
        patcher = patch("services.gateway.routers.auth.UserRepository")
        MockRepo = patcher.start()
        self._patchers.append(patcher)
        repo_instance = MagicMock()
        repo_instance.email_exists = AsyncMock(return_value=False)
        repo_instance.add = AsyncMock(side_effect=lambda row: row)
        MockRepo.return_value = repo_instance
        app = _build_app(self.session)
        return TestClient(app, raise_server_exceptions=False), MockRepo

    def test_signup_returns_201_with_token(self):
        client, _ = self._client_with_no_existing_user()
        resp = client.post("/auth/signup", json={
            "email": "new@example.com",
            "name": "New User",
            "password": "securepassword123",
        })
        assert resp.status_code == 201
        data = resp.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"
        assert data["expires_in"] > 0

    def test_signup_token_is_valid_jwt(self):
        client, _ = self._client_with_no_existing_user()
        resp = client.post("/auth/signup", json={
            "email": "new@example.com",
            "name": "New User",
            "password": "securepassword123",
        })
        assert resp.status_code == 201
        token = resp.json()["access_token"]
        # Token must decode (we can't verify SECRET_KEY here, just check structure)
        parts = token.split(".")
        assert len(parts) == 3

    def test_signup_duplicate_email_returns_409(self):
        with patch("services.gateway.routers.auth.UserRepository") as MockRepo:
            repo_instance = MagicMock()
            repo_instance.email_exists = AsyncMock(return_value=True)
            MockRepo.return_value = repo_instance
            app = _build_app(self.session)
            client = TestClient(app, raise_server_exceptions=False)

            resp = client.post("/auth/signup", json={
                "email": "existing@example.com",
                "name": "User",
                "password": "password",
            })
            assert resp.status_code == 409
            assert "already registered" in resp.json()["detail"]

    def test_signup_invalid_email_returns_422(self):
        client, _ = self._client_with_no_existing_user()
        resp = client.post("/auth/signup", json={
            "email": "not-an-email",
            "name": "User",
            "password": "password",
        })
        assert resp.status_code == 422

    def test_signup_missing_fields_returns_422(self):
        client, _ = self._client_with_no_existing_user()
        resp = client.post("/auth/signup", json={"email": "test@example.com"})
        assert resp.status_code == 422


class TestLogin:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.session = MagicMock()
        self.session.flush = AsyncMock()
        self.session.commit = AsyncMock()
        self.session.rollback = AsyncMock()
        self.session.__aenter__ = AsyncMock(return_value=self.session)
        self.session.__aexit__ = AsyncMock(return_value=False)

    def test_login_valid_credentials_returns_token(self):
        user_row = _make_user_row()
        from services.gateway.routers.auth import _hash_password
        user_row.password_hash = _hash_password("correctpassword")

        with patch("services.gateway.routers.auth.UserRepository") as MockRepo:
            repo_instance = MagicMock()
            repo_instance.get_by_email = AsyncMock(return_value=user_row)
            MockRepo.return_value = repo_instance
            app = _build_app(self.session)
            client = TestClient(app, raise_server_exceptions=False)

            resp = client.post("/auth/login", json={
                "email": "test@example.com",
                "password": "correctpassword",
            })
            assert resp.status_code == 200
            data = resp.json()
            assert "access_token" in data
            assert data["token_type"] == "bearer"

    def test_login_wrong_password_returns_401(self):
        user_row = _make_user_row()
        from services.gateway.routers.auth import _hash_password
        user_row.password_hash = _hash_password("rightpassword")

        with patch("services.gateway.routers.auth.UserRepository") as MockRepo:
            repo_instance = MagicMock()
            repo_instance.get_by_email = AsyncMock(return_value=user_row)
            MockRepo.return_value = repo_instance
            app = _build_app(self.session)
            client = TestClient(app, raise_server_exceptions=False)

            resp = client.post("/auth/login", json={
                "email": "test@example.com",
                "password": "wrongpassword",
            })
            assert resp.status_code == 401

    def test_login_unknown_email_returns_401(self):
        with patch("services.gateway.routers.auth.UserRepository") as MockRepo:
            repo_instance = MagicMock()
            repo_instance.get_by_email = AsyncMock(return_value=None)
            MockRepo.return_value = repo_instance
            app = _build_app(self.session)
            client = TestClient(app, raise_server_exceptions=False)

            resp = client.post("/auth/login", json={
                "email": "ghost@example.com",
                "password": "password",
            })
            assert resp.status_code == 401

    def test_login_inactive_user_returns_403(self):
        user_row = _make_user_row(is_active=False)
        from services.gateway.routers.auth import _hash_password
        user_row.password_hash = _hash_password("password")

        with patch("services.gateway.routers.auth.UserRepository") as MockRepo:
            repo_instance = MagicMock()
            repo_instance.get_by_email = AsyncMock(return_value=user_row)
            MockRepo.return_value = repo_instance
            app = _build_app(self.session)
            client = TestClient(app, raise_server_exceptions=False)

            resp = client.post("/auth/login", json={
                "email": "test@example.com",
                "password": "password",
            })
            assert resp.status_code == 403
            assert "disabled" in resp.json()["detail"]

    def test_login_invalid_email_format_returns_422(self):
        with patch("services.gateway.routers.auth.UserRepository"):
            app = _build_app(self.session)
            client = TestClient(app, raise_server_exceptions=False)
            resp = client.post("/auth/login", json={
                "email": "bademail",
                "password": "password",
            })
            assert resp.status_code == 422


class TestMe:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.session = MagicMock()
        self.session.flush = AsyncMock()
        self.session.commit = AsyncMock()
        self.session.rollback = AsyncMock()
        self.session.__aenter__ = AsyncMock(return_value=self.session)
        self.session.__aexit__ = AsyncMock(return_value=False)

    def test_me_returns_user_profile(self):
        user_id = "00000000-0000-0000-0000-000000000001"
        user_row = _make_user_row()

        with patch("services.gateway.routers.auth.UserRepository") as MockRepo:
            repo_instance = MagicMock()
            repo_instance.get = AsyncMock(return_value=user_row)
            MockRepo.return_value = repo_instance
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.get("/auth/me", headers=_auth_headers(user_id))
                assert resp.status_code == 200
                data = resp.json()
                assert data["email"] == "test@example.com"
                assert data["name"] == "Test User"
                assert data["role"] == "trader"
                assert data["is_active"] is True

    def test_me_no_auth_returns_401_or_403(self):
        with patch("services.gateway.routers.auth.UserRepository"):
            app = _build_app(self.session)
            client = TestClient(app, raise_server_exceptions=False)
            resp = client.get("/auth/me")
            assert resp.status_code in (401, 403)

    def test_me_user_not_found_returns_401(self):
        user_id = "00000000-0000-0000-0000-000000000001"

        with patch("services.gateway.routers.auth.UserRepository") as MockRepo:
            repo_instance = MagicMock()
            repo_instance.get = AsyncMock(return_value=None)
            MockRepo.return_value = repo_instance
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.get("/auth/me", headers=_auth_headers(user_id))
                assert resp.status_code == 401

    def test_me_inactive_user_returns_401(self):
        user_id = "00000000-0000-0000-0000-000000000001"
        user_row = _make_user_row(is_active=False)

        with patch("services.gateway.routers.auth.UserRepository") as MockRepo:
            repo_instance = MagicMock()
            repo_instance.get = AsyncMock(return_value=user_row)
            MockRepo.return_value = repo_instance
            with patch("services.gateway.middleware.auth.settings") as s:
                s.secret_key.get_secret_value.return_value = SECRET_KEY
                s.jwt_algorithm = ALGORITHM
                app = _build_app(self.session)
                client = TestClient(app, raise_server_exceptions=False)

                resp = client.get("/auth/me", headers=_auth_headers(user_id))
                assert resp.status_code == 401


class TestAuthHelpers:
    def test_hash_password_produces_bcrypt_hash(self):
        from services.gateway.routers.auth import _hash_password
        hashed = _hash_password("mypassword")
        assert hashed.startswith("$2b$")
        assert len(hashed) > 20

    def test_verify_password_correct(self):
        from services.gateway.routers.auth import _hash_password, _verify_password
        hashed = _hash_password("secret")
        assert _verify_password("secret", hashed) is True

    def test_verify_password_wrong(self):
        from services.gateway.routers.auth import _hash_password, _verify_password
        hashed = _hash_password("secret")
        assert _verify_password("wrong", hashed) is False

    def test_create_token_has_sub_claim(self):
        from services.gateway.routers.auth import _create_token
        with patch("services.gateway.routers.auth.settings") as s:
            s.secret_key.get_secret_value.return_value = SECRET_KEY
            s.jwt_expire_minutes = 60
            s.jwt_algorithm = ALGORITHM
            token = _create_token("user-123")
            payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
            assert payload["sub"] == "user-123"

    def test_create_token_expires_correctly(self):
        from services.gateway.routers.auth import _create_token
        with patch("services.gateway.routers.auth.settings") as s:
            s.secret_key.get_secret_value.return_value = SECRET_KEY
            s.jwt_expire_minutes = 30
            s.jwt_algorithm = ALGORITHM
            token = _create_token("user-456")
            payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
            exp = datetime.fromtimestamp(payload["exp"], tz=timezone.utc)
            now = datetime.now(timezone.utc)
            diff_minutes = (exp - now).total_seconds() / 60
            assert 28 < diff_minutes <= 31
