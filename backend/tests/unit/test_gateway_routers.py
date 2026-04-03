"""Tests for API gateway routers — strategies, backtests, AI endpoints, auth, rate limiter."""
from __future__ import annotations

import time
import pytest
from datetime import datetime, timezone, timedelta
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from jose import jwt

# ── Shared JWT helper ─────────────────────────────────────────────────────────

SECRET_KEY = "test_secret_key_32chars_minimum!!"
ALGORITHM = "HS256"
USER_ID = "00000000-0000-0000-0000-000000000001"


def _make_token(user_id: str = USER_ID, expire_minutes: int = 60) -> str:
    payload = {
        "sub": user_id,
        "exp": datetime.now(timezone.utc) + timedelta(minutes=expire_minutes),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def _auth_headers(token: str | None = None) -> dict:
    t = token or _make_token()
    return {"Authorization": f"Bearer {t}"}


# ── Strategies Router ─────────────────────────────────────────────────────────

class TestStrategiesRouter:
    @pytest.fixture(autouse=True)
    def client(self):
        from unittest.mock import AsyncMock, MagicMock, patch
        from core.db import get_db
        from services.gateway.routers.strategies import router

        session = MagicMock()
        session.flush = AsyncMock()

        # Patch StrategyRepository so no real DB is needed
        self._repo_patch = patch("services.gateway.routers.strategies.StrategyRepository")
        MockRepo = self._repo_patch.start()
        repo = MagicMock()
        repo.add = AsyncMock(side_effect=lambda row: row)
        repo.add_version = AsyncMock(side_effect=lambda row: row)
        repo.list_for_user = AsyncMock(return_value=[])
        repo.get_for_user = AsyncMock(return_value=None)
        repo.list_versions = AsyncMock(return_value=[])
        repo.get_next_version_number = AsyncMock(return_value=2)
        MockRepo.return_value = repo
        self._mock_repo = repo

        app = FastAPI()
        app.include_router(router, prefix="/strategies")
        app.dependency_overrides[get_db] = lambda: session
        self.client = TestClient(app, raise_server_exceptions=False)
        yield
        self._repo_patch.stop()

    def test_create_strategy_returns_201(self):
        resp = self.client.post(
            "/strategies",
            json={"name": "RSI Test", "type": "mean_reversion", "config": {}, "description": ""},
            headers=_auth_headers(),
        )
        assert resp.status_code == 201
        data = resp.json()
        assert "id" in data
        assert data["name"] == "RSI Test"
        assert data["version"] == 1

    def test_create_strategy_includes_config_hash(self):
        resp = self.client.post(
            "/strategies",
            json={"name": "S", "type": "t", "config": {"k": "v"}},
            headers=_auth_headers(),
        )
        assert resp.status_code == 201
        assert "config_hash" in resp.json()

    def test_create_strategy_no_auth_returns_403(self):
        resp = self.client.post(
            "/strategies",
            json={"name": "S", "type": "t", "config": {}},
        )
        # No auth header → 403 (auto_error=False on bearer, dependency raises 401)
        assert resp.status_code in (401, 403, 422)

    def test_list_strategies_returns_empty_list(self):
        resp = self.client.get("/strategies", headers=_auth_headers())
        assert resp.status_code == 200
        assert resp.json() == []

    def test_get_strategy_returns_404(self):
        strategy_id = uuid4()
        resp = self.client.get(f"/strategies/{strategy_id}", headers=_auth_headers())
        assert resp.status_code == 404

    def test_update_strategy_returns_404_when_not_found(self):
        # Default mock returns None for get_for_user → 404
        strategy_id = uuid4()
        resp = self.client.put(
            f"/strategies/{strategy_id}",
            json={"config": {"x": 1}, "change_summary": "updated x"},
            headers=_auth_headers(),
        )
        assert resp.status_code == 404

    def test_update_strategy_returns_200(self):
        from unittest.mock import AsyncMock
        from core.orm_models import StrategyRow
        import uuid as _uuid
        strategy_id = uuid4()
        strategy = StrategyRow(
            id=strategy_id,
            user_id=_uuid.uuid4(),
            name="S",
            type="T",
            tags=[],
        )
        strategy.current_version_id = None
        self._mock_repo.get_for_user = AsyncMock(return_value=strategy)
        self._mock_repo.get_next_version_number = AsyncMock(return_value=2)
        resp = self.client.put(
            f"/strategies/{strategy_id}",
            json={"config": {"x": 1}, "change_summary": "updated x"},
            headers=_auth_headers(),
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "config_hash" in data
        assert data["change_summary"] == "updated x"

    def test_list_versions_returns_empty_list(self):
        from unittest.mock import AsyncMock
        from core.orm_models import StrategyRow
        import uuid as _uuid
        strategy_id = uuid4()
        strategy = StrategyRow(
            id=strategy_id,
            user_id=_uuid.uuid4(),
            name="S",
            type="T",
            tags=[],
        )
        self._mock_repo.get_for_user = AsyncMock(return_value=strategy)
        self._mock_repo.list_versions = AsyncMock(return_value=[])
        resp = self.client.get(f"/strategies/{strategy_id}/versions", headers=_auth_headers())
        assert resp.status_code == 200
        assert resp.json() == []

    def test_activate_strategy_returns_200(self):
        from unittest.mock import AsyncMock
        from core.orm_models import StrategyRow
        import uuid as _uuid
        strategy_id = uuid4()
        version_id = uuid4()
        strategy = StrategyRow(
            id=strategy_id,
            user_id=_uuid.uuid4(),
            name="S",
            type="T",
            tags=[],
        )
        strategy.current_version_id = None
        self._mock_repo.get_for_user = AsyncMock(return_value=strategy)
        resp = self.client.post(
            f"/strategies/{strategy_id}/activate",
            params={"version_id": str(version_id)},
            headers=_auth_headers(),
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["strategy_id"] == str(strategy_id)
        assert data["active_version_id"] == str(version_id)

    def test_clone_strategy_returns_new_id(self):
        from unittest.mock import AsyncMock
        from core.orm_models import StrategyRow
        import uuid as _uuid
        strategy_id = uuid4()
        strategy = StrategyRow(
            id=strategy_id,
            user_id=_uuid.uuid4(),
            name="RSI",
            type="mean_reversion",
            tags=[],
        )
        strategy.description = ""
        self._mock_repo.get_for_user = AsyncMock(return_value=strategy)
        self._mock_repo.list_versions = AsyncMock(return_value=[])
        resp = self.client.post(
            f"/strategies/{strategy_id}/clone",
            params={"new_name": "Clone of RSI"},
            headers=_auth_headers(),
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "Clone of RSI"
        assert data["cloned_from"] == str(strategy_id)
        assert "id" in data

    def test_invalid_token_returns_401(self):
        resp = self.client.get("/strategies", headers={"Authorization": "Bearer bad.token.here"})
        assert resp.status_code == 401


# ── Backtests Router ──────────────────────────────────────────────────────────

class TestBacktestsRouter:
    @pytest.fixture(autouse=True)
    def client(self):
        from services.gateway.routers.backtests import router
        app = FastAPI()
        app.include_router(router, prefix="/backtests")
        self.client = TestClient(app, raise_server_exceptions=False)

    def _backtest_config(self) -> dict:
        return {
            "strategy_version_id": str(uuid4()),
            "start_date": "2024-01-01",
            "end_date": "2024-03-01",
            "symbols": ["AAPL"],
            "initial_capital": "10000",
        }

    def test_submit_backtest_returns_202(self):
        resp = self.client.post(
            "/backtests",
            json=self._backtest_config(),
            headers=_auth_headers(),
        )
        assert resp.status_code == 202
        data = resp.json()
        assert "job_id" in data
        assert data["status"] == "queued"

    def test_list_backtests_returns_empty(self):
        resp = self.client.get("/backtests", headers=_auth_headers())
        assert resp.status_code == 200
        assert resp.json() == []

    def test_get_backtest_status_returns_404(self):
        job_id = uuid4()
        resp = self.client.get(f"/backtests/{job_id}", headers=_auth_headers())
        assert resp.status_code == 404

    def test_get_backtest_results_returns_404(self):
        job_id = uuid4()
        resp = self.client.get(f"/backtests/{job_id}/results", headers=_auth_headers())
        assert resp.status_code == 404

    def test_get_backtest_trades_returns_empty(self):
        job_id = uuid4()
        resp = self.client.get(f"/backtests/{job_id}/trades", headers=_auth_headers())
        assert resp.status_code == 200
        data = resp.json()
        assert data["trades"] == []
        assert data["total"] == 0

    def test_cancel_backtest_returns_cancelled(self):
        job_id = uuid4()
        resp = self.client.post(f"/backtests/{job_id}/cancel", headers=_auth_headers())
        assert resp.status_code == 200
        assert resp.json()["status"] == "cancelled"

    def test_submit_optimization_returns_202(self):
        resp = self.client.post(
            "/backtests/optimizations",
            params={
                "strategy_id": str(uuid4()),
                "method": "grid",
                "objective": "sharpe_ratio",
            },
            json={"rsi_period": [10, 14, 20]},
            headers=_auth_headers(),
        )
        assert resp.status_code == 202
        data = resp.json()
        assert "optimization_id" in data
        assert data["status"] == "queued"

    def test_no_auth_returns_401(self):
        resp = self.client.get("/backtests")
        assert resp.status_code in (401, 403)


# ── AI Router ────────────────────────────────────────────────────────────────

class TestAIRouter:
    @pytest.fixture(autouse=True)
    def client(self):
        from services.gateway.routers.ai import router
        app = FastAPI()
        app.include_router(router, prefix="/ai")
        self.client = TestClient(app, raise_server_exceptions=False)

    def test_trigger_analysis_returns_202(self):
        strategy_id = uuid4()
        resp = self.client.post(f"/ai/analyze/{strategy_id}", headers=_auth_headers())
        assert resp.status_code == 202
        data = resp.json()
        assert data["strategy_id"] == str(strategy_id)
        assert data["status"] == "analysis_queued"

    def test_list_recommendations_returns_empty(self):
        resp = self.client.get("/ai/recommendations", headers=_auth_headers())
        assert resp.status_code == 200
        assert resp.json() == []

    def test_get_recommendation_returns_404(self):
        rec_id = uuid4()
        resp = self.client.get(f"/ai/recommendations/{rec_id}", headers=_auth_headers())
        assert resp.status_code == 404

    def test_approve_recommendation_returns_applied(self):
        rec_id = uuid4()
        resp = self.client.post(f"/ai/recommendations/{rec_id}/approve", headers=_auth_headers())
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "applied"
        assert data["recommendation_id"] == str(rec_id)

    def test_reject_recommendation_returns_rejected(self):
        rec_id = uuid4()
        resp = self.client.post(
            f"/ai/recommendations/{rec_id}/reject",
            json={"reason": "not relevant"},
            headers=_auth_headers(),
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "rejected"
        assert data["reason"] == "not relevant"

    def test_reject_with_empty_reason(self):
        rec_id = uuid4()
        resp = self.client.post(
            f"/ai/recommendations/{rec_id}/reject",
            json={},
            headers=_auth_headers(),
        )
        assert resp.status_code == 200
        assert resp.json()["reason"] == ""

    def test_get_current_regime_returns_unknown(self):
        resp = self.client.get("/ai/regime", headers=_auth_headers())
        assert resp.status_code == 200
        data = resp.json()
        assert data["regime"] == "unknown"
        assert data["confidence"] == 0.0

    def test_no_auth_returns_401(self):
        strategy_id = uuid4()
        resp = self.client.post(f"/ai/analyze/{strategy_id}")
        assert resp.status_code in (401, 403)


# ── Auth Middleware ───────────────────────────────────────────────────────────

class TestAuthMiddleware:
    @pytest.fixture(autouse=True)
    def client(self):
        from services.gateway.routers.strategies import router
        app = FastAPI()
        app.include_router(router, prefix="/strategies")
        self.client = TestClient(app, raise_server_exceptions=False)

    def test_valid_token_accepted(self):
        resp = self.client.get("/strategies", headers=_auth_headers())
        assert resp.status_code == 200

    def test_expired_token_rejected(self):
        expired = _make_token(expire_minutes=-5)
        resp = self.client.get("/strategies", headers=_auth_headers(expired))
        assert resp.status_code == 401

    def test_malformed_token_rejected(self):
        resp = self.client.get("/strategies", headers={"Authorization": "Bearer notajwt"})
        assert resp.status_code == 401

    def test_no_bearer_prefix_rejected(self):
        token = _make_token()
        resp = self.client.get("/strategies", headers={"Authorization": token})
        assert resp.status_code in (401, 403)

    def test_missing_sub_claim_rejected(self):
        """Token with no 'sub' claim should be rejected (user_id=None)."""
        payload = {"exp": datetime.now(timezone.utc) + timedelta(hours=1)}
        token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
        resp = self.client.get("/strategies", headers=_auth_headers(token))
        assert resp.status_code == 401


# ── Auth Helper Functions ──────────────────────────────────────────────────────

class TestAuthHelpers:
    def test_decode_valid_token_returns_user_id(self):
        import os
        os.environ["SECRET_KEY"] = SECRET_KEY
        from core.config import get_settings
        from services.gateway.middleware.auth import _decode_token
        from unittest.mock import patch
        with patch("services.gateway.middleware.auth.settings") as s:
            s.secret_key.get_secret_value.return_value = SECRET_KEY
            s.jwt_algorithm = ALGORITHM
            token = _make_token()
            result = _decode_token(token)
            assert result == USER_ID

    def test_decode_invalid_token_returns_none(self):
        from services.gateway.middleware.auth import _decode_token
        from unittest.mock import patch
        with patch("services.gateway.middleware.auth.settings") as s:
            s.secret_key.get_secret_value.return_value = SECRET_KEY
            s.jwt_algorithm = ALGORITHM
            result = _decode_token("not.a.token")
            assert result is None

    @pytest.mark.asyncio
    async def test_verify_ws_token_none_returns_none(self):
        from services.gateway.middleware.auth import verify_ws_token
        result = await verify_ws_token(None)
        assert result is None

    @pytest.mark.asyncio
    async def test_verify_ws_token_empty_string_returns_none(self):
        from services.gateway.middleware.auth import verify_ws_token
        result = await verify_ws_token("")
        assert result is None

    @pytest.mark.asyncio
    async def test_verify_ws_valid_token_returns_user_id(self):
        from services.gateway.middleware.auth import verify_ws_token
        from unittest.mock import patch
        with patch("services.gateway.middleware.auth.settings") as s:
            s.secret_key.get_secret_value.return_value = SECRET_KEY
            s.jwt_algorithm = ALGORITHM
            token = _make_token()
            result = await verify_ws_token(token)
            assert result == USER_ID


# ── Rate Limit Middleware ──────────────────────────────────────────────────────

class TestRateLimitMiddleware:
    @pytest.fixture
    def limited_app(self):
        from services.gateway.middleware.rate_limit import RateLimitMiddleware
        app = FastAPI()
        app.add_middleware(RateLimitMiddleware, requests_per_minute=3)

        @app.get("/test")
        def test_endpoint():
            return {"ok": True}

        return TestClient(app, raise_server_exceptions=False)

    def test_under_limit_passes(self, limited_app):
        resp = limited_app.get("/test")
        assert resp.status_code == 200

    def test_exactly_at_limit_still_passes(self, limited_app):
        for _ in range(3):
            resp = limited_app.get("/test")
            assert resp.status_code == 200

    def test_over_limit_returns_429(self, limited_app):
        for _ in range(3):
            limited_app.get("/test")
        # 4th request should be rate-limited
        resp = limited_app.get("/test")
        assert resp.status_code == 429

    def test_429_response_is_json(self, limited_app):
        for _ in range(3):
            limited_app.get("/test")
        resp = limited_app.get("/test")
        assert resp.status_code == 429
        data = resp.json()
        assert "detail" in data
