"""Tests for API gateway routers — strategies, backtests, AI endpoints, auth, rate limiter."""
from __future__ import annotations

import time
import pytest
from datetime import datetime, timezone, timedelta
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from jose import jwt

from core.correlation import reset_correlation_id, set_correlation_id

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
        from unittest.mock import AsyncMock, MagicMock, patch
        import uuid as _uuid
        from fastapi import FastAPI
        from core.db import get_db
        from services.gateway.routers.backtests import router

        mock_session = MagicMock()
        mock_session.commit = AsyncMock()
        mock_session.flush = AsyncMock()
        mock_session.add = MagicMock()

        mock_ver_row = MagicMock()
        mock_ver_row.id = _uuid.uuid4()
        mock_strat_row = MagicMock()
        mock_strat_row.id = _uuid.uuid4()
        mock_execute_result = MagicMock()
        mock_execute_result.one_or_none.return_value = (mock_ver_row, mock_strat_row)
        mock_session.execute = AsyncMock(return_value=mock_execute_result)

        self.mock_job = MagicMock()
        self.mock_job.id = _uuid.uuid4()
        self.mock_job.strategy_id = _uuid.uuid4()
        self.mock_job.strategy_version_id = _uuid.uuid4()
        self.mock_job.config = {}
        self.mock_job.status = "queued"
        self.mock_job.progress_percent = 0.0
        self.mock_job.error_message = None
        self.mock_job.created_at.isoformat.return_value = "2024-01-01T00:00:00"
        self.mock_job.started_at = None
        self.mock_job.completed_at = None
        self.mock_job.user_id = _uuid.UUID("00000000-0000-0000-0000-000000000001")

        self._bt_patch = patch("services.gateway.routers.backtests.BacktestRepository")
        MockBtRepo = self._bt_patch.start()
        self.mock_bt_repo = MagicMock()
        self.mock_bt_repo.add = AsyncMock()
        self.mock_bt_repo.list_for_user = AsyncMock(return_value=[])
        self.mock_bt_repo.get_for_user = AsyncMock(return_value=None)
        self.mock_bt_repo.get_result = AsyncMock(return_value=None)
        self.mock_bt_repo.update_status = AsyncMock()
        MockBtRepo.return_value = self.mock_bt_repo

        self._strat_patch = patch("services.gateway.routers.backtests.StrategyRepository")
        MockStratRepo = self._strat_patch.start()
        MockStratRepo.return_value = MagicMock()

        self._bg_patch = patch(
            "services.gateway.routers.backtests._run_backtest_bg",
            new_callable=lambda: lambda: AsyncMock(),
        )
        self._bg_patch.start()

        app = FastAPI()
        app.include_router(router, prefix="/backtests")
        app.dependency_overrides[get_db] = lambda: mock_session
        self.client = TestClient(app, raise_server_exceptions=False)
        yield
        self._bt_patch.stop()
        self._strat_patch.stop()
        self._bg_patch.stop()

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
        from unittest.mock import AsyncMock
        self.mock_bt_repo.get_for_user = AsyncMock(return_value=self.mock_job)
        job_id = uuid4()
        resp = self.client.get(f"/backtests/{job_id}/trades", headers=_auth_headers())
        assert resp.status_code == 200
        data = resp.json()
        assert data["trades"] == []
        assert data["total"] == 0

    def test_cancel_backtest_returns_cancelled(self):
        from unittest.mock import AsyncMock
        self.mock_bt_repo.get_for_user = AsyncMock(return_value=self.mock_job)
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
        from unittest.mock import AsyncMock, MagicMock, patch
        import uuid as _uuid
        from datetime import datetime, timezone
        from fastapi import FastAPI
        from core.db import get_db
        from services.gateway.routers.ai import router

        mock_session = MagicMock()
        mock_session.commit = AsyncMock()
        mock_session.flush = AsyncMock()
        mock_session.add = MagicMock()

        # Unified DB row mock (works for both strategy and version lookups)
        self.mock_db_row = MagicMock()
        self.mock_db_row.id = _uuid.uuid4()
        self.mock_db_row.user_id = _uuid.UUID("00000000-0000-0000-0000-000000000001")
        self.mock_db_row.name = "Test"
        self.mock_db_row.type = "mean_reversion"
        self.mock_db_row.config = {}
        self.mock_db_row.parameters = None
        self.mock_db_row.version = 1
        mock_execute_result = MagicMock()
        mock_execute_result.scalar_one_or_none.return_value = self.mock_db_row
        mock_session.execute = AsyncMock(return_value=mock_execute_result)

        # Recommendation row mock
        self.mock_rec = MagicMock()
        self.mock_rec.user_id = _uuid.UUID("00000000-0000-0000-0000-000000000001")
        self.mock_rec.strategy_id = _uuid.uuid4()
        self.mock_rec.strategy_version = 1
        self.mock_rec.type = "parameter_adjustment"
        self.mock_rec.status = "pending"
        self.mock_rec.priority = "medium"
        self.mock_rec.title = "Test"
        self.mock_rec.summary = "Test summary"
        self.mock_rec.reasoning = "Test reasoning"
        self.mock_rec.evidence = {}
        self.mock_rec.proposed_changes = []
        self.mock_rec.risk_assessment = {}
        self.mock_rec.explainability = None
        self.mock_rec.rejection_reason = None
        self.mock_rec.created_at = datetime.now(timezone.utc)
        self.mock_rec.reviewed_at = None
        self.mock_rec.applied_at = None
        self.mock_rec.expires_at = None

        self._rec_patch = patch("services.gateway.routers.ai.AIRecommendationRepository")
        MockRecRepo = self._rec_patch.start()
        self.mock_rec_repo = MagicMock()
        self.mock_rec_repo.list_for_user = AsyncMock(return_value=[])
        self.mock_rec_repo.get_for_user = AsyncMock(return_value=None)
        self.mock_rec_repo.update_status = AsyncMock()

        async def _get_for_user_with_id(rec_id_arg, user_id_arg):
            self.mock_rec.id = rec_id_arg
            return self.mock_rec

        self._get_for_user_with_id = _get_for_user_with_id
        MockRecRepo.return_value = self.mock_rec_repo

        self._bt_patch = patch("services.gateway.routers.ai.BacktestRepository")
        MockBtRepo = self._bt_patch.start()
        self.mock_bt_repo = MagicMock()
        self.mock_bt_repo.list_recent_for_strategy = AsyncMock(return_value=[])
        MockBtRepo.return_value = self.mock_bt_repo

        self._httpx_patch = patch("services.gateway.routers.ai.httpx.AsyncClient")
        MockHttpx = self._httpx_patch.start()
        mock_http = MagicMock()
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)
        mock_http_resp = MagicMock()
        mock_http_resp.json.return_value = {"status": "analysis_queued"}
        mock_http_resp.raise_for_status = MagicMock()
        mock_http.post = AsyncMock(return_value=mock_http_resp)
        MockHttpx.return_value = mock_http
        self.mock_http = mock_http

        self._audit_patch = patch("services.gateway.routers.ai.persist_audit_entry", new_callable=AsyncMock)
        self.mock_persist_audit = self._audit_patch.start()

        app = FastAPI()
        app.include_router(router, prefix="/ai")
        app.dependency_overrides[get_db] = lambda: mock_session
        self.client = TestClient(app, raise_server_exceptions=False)
        yield
        self._rec_patch.stop()
        self._bt_patch.stop()
        self._httpx_patch.stop()
        self._audit_patch.stop()

    def test_trigger_analysis_returns_202(self):
        strategy_id = uuid4()
        resp = self.client.post(f"/ai/analyze/{strategy_id}", headers=_auth_headers())
        assert resp.status_code == 202
        data = resp.json()
        assert data["strategy_id"] == str(strategy_id)
        assert data["status"] == "analysis_queued"

    def test_trigger_analysis_forwards_correlation_id_header(self):
        strategy_id = uuid4()
        token = set_correlation_id("router-corr-1")
        try:
            resp = self.client.post(f"/ai/analyze/{strategy_id}", headers=_auth_headers())
        finally:
            reset_correlation_id(token)

        assert resp.status_code == 202
        forwarded = self.mock_http.post.await_args.kwargs["headers"]
        assert forwarded["X-Correlation-ID"] == "router-corr-1"

    def test_list_recommendations_returns_empty(self):
        resp = self.client.get("/ai/recommendations", headers=_auth_headers())
        assert resp.status_code == 200
        assert resp.json() == []

    def test_get_recommendation_returns_404(self):
        rec_id = uuid4()
        resp = self.client.get(f"/ai/recommendations/{rec_id}", headers=_auth_headers())
        assert resp.status_code == 404

    def test_approve_recommendation_returns_applied(self):
        from unittest.mock import AsyncMock
        self.mock_rec_repo.get_for_user = AsyncMock(
            side_effect=self._get_for_user_with_id
        )
        rec_id = uuid4()
        resp = self.client.post(f"/ai/recommendations/{rec_id}/approve", headers=_auth_headers())
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "applied"
        assert data["id"] == str(rec_id)
        self.mock_persist_audit.assert_awaited()

    def test_reject_recommendation_returns_rejected(self):
        from unittest.mock import AsyncMock
        self.mock_rec_repo.get_for_user = AsyncMock(
            side_effect=self._get_for_user_with_id
        )
        rec_id = uuid4()
        resp = self.client.post(
            f"/ai/recommendations/{rec_id}/reject",
            json={"reason": "not relevant"},
            headers=_auth_headers(),
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "rejected"
        assert data["rejection_reason"] == "not relevant"
        self.mock_persist_audit.assert_awaited()

    def test_reject_with_empty_reason(self):
        from unittest.mock import AsyncMock
        self.mock_rec_repo.get_for_user = AsyncMock(
            side_effect=self._get_for_user_with_id
        )
        rec_id = uuid4()
        resp = self.client.post(
            f"/ai/recommendations/{rec_id}/reject",
            json={},
            headers=_auth_headers(),
        )
        assert resp.status_code == 200
        assert resp.json()["rejection_reason"] is None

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
        from unittest.mock import AsyncMock, MagicMock, patch
        from fastapi import FastAPI
        from core.db import get_db
        from services.gateway.routers.strategies import router

        mock_session = MagicMock()
        mock_session.commit = AsyncMock()
        mock_session.flush = AsyncMock()

        self._strat_patch = patch("services.gateway.routers.strategies.StrategyRepository")
        MockRepo = self._strat_patch.start()
        repo = MagicMock()
        repo.list_for_user = AsyncMock(return_value=[])
        repo.get_for_user = AsyncMock(return_value=None)
        MockRepo.return_value = repo

        app = FastAPI()
        app.include_router(router, prefix="/strategies")
        app.dependency_overrides[get_db] = lambda: mock_session
        self.client = TestClient(app, raise_server_exceptions=False)
        yield
        self._strat_patch.stop()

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
