"""Tests for AI service FastAPI app — health and analyze endpoints."""
from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from services.ai.main import app


@pytest.fixture
async def client():
    from unittest.mock import AsyncMock, MagicMock

    mock_engine = MagicMock()
    mock_engine.analyze_strategy = AsyncMock(return_value=None)
    mock_engine.record_acceptance = MagicMock()
    mock_engine.record_rejection = MagicMock()
    app.state.engine = mock_engine

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c

    try:
        del app.state._state["engine"]
    except KeyError:
        pass


class TestHealth:
    @pytest.mark.asyncio
    async def test_health_returns_ok(self, client):
        from unittest.mock import AsyncMock, patch

        with patch("services.ai.main.check_database", new=AsyncMock(return_value={"status": "ok"})):
            resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        assert resp.json()["service"] == "ai"
        assert resp.json()["checks"]["database"]["status"] == "ok"

    @pytest.mark.asyncio
    async def test_health_echoes_correlation_id(self, client):
        from unittest.mock import AsyncMock, patch

        with patch("services.ai.main.check_database", new=AsyncMock(return_value={"status": "ok"})):
            resp = await client.get("/health", headers={"X-Correlation-ID": "ai-corr-1"})
        assert resp.status_code == 200
        assert resp.headers["X-Correlation-ID"] == "ai-corr-1"


class TestAnalyze:
    @pytest.mark.asyncio
    async def test_analyze_returns_queued(self, client):
        resp = await client.post("/analyze/some-strategy-id")
        assert resp.status_code == 200
        data = resp.json()
        assert data["strategy_id"] == "some-strategy-id"
        assert data["status"] == "queued"
