"""Tests for AI service FastAPI app — health and analyze endpoints."""
from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from services.ai.main import app


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


class TestHealth:
    @pytest.mark.asyncio
    async def test_health_returns_ok(self, client):
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        assert resp.json()["service"] == "ai"


class TestAnalyze:
    @pytest.mark.asyncio
    async def test_analyze_returns_queued(self, client):
        resp = await client.post("/analyze/some-strategy-id")
        assert resp.status_code == 200
        data = resp.json()
        assert data["strategy_id"] == "some-strategy-id"
        assert data["status"] == "queued"
