"""Tests for gateway service health endpoint."""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from services.gateway.main import app


@pytest.mark.asyncio
async def test_health_reports_database_and_broker_checks():
    with patch("services.gateway.main.relay.start", new=AsyncMock()), \
         patch("services.gateway.main.relay.stop", new=AsyncMock()), \
         patch("services.gateway.main.check_database", new=AsyncMock(return_value={"status": "ok"})), \
         patch("services.gateway.main.check_alpaca_broker", new=AsyncMock(return_value={"status": "ok"})):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/health")

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["service"] == "gateway"
    assert data["checks"]["database"]["status"] == "ok"
    assert data["checks"]["broker"]["status"] == "ok"


@pytest.mark.asyncio
async def test_health_echoes_correlation_id_header():
    with patch("services.gateway.main.relay.start", new=AsyncMock()), \
         patch("services.gateway.main.relay.stop", new=AsyncMock()), \
         patch("services.gateway.main.check_database", new=AsyncMock(return_value={"status": "ok"})), \
         patch("services.gateway.main.check_alpaca_broker", new=AsyncMock(return_value={"status": "ok"})):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/health", headers={"X-Correlation-ID": "gw-corr-1"})

    assert resp.status_code == 200
    assert resp.headers["X-Correlation-ID"] == "gw-corr-1"
