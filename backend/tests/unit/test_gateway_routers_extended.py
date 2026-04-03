"""Tests for market_data, portfolio, and risk gateway routers."""
from __future__ import annotations

from unittest.mock import patch
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient


def _make_app():
    """Build a minimal FastAPI app with all three routers mounted."""
    from fastapi import FastAPI
    from services.gateway.routers import market_data, portfolio, risk

    app = FastAPI()
    app.include_router(market_data.router, prefix="/market-data")
    app.include_router(portfolio.router, prefix="/portfolio")
    app.include_router(risk.router, prefix="/risk")
    return app


@pytest.fixture
def authed_app():
    """Return (app, client factory) with auth middleware bypassed."""
    app = _make_app()

    # Override the auth dependency so every request looks authenticated
    from services.gateway.middleware.auth import get_current_user
    app.dependency_overrides[get_current_user] = lambda: str(uuid4())
    return app


@pytest.fixture
async def client(authed_app):
    async with AsyncClient(
        transport=ASGITransport(app=authed_app), base_url="http://test"
    ) as c:
        yield c


# ── Market Data ───────────────────────────────────────────────────────────────

class TestMarketDataRouter:
    @pytest.mark.asyncio
    async def test_get_quote_returns_symbol(self, client):
        resp = await client.get("/market-data/quote/aapl")
        assert resp.status_code == 200
        assert resp.json()["symbol"] == "AAPL"

    @pytest.mark.asyncio
    async def test_get_bars_returns_list(self, client):
        resp = await client.get("/market-data/bars/SPY")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    @pytest.mark.asyncio
    async def test_get_bars_respects_limit(self, client):
        resp = await client.get("/market-data/bars/SPY?limit=500")
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_get_bars_rejects_invalid_limit(self, client):
        resp = await client.get("/market-data/bars/SPY?limit=9999")
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_get_orderbook_returns_symbol(self, client):
        resp = await client.get("/market-data/orderbook/BTC-USD")
        assert resp.status_code == 200
        assert resp.json()["symbol"] == "BTC-USD"

    @pytest.mark.asyncio
    async def test_search_symbols_returns_list(self, client):
        resp = await client.get("/market-data/symbols?q=aapl")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)


# ── Portfolio ─────────────────────────────────────────────────────────────────

class TestPortfolioRouter:
    @pytest.mark.asyncio
    async def test_summary_returns_zeros(self, client):
        resp = await client.get("/portfolio/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert "total_equity" in data
        assert "num_positions" in data

    @pytest.mark.asyncio
    async def test_positions_returns_list(self, client):
        resp = await client.get(f"/portfolio/sessions/{uuid4()}/positions")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    @pytest.mark.asyncio
    async def test_snapshots_returns_list(self, client):
        resp = await client.get(f"/portfolio/sessions/{uuid4()}/snapshots")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    @pytest.mark.asyncio
    async def test_trades_returns_list(self, client):
        resp = await client.get(f"/portfolio/sessions/{uuid4()}/trades")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)


# ── Risk ──────────────────────────────────────────────────────────────────────

class TestRiskRouter:
    @pytest.mark.asyncio
    async def test_get_limits_returns_session_id(self, client):
        session_id = uuid4()
        resp = await client.get(f"/risk/sessions/{session_id}/limits")
        assert resp.status_code == 200
        assert resp.json()["session_id"] == str(session_id)

    @pytest.mark.asyncio
    async def test_update_limits_returns_updated_values(self, client):
        payload = {
            "max_daily_loss_pct": 1.5,
            "max_position_size_pct": 5.0,
            "max_positions": 8,
        }
        resp = await client.put(f"/risk/sessions/{uuid4()}/limits", json=payload)
        assert resp.status_code == 200
        assert resp.json()["max_daily_loss_pct"] == 1.5

    @pytest.mark.asyncio
    async def test_get_events_returns_list(self, client):
        resp = await client.get(f"/risk/sessions/{uuid4()}/events")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    @pytest.mark.asyncio
    async def test_kill_switch_blocked_when_live_trading_disabled(self, authed_app):
        with patch("services.gateway.routers.risk.settings") as mock_settings:
            mock_settings.live_trading_enabled = False
            async with AsyncClient(
                transport=ASGITransport(app=authed_app), base_url="http://test"
            ) as c:
                resp = await c.post(f"/risk/sessions/{uuid4()}/kill-switch")
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_kill_switch_allowed_when_live_trading_enabled(self, authed_app):
        with patch("services.gateway.routers.risk.settings") as mock_settings:
            mock_settings.live_trading_enabled = True
            async with AsyncClient(
                transport=ASGITransport(app=authed_app), base_url="http://test"
            ) as c:
                resp = await c.post(f"/risk/sessions/{uuid4()}/kill-switch")
        assert resp.status_code == 200
        assert resp.json()["status"] == "kill_switch_triggered"
