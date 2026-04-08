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
    """Return app with auth middleware bypassed and external calls mocked."""
    from unittest.mock import patch, AsyncMock, MagicMock

    app = _make_app()

    # Override the auth dependency so every request looks authenticated
    from services.gateway.middleware.auth import get_current_user
    from core.db import get_db
    app.dependency_overrides[get_current_user] = lambda: str(uuid4())
    dummy_session = MagicMock()
    dummy_session.add = MagicMock()
    dummy_session.flush = AsyncMock()
    app.dependency_overrides[get_db] = lambda: dummy_session

    # Patch AlpacaRESTClient to avoid real HTTP calls in /bars
    with patch("services.gateway.routers.market_data.AlpacaRESTClient") as MockAlpaca, \
         patch("services.gateway.routers.market_data._get_crypto_bars", new_callable=AsyncMock) as mock_crypto_bars, \
         patch("services.gateway.routers.portfolio.LiveSessionRepository") as MockSessionRepo, \
         patch("services.gateway.routers.portfolio.StrategyRepository") as MockStrategyRepo, \
         patch("services.gateway.routers.portfolio.LivePortfolioSnapshotRepository") as MockSnapshotRepo, \
         patch("services.gateway.routers.portfolio.LiveFillRepository") as MockFillRepo, \
         patch("services.gateway.routers.portfolio.persist_portfolio_snapshot", new_callable=AsyncMock), \
         patch("services.gateway.routers.portfolio._sync_session_orders_from_broker", new_callable=AsyncMock), \
         patch("services.gateway.routers.risk.LiveSessionRepository") as MockRiskSessionRepo, \
         patch("services.gateway.routers.risk.StrategyRepository") as MockRiskStrategyRepo, \
         patch("services.gateway.routers.risk.LivePortfolioSnapshotRepository") as MockRiskSnapshotRepo, \
         patch("services.gateway.routers.risk.live_router._get_or_create_guardrail_row", new_callable=AsyncMock) as mock_risk_guardrail, \
         patch("services.gateway.routers.risk.persist_audit_entry", new_callable=AsyncMock) as mock_audit:
        instance = MockAlpaca.return_value
        instance.get_bars = AsyncMock(return_value=[])
        mock_crypto_bars.return_value = []
        session_repo = MagicMock()
        session_repo.list_for_user = AsyncMock(return_value=[])
        session_repo.get_for_user = AsyncMock(return_value=None)
        MockSessionRepo.return_value = session_repo
        strategy_repo = MagicMock()
        strategy_repo.list_for_user = AsyncMock(return_value=[])
        MockStrategyRepo.return_value = strategy_repo
        snapshot_repo = MagicMock()
        snapshot_repo.list_for_session = AsyncMock(return_value=[])
        MockSnapshotRepo.return_value = snapshot_repo
        risk_session_repo = MagicMock()
        risk_session_repo.get_for_user = AsyncMock(return_value=None)
        MockRiskSessionRepo.return_value = risk_session_repo
        risk_strategy_repo = MagicMock()
        risk_strategy_repo.get_version = AsyncMock(return_value=None)
        MockRiskStrategyRepo.return_value = risk_strategy_repo
        risk_snapshot_repo = MagicMock()
        risk_snapshot_repo.list_for_session = AsyncMock(return_value=[])
        MockRiskSnapshotRepo.return_value = risk_snapshot_repo
        mock_risk_guardrail.return_value = MagicMock()
        fill_repo = MagicMock()
        fill_repo.list_for_session = AsyncMock(return_value=[])
        MockFillRepo.return_value = fill_repo
        app.state.mock_risk_audit = mock_audit
        yield app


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
    async def test_get_quote_accepts_crypto_symbol_with_slash(self, client):
        resp = await client.get("/market-data/quote/BTC/USD")
        assert resp.status_code == 200
        assert resp.json()["symbol"] == "BTC/USD"

    @pytest.mark.asyncio
    async def test_get_bars_returns_list(self, client):
        resp = await client.get("/market-data/bars/SPY")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    @pytest.mark.asyncio
    async def test_get_bars_accepts_crypto_symbol_with_slash(self, client):
        resp = await client.get("/market-data/bars/BTC/USD")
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
    async def test_get_orderbook_accepts_crypto_symbol_with_slash(self, client):
        resp = await client.get("/market-data/orderbook/BTC/USD")
        assert resp.status_code == 200
        assert resp.json()["symbol"] == "BTC/USD"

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
    async def test_get_limits_returns_404_for_unknown_session(self, client):
        session_id = uuid4()
        resp = await client.get(f"/risk/sessions/{session_id}/limits")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_update_limits_returns_404_for_unknown_session(self, client):
        payload = {
            "max_daily_loss_pct": 1.5,
            "max_position_size_pct": 5.0,
            "max_positions": 8,
        }
        resp = await client.put(f"/risk/sessions/{uuid4()}/limits", json=payload)
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_get_events_returns_404_for_unknown_session(self, client):
        resp = await client.get(f"/risk/sessions/{uuid4()}/events")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_kill_switch_returns_404_for_unknown_session(self, client):
        resp = await client.post(f"/risk/sessions/{uuid4()}/kill-switch")
        assert resp.status_code == 404
