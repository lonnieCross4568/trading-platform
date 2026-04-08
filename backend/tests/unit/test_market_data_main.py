"""Tests for MarketDataService — publish routing and lifecycle."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.models.entities import TickData, UnifiedCandle, UnifiedQuote
from core.models.enums import DataProvider


def _quote(symbol: str = "AAPL") -> UnifiedQuote:
    return UnifiedQuote(
        symbol=symbol,
        exchange="NYSE",
        bid_price=Decimal("150.00"),
        bid_size=Decimal("100"),
        ask_price=Decimal("150.05"),
        ask_size=Decimal("200"),
        timestamp=datetime.now(timezone.utc),
        provider=DataProvider.ALPACA,
    )


def _trade(symbol: str = "AAPL") -> TickData:
    return TickData(
        symbol=symbol,
        exchange="NYSE",
        price=Decimal("150.02"),
        size=Decimal("50"),
        timestamp=datetime.now(timezone.utc),
        provider=DataProvider.ALPACA,
    )


def _bar(symbol: str = "AAPL") -> UnifiedCandle:
    return UnifiedCandle(
        symbol=symbol,
        interval="1m",
        open=Decimal("150.00"),
        high=Decimal("150.50"),
        low=Decimal("149.80"),
        close=Decimal("150.20"),
        volume=Decimal("1000"),
        timestamp=datetime.now(timezone.utc),
        provider=DataProvider.ALPACA,
    )


@pytest.fixture
def service():
    with patch("services.market_data.main.AlpacaStreamClient"), \
         patch("services.market_data.main.settings"):
        from services.market_data.main import MarketDataService
        svc = MarketDataService()
        svc._redis = AsyncMock()
        return svc


class TestPublish:
    @pytest.mark.asyncio
    async def test_publish_quote_to_correct_channel(self, service):
        quote = _quote("AAPL")
        await service._on_quote(quote)
        service._redis.publish.assert_awaited_once()
        channel = service._redis.publish.call_args[0][0]
        assert channel == "market.quote.AAPL"

    @pytest.mark.asyncio
    async def test_publish_trade_to_correct_channel(self, service):
        trade = _trade("MSFT")
        await service._on_trade(trade)
        channel = service._redis.publish.call_args[0][0]
        assert channel == "market.trade.MSFT"

    @pytest.mark.asyncio
    async def test_publish_bar_to_correct_channel(self, service):
        bar = _bar("SPY")
        await service._on_bar(bar)
        channel = service._redis.publish.call_args[0][0]
        assert channel == "market.bar.SPY"

    @pytest.mark.asyncio
    async def test_publish_serializes_to_json(self, service):
        quote = _quote("AAPL")
        await service._on_quote(quote)
        payload_str = service._redis.publish.call_args[0][1]
        payload = json.loads(payload_str)
        assert payload["symbol"] == "AAPL"

    @pytest.mark.asyncio
    async def test_publish_swallows_redis_error(self, service):
        service._redis.publish.side_effect = RuntimeError("connection lost")
        # Should not raise
        await service._on_quote(_quote())

    @pytest.mark.asyncio
    async def test_publish_skips_when_redis_is_none(self, service):
        service._redis = None
        # Should not raise
        await service._on_quote(_quote())


class TestErrorHandler:
    @pytest.mark.asyncio
    async def test_on_error_logs_without_raising(self, service):
        with patch("services.market_data.main.dispatch_alert", new=AsyncMock(return_value={"status": "sent"})) as mock_alert:
            await service._on_error({"reason": "max_retries_exceeded"})
        mock_alert.assert_awaited_once()


class TestHealth:
    @pytest.mark.asyncio
    async def test_health_snapshot_reports_checks(self, service):
        with patch("services.market_data.main.check_redis", new=AsyncMock(return_value={"status": "ok"})), \
             patch("services.market_data.main.check_alpaca_data", new=AsyncMock(return_value={"status": "ok"})):
            service._running = True
            result = await service.health_snapshot()

        assert result["status"] == "ok"
        assert result["checks"]["alpaca_data"]["status"] == "ok"
        assert result["checks"]["equity_stream"]["status"] == "ok"

    def test_health_endpoint_returns_snapshot(self):
        from fastapi.testclient import TestClient
        from services.market_data.main import app

        with patch("services.market_data.main.MarketDataService.start", new=AsyncMock()), \
             patch("services.market_data.main.MarketDataService.stop", new=AsyncMock()), \
             patch("services.market_data.main.MarketDataService.health_snapshot", new=AsyncMock(return_value={"status": "ok", "checks": {}})):
            with TestClient(app) as client:
                resp = client.get("/health")

        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_health_endpoint_echoes_correlation_id(self):
        from fastapi.testclient import TestClient
        from services.market_data.main import app

        with patch("services.market_data.main.MarketDataService.start", new=AsyncMock()), \
             patch("services.market_data.main.MarketDataService.stop", new=AsyncMock()), \
             patch("services.market_data.main.MarketDataService.health_snapshot", new=AsyncMock(return_value={"status": "ok", "checks": {}})):
            with TestClient(app) as client:
                resp = client.get("/health", headers={"X-Correlation-ID": "md-corr-1"})

        assert resp.status_code == 200
        assert resp.headers["X-Correlation-ID"] == "md-corr-1"


class TestIdleMode:
    @pytest.mark.asyncio
    async def test_start_enters_idle_when_api_key_missing(self):
        with patch("services.market_data.main.AlpacaStreamClient"), \
             patch("services.market_data.main.settings") as mock_settings, \
             patch("services.market_data.main.aioredis"):
            mock_settings.alpaca_api_key.get_secret_value.return_value = ""
            mock_settings.redis_url.get_secret_value.return_value = "redis://localhost"
            mock_settings.alpaca_feed = "sip"

            from services.market_data.main import MarketDataService
            svc = MarketDataService()
            svc._running = True

            idle_calls = []

            async def fake_idle():
                idle_calls.append(True)
                svc._running = False  # exit after one call

            svc._idle = fake_idle
            await svc.start()

        assert idle_calls, "Service should have entered idle mode without credentials"

    @pytest.mark.asyncio
    async def test_idle_exits_when_running_set_false(self):
        with patch("services.market_data.main.AlpacaStreamClient"), \
             patch("services.market_data.main.settings"):
            from services.market_data.main import MarketDataService
            svc = MarketDataService()
            svc._running = False  # already stopped
            # Should return immediately without looping forever
            await svc._idle()
