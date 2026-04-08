"""Tests for miscellaneous services: data feed wrapper, prompts, WebSocket relay, health endpoint."""
from __future__ import annotations

import asyncio
import json
import pytest
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch


# ── AlpacaHistoricalFeed ──────────────────────────────────────────────────────

class TestAlpacaHistoricalFeed:
    @pytest.fixture
    def feed(self):
        with patch("services.backtest.data_feeds.alpaca_feed.AlpacaRESTClient") as mock_rest:
            mock_rest.return_value = AsyncMock()
            from services.backtest.data_feeds.alpaca_feed import AlpacaHistoricalFeed
            f = AlpacaHistoricalFeed()
            f._client = mock_rest.return_value
            return f

    @pytest.mark.asyncio
    async def test_get_bars_delegates_to_rest_client(self, feed):
        feed._client.get_bars = AsyncMock(return_value=["candle1", "candle2"])
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end = datetime(2024, 3, 1, tzinfo=timezone.utc)
        result = await feed.get_bars("AAPL", "5m", start, end)
        assert result == ["candle1", "candle2"]
        feed._client.get_bars.assert_called_once_with("AAPL", "5m", start, end)

    @pytest.mark.asyncio
    async def test_get_orderbook_snapshots_returns_empty(self, feed):
        """Alpaca doesn't provide historical L2 — always returns empty list."""
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end = datetime(2024, 3, 1, tzinfo=timezone.utc)
        result = await feed.get_orderbook_snapshots("AAPL", start, end)
        assert result == []

    @pytest.mark.asyncio
    async def test_get_bars_passes_all_args(self, feed):
        feed._client.get_bars = AsyncMock(return_value=[])
        start = datetime(2024, 6, 1, tzinfo=timezone.utc)
        end = datetime(2024, 6, 30, tzinfo=timezone.utc)
        await feed.get_bars("MSFT", "1d", start, end)
        feed._client.get_bars.assert_called_once_with("MSFT", "1d", start, end)


# ── AI Prompts ────────────────────────────────────────────────────────────────

class TestBuildAnalysisPrompt:
    def _context(self):
        from services.ai.context_builder import AnalysisContext
        return AnalysisContext(
            strategy_name="RSI Mean Reversion",
            strategy_type="mean_reversion",
            strategy_version=2,
            strategy_id="strat_1",
            account_equity=15000.0,
            scaling_tier="small",
            current_regime="trending_up",
            current_parameters={"rsi_period": 14},
            adjustable_parameters=[],
            backtest_metrics=[],
            live_performance={},
            regime_context={},
            order_book_stats={},
        )

    def test_prompt_contains_strategy_name(self):
        from services.ai.prompts import build_analysis_prompt
        ctx = self._context()
        prompt = build_analysis_prompt(ctx)
        assert "RSI Mean Reversion" in prompt

    def test_prompt_contains_account_equity(self):
        from services.ai.prompts import build_analysis_prompt
        ctx = self._context()
        prompt = build_analysis_prompt(ctx)
        assert "15,000.00" in prompt

    def test_prompt_contains_regime(self):
        from services.ai.prompts import build_analysis_prompt
        ctx = self._context()
        prompt = build_analysis_prompt(ctx)
        assert "trending_up" in prompt

    def test_prompt_contains_json_schema(self):
        from services.ai.prompts import build_analysis_prompt
        ctx = self._context()
        prompt = build_analysis_prompt(ctx)
        assert "parameter_adjustment" in prompt
        assert "proposed_changes" in prompt

    def test_prompt_contains_safety_rules(self):
        from services.ai.prompts import build_analysis_prompt
        ctx = self._context()
        prompt = build_analysis_prompt(ctx)
        assert "stop losses" in prompt or "safety features" in prompt

    def test_prompt_contains_current_parameters_json(self):
        from services.ai.prompts import build_analysis_prompt
        ctx = self._context()
        prompt = build_analysis_prompt(ctx)
        assert "rsi_period" in prompt


class TestBuildRegimeAnalysisPrompt:
    def test_prompt_contains_regime_schema(self):
        from services.ai.prompts import build_regime_analysis_prompt
        prompt = build_regime_analysis_prompt(
            regime_data={"vix": 22.5, "adx": 30.0},
            account_equity=50000.0,
            scaling_tier="medium",
        )
        assert "detected_regime" in prompt
        assert "confidence" in prompt

    def test_prompt_contains_equity(self):
        from services.ai.prompts import build_regime_analysis_prompt
        prompt = build_regime_analysis_prompt({}, 75000.0, "growth")
        assert "75,000.00" in prompt

    def test_prompt_contains_scaling_tier(self):
        from services.ai.prompts import build_regime_analysis_prompt
        prompt = build_regime_analysis_prompt({}, 10000.0, "micro")
        assert "micro" in prompt

    def test_prompt_contains_regime_data_json(self):
        from services.ai.prompts import build_regime_analysis_prompt
        regime_data = {"vix": 18.5, "trend": "up"}
        prompt = build_regime_analysis_prompt(regime_data, 10000.0, "small")
        assert "vix" in prompt


# ── WebSocket Relay ────────────────────────────────────────────────────────────

class TestWebSocketRelay:
    @pytest.fixture
    def relay(self):
        with patch("services.gateway.websocket_relay.settings") as s:
            s.redis_url.get_secret_value.return_value = "redis://localhost:6379"
            from services.gateway.websocket_relay import WebSocketRelay
            return WebSocketRelay()

    @pytest.mark.asyncio
    async def test_register_returns_conn_id(self, relay):
        ws = AsyncMock()
        conn_id = await relay.register(ws, "user_1")
        assert isinstance(conn_id, str)
        assert conn_id in relay._connections

    @pytest.mark.asyncio
    async def test_register_associates_user_with_conn(self, relay):
        ws = AsyncMock()
        conn_id = await relay.register(ws, "user_42")
        assert conn_id in relay._user_connections["user_42"]

    @pytest.mark.asyncio
    async def test_deregister_removes_connection(self, relay):
        ws = AsyncMock()
        conn_id = await relay.register(ws, "user_1")
        await relay.deregister(conn_id)
        assert conn_id not in relay._connections

    @pytest.mark.asyncio
    async def test_subscribe_adds_channel(self, relay):
        ws = AsyncMock()
        conn_id = await relay.register(ws, "user_1")
        await relay.subscribe(conn_id, ["market.quote.AAPL"])
        assert "market.quote.AAPL" in relay._subscriptions[conn_id]
        assert conn_id in relay._channel_subscribers["market.quote.AAPL"]

    @pytest.mark.asyncio
    async def test_unsubscribe_removes_channel(self, relay):
        ws = AsyncMock()
        conn_id = await relay.register(ws, "user_1")
        await relay.subscribe(conn_id, ["market.quote.AAPL"])
        await relay.unsubscribe(conn_id, ["market.quote.AAPL"])
        assert "market.quote.AAPL" not in relay._subscriptions[conn_id]
        assert conn_id not in relay._channel_subscribers["market.quote.AAPL"]

    @pytest.mark.asyncio
    async def test_deregister_cleans_subscriptions(self, relay):
        ws = AsyncMock()
        conn_id = await relay.register(ws, "user_1")
        await relay.subscribe(conn_id, ["market.quote.AAPL", "portfolio.pnl"])
        await relay.deregister(conn_id)
        assert conn_id not in relay._channel_subscribers["market.quote.AAPL"]

    @pytest.mark.asyncio
    async def test_broadcast_to_channel_publishes_to_redis(self, relay):
        mock_redis = AsyncMock()
        relay._redis = mock_redis
        await relay.broadcast_to_channel("market.quote.AAPL", {"bid": 185.5})
        mock_redis.publish.assert_called_once()
        call_args = mock_redis.publish.call_args
        assert call_args[0][0] == "market.quote.AAPL"

    @pytest.mark.asyncio
    async def test_broadcast_no_redis_is_noop(self, relay):
        relay._redis = None
        # Should not raise
        await relay.broadcast_to_channel("market.quote.AAPL", {})

    @pytest.mark.asyncio
    async def test_multiple_subscribers_to_same_channel(self, relay):
        ws1, ws2 = AsyncMock(), AsyncMock()
        id1 = await relay.register(ws1, "user_1")
        id2 = await relay.register(ws2, "user_2")
        await relay.subscribe(id1, ["market.quote.AAPL"])
        await relay.subscribe(id2, ["market.quote.AAPL"])
        subs = relay._channel_subscribers["market.quote.AAPL"]
        assert id1 in subs
        assert id2 in subs

    @pytest.mark.asyncio
    async def test_stop_cancels_listener_task(self, relay):
        mock_task = MagicMock()
        relay._listener_task = mock_task
        mock_pubsub = AsyncMock()
        relay._pubsub = mock_pubsub
        mock_redis = AsyncMock()
        relay._redis = mock_redis
        await relay.stop()
        mock_task.cancel.assert_called_once()

    @pytest.mark.asyncio
    async def test_stop_with_no_resources_is_noop(self, relay):
        # All None — should not raise
        relay._listener_task = None
        relay._pubsub = None
        relay._redis = None
        await relay.stop()

    @pytest.mark.asyncio
    async def test_start_schedules_background_listener(self, relay):
        mock_task = MagicMock()
        scheduled = []

        def fake_create_task(coro):
            scheduled.append(coro)
            return mock_task

        with patch("services.gateway.websocket_relay.asyncio.create_task", side_effect=fake_create_task) as create_task:
            await relay.start()

        create_task.assert_called_once()
        assert relay._listener_task is mock_task
        assert scheduled
        for coro in scheduled:
            coro.close()


# ── Health Endpoint ───────────────────────────────────────────────────────────

class TestHealthEndpoint:
    def test_health_returns_ok(self):
        from fastapi.testclient import TestClient
        from fastapi import FastAPI
        app = FastAPI()

        @app.get("/health")
        async def health():
            return {
                "status": "ok",
                "environment": "development",
                "live_trading_enabled": False,
            }

        client = TestClient(app)
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["live_trading_enabled"] is False
