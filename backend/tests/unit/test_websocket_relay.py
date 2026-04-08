"""Unit tests for WebSocketRelay._listen() message wrapping."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class TestRelayMessageEnvelope:
    """Verify that the relay wraps raw Redis data into {channel, data, timestamp}."""

    def _make_relay(self):
        from services.gateway.websocket_relay import WebSocketRelay
        relay = WebSocketRelay()
        return relay

    @pytest.mark.asyncio
    async def test_listen_wraps_message_with_channel_and_timestamp(self):
        """Redis publishes raw model JSON; relay must forward as {channel, data, timestamp}."""
        relay = self._make_relay()

        raw_quote = {
            "symbol": "AAPL",
            "bid_price": "150.00",
            "ask_price": "150.05",
            "timestamp": "2024-01-01T10:00:00+00:00",
            "provider": "alpaca",
        }

        # Register a fake WebSocket
        ws = MagicMock()
        ws.send_json = AsyncMock()

        conn_id = "test-conn-1"
        relay._connections[conn_id] = ws
        relay._subscriptions[conn_id] = {"market.quote.AAPL"}
        relay._channel_subscribers["market.quote.AAPL"] = {conn_id}

        # Simulate a pmessage from Redis
        message = {
            "type": "pmessage",
            "pattern": "market.*",
            "channel": "market.quote.AAPL",
            "data": json.dumps(raw_quote),
        }

        # Patch the pubsub to yield our message then stop
        async def fake_listen():
            yield message

        relay._pubsub = MagicMock()
        relay._pubsub.listen = fake_listen

        await relay._listen()

        ws.send_json.assert_awaited_once()
        sent = ws.send_json.call_args[0][0]
        assert sent["channel"] == "market.quote.AAPL"
        assert sent["data"] == raw_quote
        assert "timestamp" in sent

    @pytest.mark.asyncio
    async def test_listen_ignores_non_data_message_types(self):
        """subscribe/psubscribe confirmation messages must be ignored."""
        relay = self._make_relay()

        ws = MagicMock()
        ws.send_json = AsyncMock()

        message = {
            "type": "subscribe",
            "channel": "market.quote.AAPL",
            "data": 1,
        }

        async def fake_listen():
            yield message

        relay._pubsub = MagicMock()
        relay._pubsub.listen = fake_listen

        await relay._listen()
        ws.send_json.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_listen_skips_invalid_json(self):
        """Malformed JSON must be silently dropped, not crash the listener."""
        relay = self._make_relay()

        ws = MagicMock()
        ws.send_json = AsyncMock()
        relay._connections["c1"] = ws
        relay._subscriptions["c1"] = {"market.quote.AAPL"}
        relay._channel_subscribers["market.quote.AAPL"] = {"c1"}

        async def fake_listen():
            yield {"type": "pmessage", "channel": "market.quote.AAPL", "data": "not-json{{"}

        relay._pubsub = MagicMock()
        relay._pubsub.listen = fake_listen

        await relay._listen()
        ws.send_json.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_run_forever_retries_after_connect_failure(self):
        relay = self._make_relay()
        relay._connect_and_listen = AsyncMock(side_effect=RuntimeError("redis dns not ready"))

        async def fake_wait_for(awaitable, timeout):
            awaitable.close()
            relay._stop_event.set()
            return None

        with patch("services.gateway.websocket_relay.asyncio.wait_for", side_effect=fake_wait_for):
            await relay._run_forever()

        relay._connect_and_listen.assert_awaited_once()


class TestAlpacaNormalizeTradeId:
    """Verify that integer trade_id from Alpaca is cast to str."""

    def _make_client(self):
        with patch("services.market_data.providers.alpaca.settings") as s:
            s.alpaca_stream_url = "wss://stream.data.alpaca.markets/v2"
            s.alpaca_crypto_stream_url = "wss://stream.data.alpaca.markets/v1beta3/crypto/us"
            from services.market_data.providers.alpaca import AlpacaStreamClient
            client = AlpacaStreamClient.__new__(AlpacaStreamClient)
            client.stream_type = "equity"
            client.feed = "sip"
            return client

    def test_integer_trade_id_is_cast_to_str(self):
        from services.market_data.providers.alpaca import AlpacaStreamClient
        client = AlpacaStreamClient.__new__(AlpacaStreamClient)
        client.stream_type = "equity"

        msg = {
            "T": "t",
            "S": "AAPL",
            "x": "NYSE",
            "p": "150.50",
            "s": "100",
            "t": "2024-01-01T10:00:00Z",
            "i": 2268937448535838402,  # integer — the Alpaca bug
        }
        result = client._normalize_trade(msg)
        assert result.trade_id == "2268937448535838402"
        assert isinstance(result.trade_id, str)

    def test_none_trade_id_stays_none(self):
        from services.market_data.providers.alpaca import AlpacaStreamClient
        client = AlpacaStreamClient.__new__(AlpacaStreamClient)
        client.stream_type = "equity"

        msg = {
            "T": "t",
            "S": "AAPL",
            "x": "NYSE",
            "p": "150.50",
            "s": "100",
            "t": "2024-01-01T10:00:00Z",
            # no "i" key
        }
        result = client._normalize_trade(msg)
        assert result.trade_id is None
