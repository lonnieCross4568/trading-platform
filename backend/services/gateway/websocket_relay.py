"""
WebSocket Relay — multiplexes Redis pub/sub market data to connected Angular clients.
Clients subscribe to named channels (e.g., "market.quote.AAPL")
and receive updates only for their subscribed channels.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from uuid import uuid4

import redis.asyncio as aioredis
from fastapi import WebSocket

from core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class WebSocketRelay:
    """
    Manages the fan-out of market data from Redis pub/sub
    to subscribed WebSocket clients.
    """

    def __init__(self) -> None:
        self._connections: dict[str, WebSocket] = {}
        self._user_connections: dict[str, set[str]] = defaultdict(set)  # user_id → conn_ids
        self._subscriptions: dict[str, set[str]] = defaultdict(set)     # conn_id → channels
        self._channel_subscribers: dict[str, set[str]] = defaultdict(set)  # channel → conn_ids
        self._redis: aioredis.Redis | None = None
        self._pubsub: aioredis.client.PubSub | None = None
        self._listener_task: asyncio.Task | None = None
        self._stop_event = asyncio.Event()

    async def start(self) -> None:
        """Start the Redis pub/sub listener without blocking API startup."""
        if self._listener_task and not self._listener_task.done():
            return

        self._stop_event = asyncio.Event()
        self._listener_task = asyncio.create_task(self._run_forever())
        logger.info("WebSocket relay background task scheduled")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._listener_task:
            self._listener_task.cancel()
            if isinstance(self._listener_task, asyncio.Task):
                with contextlib.suppress(asyncio.CancelledError):
                    await self._listener_task
            self._listener_task = None
        await self._close_pubsub()

    async def _run_forever(self) -> None:
        attempt = 0
        while not self._stop_event.is_set():
            try:
                await self._connect_and_listen()
                if self._stop_event.is_set():
                    break
                attempt += 1
                delay = min(
                    settings.ws_reconnect_base_delay_seconds * (2 ** (attempt - 1)),
                    settings.ws_reconnect_max_delay_seconds,
                )
                logger.warning(
                    "WebSocket relay listener exited unexpectedly; reconnecting in %.1fs",
                    delay,
                )
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                except asyncio.TimeoutError:
                    continue
            except asyncio.CancelledError:
                raise
            except Exception:
                attempt += 1
                delay = min(
                    settings.ws_reconnect_base_delay_seconds * (2 ** (attempt - 1)),
                    settings.ws_reconnect_max_delay_seconds,
                )
                logger.exception(
                    "WebSocket relay failed to connect to Redis; retrying in %.1fs",
                    delay,
                )
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                except asyncio.TimeoutError:
                    continue

    async def _connect_and_listen(self) -> None:
        self._redis = aioredis.from_url(
            settings.redis_url.get_secret_value(),
            decode_responses=True,
        )
        self._pubsub = self._redis.pubsub()

        # Subscribe to the wildcard market data channel
        await self._pubsub.psubscribe("market.*", "portfolio.*", "risk.*", "ai.*")
        logger.info("WebSocket relay started, listening on Redis pub/sub")
        try:
            await self._listen()
        finally:
            await self._close_pubsub()

    async def _close_pubsub(self) -> None:
        if self._pubsub:
            await self._pubsub.close()
            self._pubsub = None
        if self._redis:
            await self._redis.close()
            self._redis = None

    async def register(self, websocket: WebSocket, user_id: str) -> str:
        conn_id = str(uuid4())
        self._connections[conn_id] = websocket
        self._user_connections[user_id].add(conn_id)
        return conn_id

    async def deregister(self, conn_id: str) -> None:
        ws = self._connections.pop(conn_id, None)
        for channel in list(self._subscriptions.get(conn_id, set())):
            self._channel_subscribers[channel].discard(conn_id)
        self._subscriptions.pop(conn_id, None)

    async def subscribe(self, conn_id: str, channels: list[str]) -> None:
        for channel in channels:
            self._subscriptions[conn_id].add(channel)
            self._channel_subscribers[channel].add(conn_id)

    async def unsubscribe(self, conn_id: str, channels: list[str]) -> None:
        for channel in channels:
            self._subscriptions[conn_id].discard(channel)
            self._channel_subscribers[channel].discard(conn_id)

    async def broadcast_to_channel(self, channel: str, data: dict) -> None:
        """Publish to Redis — will be picked up by _listen() and forwarded to subscribers."""
        if self._redis:
            payload = json.dumps({"channel": channel, "data": data, "timestamp": datetime.now(timezone.utc).isoformat()})
            await self._redis.publish(channel, payload)

    async def _listen(self) -> None:
        """Listen for Redis pub/sub messages and fan out to subscribed clients."""
        try:
            async for message in self._pubsub.listen():
                if message["type"] not in ("message", "pmessage"):
                    continue

                channel = message["channel"]
                raw = message["data"]

                try:
                    data = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    continue

                # Wrap in the envelope the Angular frontend expects
                payload = {
                    "channel": channel,
                    "data": data,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }

                # Find all connections subscribed to this channel
                # Channel format: "market.quote.AAPL" → also check wildcard "market.quote.*"
                subscribers = set()
                subscribers.update(self._channel_subscribers.get(channel, set()))

                # Check wildcard subscriptions (e.g., "market.quote.*")
                parts = channel.split(".")
                for i in range(len(parts)):
                    wildcard = ".".join(parts[:i + 1]) + ".*"
                    subscribers.update(self._channel_subscribers.get(wildcard, set()))

                if not subscribers:
                    continue

                # Fan out to subscribers
                dead_connections = []
                for conn_id in subscribers:
                    ws = self._connections.get(conn_id)
                    if ws is None:
                        dead_connections.append(conn_id)
                        continue
                    try:
                        await ws.send_json(payload)
                    except Exception:
                        dead_connections.append(conn_id)

                for conn_id in dead_connections:
                    await self.deregister(conn_id)

        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("WebSocket relay listener error")
