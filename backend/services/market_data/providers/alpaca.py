"""
Alpaca market data provider — WebSocket streaming + REST historical data.
Supports equities (SIP feed, included in Algo Trader Plus) and crypto.

Alpaca Algo Trader Plus plan includes:
  - SIP feed (full consolidated tape for equities)
  - Real-time Level 2 quotes
  - Benzinga news via WebSocket
  - Unlimited data subscriptions
  - Paper + live trading
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import AsyncIterator, Callable

import aiohttp
import websockets
from websockets.exceptions import ConnectionClosed

from core.alerts import dispatch_alert
from core.config import get_settings
from core.models.entities import (
    OrderBookLevel,
    TickData,
    UnifiedCandle,
    UnifiedOrderBook,
    UnifiedQuote,
)
from core.models.enums import DataProvider, OrderSide
from core.utils.retry import CircuitBreaker, CircuitState, exponential_backoff_retry

logger = logging.getLogger(__name__)
settings = get_settings()

# Alpaca message type → handler mapping
EQUITY_MSG_TYPES = {"q": "quote", "t": "trade", "b": "bar", "o": "orderbook"}
CRYPTO_MSG_TYPES = {"q": "quote", "t": "trade", "b": "bar", "o": "orderbook"}


class AlpacaStreamClient:
    """
    Manages a persistent Alpaca WebSocket stream connection.
    Handles authentication, subscription, reconnection with exponential backoff,
    and message dispatching to registered handlers.
    """

    def __init__(
        self,
        stream_type: str = "equity",    # "equity" or "crypto"
        feed: str = "sip",
    ) -> None:
        self.stream_type = stream_type
        self.feed = feed
        self._ws: websockets.WebSocketClientProtocol | None = None
        self._subscriptions: dict[str, list[str]] = {
            "trades": [],
            "quotes": [],
            "bars": [],
            "orderbooks": [],
        }
        self._handlers: dict[str, list[Callable]] = {}
        self._running = False
        self._reconnect_count = 0
        self._last_message_at: datetime = datetime.now(timezone.utc)

        if stream_type == "equity":
            self._url = f"{settings.alpaca_stream_url}/{feed}"
        else:
            self._url = settings.alpaca_crypto_stream_url

    @property
    def url(self) -> str:
        return self._url

    def on(self, event_type: str, handler: Callable) -> None:
        """Register a handler for a normalized event type."""
        self._handlers.setdefault(event_type, []).append(handler)

    def subscribe(
        self,
        symbols: list[str],
        trades: bool = True,
        quotes: bool = True,
        bars: bool = True,
        orderbooks: bool = True,
    ) -> None:
        """Queue subscriptions to be sent on connect/reconnect."""
        if trades:
            self._subscriptions["trades"].extend(symbols)
        if quotes:
            self._subscriptions["quotes"].extend(symbols)
        if bars:
            self._subscriptions["bars"].extend(symbols)
        if orderbooks and self.stream_type == "equity":
            self._subscriptions["orderbooks"].extend(symbols)

    async def start(self) -> None:
        """Start streaming with automatic reconnection."""
        self._running = True
        while self._running:
            try:
                await self._connect_and_stream()
            except Exception as exc:
                if not self._running:
                    break
                delay = min(
                    settings.ws_reconnect_base_delay_seconds * (2 ** self._reconnect_count),
                    settings.ws_reconnect_max_delay_seconds,
                )
                self._reconnect_count += 1
                logger.warning(
                    "Alpaca %s stream disconnected (%s). Reconnecting in %.1fs (attempt %d)",
                    self.stream_type, exc, delay, self._reconnect_count
                )
                if self._reconnect_count > settings.ws_reconnect_max_retries:
                    logger.error("Max reconnection attempts reached for Alpaca %s stream", self.stream_type)
                    await self._dispatch("stream_error", {"reason": "max_retries_exceeded"})
                    break
                await asyncio.sleep(delay)

    async def stop(self) -> None:
        self._running = False
        if self._ws:
            await self._ws.close()

    async def _connect_and_stream(self) -> None:
        logger.info("Connecting to Alpaca %s stream: %s", self.stream_type, self._url)
        async with websockets.connect(
            self._url,
            ping_interval=20,
            ping_timeout=30,
            close_timeout=10,
        ) as ws:
            self._ws = ws
            self._reconnect_count = 0

            # Authenticate
            auth_msg = {
                "action": "auth",
                "key": settings.alpaca_api_key.get_secret_value(),
                "secret": settings.alpaca_api_secret.get_secret_value(),
            }
            await ws.send(json.dumps(auth_msg))
            resp = json.loads(await ws.recv())
            if not any(msg.get("T") == "success" for msg in resp):
                raise ValueError(f"Alpaca authentication failed: {resp}")

            logger.info("Alpaca %s stream authenticated", self.stream_type)

            # Subscribe to configured symbols
            sub_msg = {"action": "subscribe", **self._subscriptions}
            await ws.send(json.dumps(sub_msg))

            await self._dispatch("connected", {"stream_type": self.stream_type})

            # Stream messages
            async for raw_msg in ws:
                self._last_message_at = datetime.now(timezone.utc)
                messages = json.loads(raw_msg)
                if not isinstance(messages, list):
                    messages = [messages]
                for msg in messages:
                    await self._handle_message(msg)

    async def _handle_message(self, msg: dict) -> None:
        msg_type = msg.get("T")
        if msg_type == "q":
            await self._dispatch("quote", self._normalize_quote(msg))
        elif msg_type == "t":
            await self._dispatch("trade", self._normalize_trade(msg))
        elif msg_type == "b":
            await self._dispatch("bar", self._normalize_bar(msg))
        elif msg_type == "o":
            await self._dispatch("orderbook", self._normalize_orderbook(msg))
        elif msg_type == "error":
            logger.error("Alpaca stream error: %s", msg)
            await self._dispatch("stream_error", msg)

    async def _dispatch(self, event_type: str, data: object) -> None:
        for handler in self._handlers.get(event_type, []):
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(data)
                else:
                    handler(data)
            except Exception:
                logger.exception("Handler error for event %s", event_type)

    @property
    def seconds_since_last_message(self) -> float:
        return (datetime.now(timezone.utc) - self._last_message_at).total_seconds()

    # ── Normalization ──────────────────────────────────────────────────────

    def _normalize_quote(self, msg: dict) -> UnifiedQuote:
        return UnifiedQuote(
            symbol=msg["S"],
            exchange=msg.get("ax", ""),
            bid_price=Decimal(str(msg.get("bp", "0"))),
            bid_size=Decimal(str(msg.get("bs", "0"))),
            ask_price=Decimal(str(msg.get("ap", "0"))),
            ask_size=Decimal(str(msg.get("as", "0"))),
            timestamp=datetime.fromisoformat(msg["t"].replace("Z", "+00:00")),
            provider=DataProvider.ALPACA,
        )

    def _normalize_trade(self, msg: dict) -> TickData:
        return TickData(
            symbol=msg["S"],
            exchange=msg.get("x", ""),
            price=Decimal(str(msg.get("p", "0"))),
            size=Decimal(str(msg.get("s", "0"))),
            side=None,
            timestamp=datetime.fromisoformat(msg["t"].replace("Z", "+00:00")),
            trade_id=str(msg["i"]) if msg.get("i") is not None else None,
            provider=DataProvider.ALPACA,
        )

    def _normalize_bar(self, msg: dict) -> UnifiedCandle:
        return UnifiedCandle(
            symbol=msg["S"],
            interval=msg.get("i", "1m"),
            open=Decimal(str(msg.get("o", "0"))),
            high=Decimal(str(msg.get("h", "0"))),
            low=Decimal(str(msg.get("l", "0"))),
            close=Decimal(str(msg.get("c", "0"))),
            volume=Decimal(str(msg.get("v", "0"))),
            vwap=Decimal(str(msg.get("vw", "0"))) if msg.get("vw") else None,
            trade_count=msg.get("n"),
            timestamp=datetime.fromisoformat(msg["t"].replace("Z", "+00:00")),
            provider=DataProvider.ALPACA,
        )

    def _normalize_orderbook(self, msg: dict) -> UnifiedOrderBook:
        bids = [
            OrderBookLevel(price=Decimal(str(b[0])), size=Decimal(str(b[1])))
            for b in msg.get("b", [])
        ]
        asks = [
            OrderBookLevel(price=Decimal(str(a[0])), size=Decimal(str(a[1])))
            for a in msg.get("a", [])
        ]
        return UnifiedOrderBook(
            symbol=msg["S"],
            exchange="alpaca",
            bids=sorted(bids, key=lambda x: x.price, reverse=True),
            asks=sorted(asks, key=lambda x: x.price),
            timestamp=datetime.fromisoformat(msg["t"].replace("Z", "+00:00")),
            provider=DataProvider.ALPACA,
        )


class AlpacaRESTClient:
    """
    Alpaca REST client for historical data retrieval.
    Used by the backtest engine data feeds.
    """

    def __init__(self, paper: bool = False) -> None:
        self._base = settings.alpaca_paper_base_url if paper else settings.alpaca_base_url
        self._data_base = settings.alpaca_data_url
        paper_key = settings.alpaca_paper_api_key.get_secret_value()
        paper_secret = settings.alpaca_paper_api_secret.get_secret_value()
        live_key = settings.alpaca_api_key.get_secret_value()
        live_secret = settings.alpaca_api_secret.get_secret_value()
        api_key = paper_key if paper and paper_key else live_key
        api_secret = paper_secret if paper and paper_secret else live_secret
        self._headers = {
            "APCA-API-KEY-ID": api_key,
            "APCA-API-SECRET-KEY": api_secret,
        }
        self._circuit_breaker = CircuitBreaker(
            failure_threshold=3,
            recovery_timeout=60.0,
            name=f"alpaca-rest-{'paper' if paper else 'live'}",
        )

    @staticmethod
    def _is_crypto(symbol: str) -> bool:
        """Crypto symbols on Alpaca use slash notation: BTC/USD, ETH/USD, SOL/USD."""
        return "/" in symbol

    _TIMEFRAME_ALIASES: dict[str, str] = {
        "1m": "1Min", "5m": "5Min", "15m": "15Min", "30m": "30Min",
        "1h": "1Hour", "4h": "4Hour",
        "1d": "1Day", "1D": "1Day", "1H": "1Hour",
        "day": "1Day", "hour": "1Hour", "minute": "1Min",
        "1week": "1Week", "1w": "1Week",
        "1month": "1Month", "1M": "1Month",
    }

    @classmethod
    def _normalize_timeframe(cls, timeframe: str) -> str:
        """Map shorthand timeframe codes to Alpaca's canonical format (e.g. '1D' → '1Day')."""
        return cls._TIMEFRAME_ALIASES.get(timeframe, timeframe)

    @property
    def circuit_breaker_state(self) -> str:
        return self._circuit_breaker.state.value

    def _credentials_configured(self) -> bool:
        return bool(self._headers["APCA-API-KEY-ID"] and self._headers["APCA-API-SECRET-KEY"])

    async def _request_json(
        self,
        session: aiohttp.ClientSession,
        endpoint: str,
        *,
        params: dict | None = None,
    ) -> dict:
        if not self._circuit_breaker.call_allowed():
            raise RuntimeError(
                f"Alpaca REST circuit breaker is open for {self._circuit_breaker.name}; "
                "calls are halted pending recovery timeout"
            )

        try:
            async with session.get(endpoint, params=params) as resp:
                resp.raise_for_status()
                data = await resp.json()
        except Exception as exc:
            previous_state = self._circuit_breaker.state
            self._circuit_breaker.record_failure()
            if self._circuit_breaker.state == CircuitState.OPEN:
                logger.critical(
                    "Alpaca REST circuit breaker OPEN for %s after repeated failures; "
                    "halting outbound API calls",
                    self._circuit_breaker.name,
                )
                if previous_state != CircuitState.OPEN:
                    await dispatch_alert(
                        title="alpaca REST circuit breaker opened",
                        message=(
                            f"Alpaca REST circuit breaker opened for {self._circuit_breaker.name} "
                            f"after repeated failures: {exc}"
                        ),
                        severity="critical",
                        service="alpaca-rest",
                        details={"endpoint": endpoint, "error": str(exc)},
                        dedupe_key=f"alpaca-rest:{self._circuit_breaker.name}:open",
                    )
            logger.warning("Alpaca REST request failed for %s: %s", endpoint, exc)
            raise

        previous_state = self._circuit_breaker.state
        self._circuit_breaker.record_success()
        if previous_state in {CircuitState.OPEN, CircuitState.HALF_OPEN} and self._circuit_breaker.state == CircuitState.CLOSED:
            await dispatch_alert(
                title="alpaca REST circuit breaker recovered",
                message=f"Alpaca REST circuit breaker recovered for {self._circuit_breaker.name}",
                severity="info",
                service="alpaca-rest",
                details={"endpoint": endpoint},
                dedupe_key=f"alpaca-rest:{self._circuit_breaker.name}:recovered",
            )
        return data

    async def ping_data(self) -> dict[str, object]:
        if not self._credentials_configured():
            return {"status": "disabled", "reason": "credentials_missing"}

        endpoint = f"{self._data_base}/v1beta1/news"
        async with aiohttp.ClientSession(headers=self._headers) as session:
            await self._request_json(session, endpoint, params={"limit": 1})
        return {"status": "ok", "circuit_breaker": self.circuit_breaker_state}

    async def ping_broker(self) -> dict[str, object]:
        if not self._credentials_configured():
            return {"status": "disabled", "reason": "credentials_missing"}

        endpoint = f"{self._base}/v2/account"
        async with aiohttp.ClientSession(headers=self._headers) as session:
            account = await self._request_json(session, endpoint)
        return {
            "status": "ok",
            "account_status": account.get("status", "unknown"),
            "circuit_breaker": self.circuit_breaker_state,
        }

    async def get_bars(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
        feed: str = "sip",
        limit: int = 10000,
    ) -> list[UnifiedCandle]:
        """Fetch historical OHLCV bars for equities or crypto."""
        timeframe = self._normalize_timeframe(timeframe)
        if self._is_crypto(symbol):
            # Alpaca crypto endpoint uses /v1beta3/crypto/us/bars
            # symbol passed as a query param, not a path segment
            endpoint = f"{self._data_base}/v1beta3/crypto/us/bars"
            params: dict = {
                "symbols": symbol,
                "timeframe": timeframe,
                "start": start.isoformat(),
                "end": end.isoformat(),
                "limit": limit,
            }
        else:
            endpoint = f"{self._data_base}/v2/stocks/{symbol}/bars"
            params = {
                "timeframe": timeframe,
                "start": start.isoformat(),
                "end": end.isoformat(),
                "feed": feed,
                "limit": limit,
                "adjustment": "all",  # split/dividend adjusted
            }

        candles = []
        async with aiohttp.ClientSession(headers=self._headers) as session:
            while True:
                data = await self._request_json(session, endpoint, params=params)

                if self._is_crypto(symbol):
                    # Crypto response: {"bars": {"BTC/USD": [{...}, ...]}, ...}
                    bars = (data.get("bars") or {}).get(symbol) or []
                else:
                    bars = data.get("bars") or []

                for bar in bars:
                    candles.append(UnifiedCandle(
                        symbol=symbol,
                        interval=timeframe,
                        open=Decimal(str(bar["o"])),
                        high=Decimal(str(bar["h"])),
                        low=Decimal(str(bar["l"])),
                        close=Decimal(str(bar["c"])),
                        volume=Decimal(str(bar["v"])),
                        vwap=Decimal(str(bar.get("vw", bar["c"]))),
                        trade_count=bar.get("n"),
                        timestamp=datetime.fromisoformat(bar["t"].replace("Z", "+00:00")),
                        provider=DataProvider.ALPACA,
                    ))
                next_token = data.get("next_page_token")
                if not next_token:
                    break
                params["page_token"] = next_token
        return candles

    async def get_quotes(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
        limit: int = 10000,
    ) -> list[UnifiedQuote]:
        """Fetch historical NBBO quotes."""
        endpoint = f"{self._data_base}/v2/stocks/{symbol}/quotes"
        params = {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "feed": settings.alpaca_feed,
            "limit": limit,
        }
        quotes = []
        async with aiohttp.ClientSession(headers=self._headers) as session:
            data = await self._request_json(session, endpoint, params=params)
            for q in data.get("quotes", []):
                quotes.append(UnifiedQuote(
                    symbol=symbol,
                    exchange=q.get("ax", ""),
                    bid_price=Decimal(str(q.get("bp", "0"))),
                    bid_size=Decimal(str(q.get("bs", "0"))),
                    ask_price=Decimal(str(q.get("ap", "0"))),
                    ask_size=Decimal(str(q.get("as", "0"))),
                    timestamp=datetime.fromisoformat(q["t"].replace("Z", "+00:00")),
                    provider=DataProvider.ALPACA,
                ))
        return quotes

    async def get_news(
        self,
        symbols: list[str] | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 50,
    ) -> list[dict]:
        """Fetch news items (Benzinga-powered, included in Algo Trader Plus)."""
        endpoint = f"{self._data_base}/v1beta1/news"
        params: dict = {"limit": limit}
        if symbols:
            params["symbols"] = ",".join(symbols)
        if start:
            params["start"] = start.isoformat()
        if end:
            params["end"] = end.isoformat()

        async with aiohttp.ClientSession(headers=self._headers) as session:
            return await self._request_json(session, endpoint, params=params)
