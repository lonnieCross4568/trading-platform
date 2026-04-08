"""
Market Data Service — entry point.
Streams real-time quotes, trades, and bars from Alpaca and publishes
normalized messages to Redis channels for downstream consumers.

Channel naming convention:
  market.quote.<SYMBOL>   — UnifiedQuote
  market.trade.<SYMBOL>   — TickData
  market.bar.<SYMBOL>     — UnifiedCandle
  market.orderbook.<SYMBOL> — UnifiedOrderBook
"""
from __future__ import annotations

import asyncio
import json
import logging
import signal
import sys
from contextlib import asynccontextmanager, suppress
from typing import AsyncGenerator

import redis.asyncio as aioredis
from fastapi import FastAPI

from core.alerts import dispatch_alert
from core.config import get_settings
from core.correlation_middleware import CorrelationIdMiddleware
from core.health import check_alpaca_data, check_redis, finalize_health_payload
from core.logging import configure_logging
from core.models.entities import TickData, UnifiedCandle, UnifiedOrderBook, UnifiedQuote
from services.market_data.providers.alpaca import AlpacaStreamClient

configure_logging("market-data")
logger = logging.getLogger(__name__)
settings = get_settings()

# Default symbols to stream on startup.
# In production these are loaded from the active live sessions in PostgreSQL.
DEFAULT_EQUITY_SYMBOLS = ["AAPL", "MSFT", "NVDA", "TSLA", "SPY"]
DEFAULT_CRYPTO_SYMBOLS = ["BTC/USD", "ETH/USD"]


class MarketDataService:
    def __init__(self) -> None:
        self._redis: aioredis.Redis | None = None
        self._equity_stream = AlpacaStreamClient(stream_type="equity", feed=settings.alpaca_feed)
        self._crypto_stream = AlpacaStreamClient(stream_type="crypto")
        self._running = False

    async def start(self) -> None:
        self._redis = aioredis.from_url(
            settings.redis_url.get_secret_value(),
            encoding="utf-8",
            decode_responses=True,
        )
        self._running = True

        api_key = settings.alpaca_api_key.get_secret_value()
        if not api_key:
            logger.warning(
                "ALPACA_API_KEY is not set — market data streaming is disabled. "
                "Set credentials in .env to enable live data."
            )
            # Stay running but idle so the container doesn't restart-loop
            await self._idle()
            return

        # Register handlers
        self._equity_stream.on("quote", self._on_quote)
        self._equity_stream.on("trade", self._on_trade)
        self._equity_stream.on("bar", self._on_bar)
        self._equity_stream.on("orderbook", self._on_orderbook)
        self._equity_stream.on("stream_error", self._on_error)

        self._crypto_stream.on("quote", self._on_quote)
        self._crypto_stream.on("trade", self._on_trade)
        self._crypto_stream.on("bar", self._on_bar)
        self._crypto_stream.on("stream_error", self._on_error)

        # Subscribe to default symbols
        self._equity_stream.subscribe(DEFAULT_EQUITY_SYMBOLS)
        self._crypto_stream.subscribe(DEFAULT_CRYPTO_SYMBOLS, orderbooks=False)

        logger.info("Market data service starting...")
        await asyncio.gather(
            self._equity_stream.start(),
            self._crypto_stream.start(),
        )

    async def _idle(self) -> None:
        """Keep the process alive when credentials are not configured."""
        logger.info("Market data service running in idle mode (no credentials).")
        while self._running:
            await asyncio.sleep(60)

    async def stop(self) -> None:
        self._running = False
        await self._equity_stream.stop()
        await self._crypto_stream.stop()
        if self._redis:
            await self._redis.aclose()
        logger.info("Market data service stopped.")

    async def _publish(self, channel: str, data: object) -> None:
        if not self._redis:
            return
        try:
            if hasattr(data, "model_dump"):
                payload = json.dumps(data.model_dump(mode="json"))
            else:
                payload = json.dumps(data)
            await self._redis.publish(channel, payload)
        except Exception:
            logger.exception("Failed to publish to Redis channel %s", channel)

    async def _on_quote(self, quote: UnifiedQuote) -> None:
        await self._publish(f"market.quote.{quote.symbol}", quote)

    async def _on_trade(self, trade: TickData) -> None:
        await self._publish(f"market.trade.{trade.symbol}", trade)

    async def _on_bar(self, bar: UnifiedCandle) -> None:
        await self._publish(f"market.bar.{bar.symbol}", bar)

    async def _on_orderbook(self, book: UnifiedOrderBook) -> None:
        await self._publish(f"market.orderbook.{book.symbol}", book)

    async def _on_error(self, error: dict) -> None:
        logger.error("Stream error: %s", error)
        await dispatch_alert(
            title="market-data stream error",
            message=f"Market data stream error received: {error}",
            severity="warning",
            service="market-data",
            details=error,
            dedupe_key=f"market-data:stream-error:{error.get('reason', 'unknown')}",
        )

    async def health_snapshot(self) -> dict:
        redis_check = {"status": "disabled"}
        if self._redis is not None:
            redis_check = await check_redis(settings.redis_url.get_secret_value())

        alpaca_check = await check_alpaca_data()
        stream_checks = {
            "equity_stream": {
                "status": "ok" if self._running else "idle",
                "seconds_since_last_message": self._equity_stream.seconds_since_last_message,
            },
            "crypto_stream": {
                "status": "ok" if self._running else "idle",
                "seconds_since_last_message": self._crypto_stream.seconds_since_last_message,
            },
        }
        return await finalize_health_payload(
            "market-data",
            {
                "redis": redis_check,
                "alpaca_data": alpaca_check,
                **stream_checks,
            },
        )


def _log_task_failure(task: asyncio.Task) -> None:
    with suppress(asyncio.CancelledError):
        exc = task.exception()
        if exc is not None:
            logger.exception("Market data background task crashed", exc_info=exc)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    service = MarketDataService()
    task = asyncio.create_task(service.start())
    task.add_done_callback(_log_task_failure)
    app.state.service = service
    app.state.service_task = task
    yield
    await service.stop()
    if not task.done():
        task.cancel()
    with suppress(asyncio.CancelledError):
        await task


app = FastAPI(
    title=f"{settings.app_name} Market Data Service",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CorrelationIdMiddleware)


@app.get("/health")
async def health() -> dict:
    service: MarketDataService = app.state.service
    return await service.health_snapshot()


async def _main() -> None:
    service = MarketDataService()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: asyncio.create_task(service.stop()))

    try:
        await service.start()
    except Exception:
        logger.exception("Market data service crashed")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(_main())
