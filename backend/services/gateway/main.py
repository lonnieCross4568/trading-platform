"""
API Gateway — FastAPI application
Handles all REST endpoints and WebSocket relay for the Angular frontend.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from core.config import get_settings
from .middleware.rate_limit import RateLimitMiddleware
from .routers import ai, auth, backtests, market_data, portfolio, risk, strategies
from .websocket_relay import WebSocketRelay

logger = logging.getLogger(__name__)
settings = get_settings()

relay = WebSocketRelay()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    logger.info("AlgoTrade AI Gateway starting...")
    await relay.start()
    yield
    logger.info("AlgoTrade AI Gateway shutting down...")
    await relay.stop()


app = FastAPI(
    title="AlgoTrade AI",
    description="Production algorithmic trading platform API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/api/docs" if settings.environment != "production" else None,
    redoc_url=None,
)

# ── Middleware ──────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.environment == "development" else ["https://your-app.azurestaticapps.net"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(RateLimitMiddleware, requests_per_minute=300)

# ── Routers ─────────────────────────────────────────────────────────────────

app.include_router(auth.router, prefix="/api/v1/auth", tags=["auth"])
app.include_router(strategies.router, prefix="/api/v1/strategies", tags=["strategies"])
app.include_router(backtests.router, prefix="/api/v1/backtests", tags=["backtests"])
app.include_router(market_data.router, prefix="/api/v1/market-data", tags=["market-data"])
app.include_router(portfolio.router, prefix="/api/v1/portfolio", tags=["portfolio"])
app.include_router(risk.router, prefix="/api/v1/risk", tags=["risk"])
app.include_router(ai.router, prefix="/api/v1/ai", tags=["ai"])


# ── WebSocket Endpoint ───────────────────────────────────────────────────────

from fastapi import WebSocket, WebSocketDisconnect  # noqa: E402
from .middleware.auth import verify_ws_token         # noqa: E402


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """
    Multiplexed WebSocket endpoint for the Angular frontend.
    Client sends subscribe/unsubscribe messages to control what data flows.

    Message protocol:
      Client → Server: {"action": "subscribe", "channels": ["market.quote.AAPL", ...]}
      Client → Server: {"action": "unsubscribe", "channels": ["market.quote.AAPL"]}
      Server → Client: {"channel": "market.quote.AAPL", "data": {...}, "timestamp": "..."}
    """
    import json
    from datetime import datetime, timezone

    # Validate JWT from query param or header
    token = websocket.query_params.get("token")
    user_id = await verify_ws_token(token)
    if not user_id:
        await websocket.close(code=4001, reason="Unauthorized")
        return

    await websocket.accept()
    connection_id = await relay.register(websocket, user_id)
    logger.info("WebSocket connected: user=%s, conn=%s", user_id, connection_id)

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            action = msg.get("action")

            if action == "subscribe":
                channels = msg.get("channels", [])
                await relay.subscribe(connection_id, channels)
                await websocket.send_json({
                    "type": "subscribed",
                    "channels": channels,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })

            elif action == "unsubscribe":
                channels = msg.get("channels", [])
                await relay.unsubscribe(connection_id, channels)

            elif action == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("WebSocket error for connection %s", connection_id)
    finally:
        await relay.deregister(connection_id)
        logger.info("WebSocket disconnected: conn=%s", connection_id)


# ── Health Check ──────────────────────────────────────────────────────────────

@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "environment": settings.environment,
        "live_trading_enabled": settings.live_trading_enabled,
    }
