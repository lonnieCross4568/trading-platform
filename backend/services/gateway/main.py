"""
API Gateway — FastAPI application
Handles all REST endpoints and WebSocket relay for the Angular frontend.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from sqlalchemy import text

from core.config import get_settings
from core.correlation_middleware import CorrelationIdMiddleware
from core.db import engine
from core.health import check_alpaca_broker, check_database, finalize_health_payload
from core.logging import configure_logging
from core.orm_models import (
    AlertDeliveryRow,
    LiveFillRow,
    LivePortfolioSnapshotRow,
    LiveRebalancePlanItemRow,
    LiveRebalancePlanRow,
    LiveStrategyGuardrailRow,
    UserWorkspacePreferenceRow,
)
from .live_runtime_worker import LiveRuntimeWorker
from .middleware.rate_limit import RateLimitMiddleware
from .routers import ai, auth, backtests, live, market_data, portfolio, risk, strategies
from .websocket_relay import WebSocketRelay

configure_logging("gateway")
logger = logging.getLogger(__name__)
settings = get_settings()

relay = WebSocketRelay()
live_runtime_worker = LiveRuntimeWorker()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    logger.info("%s Gateway starting...", settings.app_name)
    async with engine.begin() as conn:
        await conn.run_sync(
            LivePortfolioSnapshotRow.metadata.create_all,
            tables=[
                LivePortfolioSnapshotRow.__table__,
                LiveFillRow.__table__,
                AlertDeliveryRow.__table__,
                UserWorkspacePreferenceRow.__table__,
                LiveRebalancePlanRow.__table__,
                LiveRebalancePlanItemRow.__table__,
                LiveStrategyGuardrailRow.__table__,
            ],
        )
        await conn.execute(
            text(
                "ALTER TABLE live_strategy_guardrails "
                "ADD COLUMN IF NOT EXISTS auto_stage_rebalance_plans BOOLEAN NOT NULL DEFAULT FALSE"
            )
        )
        await conn.execute(
            text(
                "ALTER TABLE live_strategy_guardrails "
                "ADD COLUMN IF NOT EXISTS max_daily_loss_pct NUMERIC"
            )
        )
        await conn.execute(
            text(
                "ALTER TABLE live_strategy_guardrails "
                "ADD COLUMN IF NOT EXISTS max_position_size_pct NUMERIC"
            )
        )
        await conn.execute(
            text(
                "ALTER TABLE live_strategy_guardrails "
                "ADD COLUMN IF NOT EXISTS max_positions INTEGER"
            )
        )
        await conn.execute(
            text(
                "ALTER TABLE live_strategy_guardrails "
                "ADD COLUMN IF NOT EXISTS block_after_hours_equity_rebalance BOOLEAN NOT NULL DEFAULT TRUE"
            )
        )
        await conn.execute(
            text(
                "ALTER TABLE live_rebalance_plans "
                "ADD COLUMN IF NOT EXISTS queued_at TIMESTAMPTZ"
            )
        )
        await conn.execute(
            text(
                "ALTER TABLE live_rebalance_plans "
                "ADD COLUMN IF NOT EXISTS queued_for_release_at TIMESTAMPTZ"
            )
        )
        await conn.execute(
            text(
                "ALTER TABLE live_rebalance_plans "
                "ADD COLUMN IF NOT EXISTS released_at TIMESTAMPTZ"
            )
        )
        await conn.execute(
            text(
                "ALTER TABLE live_rebalance_plans "
                "ADD COLUMN IF NOT EXISTS release_error TEXT"
            )
        )
        await conn.execute(
            text(
                "ALTER TABLE alert_deliveries "
                "ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()"
            )
        )
    await relay.start()
    await live_runtime_worker.start()
    yield
    logger.info("%s Gateway shutting down...", settings.app_name)
    await live_runtime_worker.stop()
    await relay.stop()


app = FastAPI(
    title=settings.app_name,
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
app.add_middleware(CorrelationIdMiddleware)

# ── Routers ─────────────────────────────────────────────────────────────────

app.include_router(auth.router, prefix="/api/v1/auth", tags=["auth"])
app.include_router(strategies.router, prefix="/api/v1/strategies", tags=["strategies"])
app.include_router(backtests.router, prefix="/api/v1/backtests", tags=["backtests"])
app.include_router(live.router, prefix="/api/v1/live", tags=["live"])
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
    db_check, broker_check = await asyncio.gather(
        check_database(),
        check_alpaca_broker(paper=not settings.live_trading_enabled),
    )
    return await finalize_health_payload(
        "gateway",
        {
            "database": db_check,
            "broker": broker_check,
            "live_runtime_worker": live_runtime_worker.snapshot(),
        },
        environment=settings.environment,
        live_trading_enabled=settings.live_trading_enabled,
    )
