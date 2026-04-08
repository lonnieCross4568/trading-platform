"""
Shared async health checks for service readiness endpoints.
"""
from __future__ import annotations

from typing import Any

import redis.asyncio as aioredis
from sqlalchemy import text

from core.alerts import maybe_emit_health_alert
from core.db import AsyncSessionFactory
from services.market_data.providers.alpaca import AlpacaRESTClient


def _error_payload(exc: Exception) -> dict[str, str]:
    return {"status": "error", "reason": str(exc)}


async def check_database() -> dict[str, str]:
    try:
        async with AsyncSessionFactory() as session:
            await session.execute(text("SELECT 1"))
        return {"status": "ok"}
    except Exception as exc:
        return _error_payload(exc)


async def check_redis(redis_url: str) -> dict[str, str]:
    client = aioredis.from_url(redis_url, encoding="utf-8", decode_responses=True)
    try:
        pong = await client.ping()
        return {"status": "ok" if pong else "error"}
    except Exception as exc:
        return _error_payload(exc)
    finally:
        await client.aclose()


async def check_alpaca_data(*, paper: bool = False) -> dict[str, Any]:
    client = AlpacaRESTClient(paper=paper)
    try:
        return await client.ping_data()
    except Exception as exc:
        return {
            **_error_payload(exc),
            "circuit_breaker": client.circuit_breaker_state,
        }


async def check_alpaca_broker(*, paper: bool = False) -> dict[str, Any]:
    client = AlpacaRESTClient(paper=paper)
    try:
        return await client.ping_broker()
    except Exception as exc:
        return {
            **_error_payload(exc),
            "circuit_breaker": client.circuit_breaker_state,
        }


def aggregate_health(service: str, checks: dict[str, dict[str, Any]], **extra: Any) -> dict[str, Any]:
    failed = [name for name, payload in checks.items() if payload.get("status") == "error"]
    overall = "ok" if not failed else "degraded"
    return {
        "status": overall,
        "service": service,
        "checks": checks,
        **extra,
    }


async def finalize_health_payload(service: str, checks: dict[str, dict[str, Any]], **extra: Any) -> dict[str, Any]:
    payload = aggregate_health(service, checks, **extra)
    await maybe_emit_health_alert(payload)
    return payload
