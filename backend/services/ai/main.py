"""
AI Service — FastAPI application.
Exposes internal endpoints consumed by the API gateway for AI analysis
and recommendation generation via Claude.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, AsyncGenerator

from fastapi import FastAPI
from pydantic import BaseModel
from sqlalchemy import select

from core.audit import make_audit_entry, persist_audit_entry
from core.config import get_settings
from core.correlation_middleware import CorrelationIdMiddleware
from core.health import check_database, finalize_health_payload
from core.logging import configure_logging
from core.db import AsyncSessionFactory
from core.models.entities import AIRecommendation
from core.orm_models import AIRecommendationRow, StrategyRow, StrategyVersionRow
from core.repositories.ai_recommendation_repository import AIRecommendationRepository
from .recommendation_engine import AIRecommendationEngine

# Recommendation types that are safe to auto-apply without human review.
# strategy_pause, new_signal, and symbol_change always require explicit approval.
_AUTO_APPLY_TYPES = {"parameter_adjustment", "risk_rule_change"}

configure_logging("ai")
logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    logger.info("AI service starting — initialising recommendation engine...")
    app.state.engine = AIRecommendationEngine()
    yield
    logger.info("AI service shutting down...")


app = FastAPI(
    title=f"{settings.app_name} — AI Service",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.environment != "production" else None,
    redoc_url=None,
)
app.add_middleware(CorrelationIdMiddleware)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _apply_dot_path(config: dict, path: str, value: object) -> None:
    """Set a nested config value using dot-notation path, mutating config in place."""
    keys = path.split(".")
    node = config
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], dict):
            node[key] = {}
        node = node[key]
    node[keys[-1]] = value


async def _auto_apply_recommendation(row: AIRecommendationRow) -> None:
    """
    Immediately apply a recommendation's proposed parameter changes by creating
    a new strategy version. Only called when AI_AUTO_APPLY_ENABLED=true and the
    recommendation type is in _AUTO_APPLY_TYPES.
    """
    async with AsyncSessionFactory() as session:
        ver_result = await session.execute(
            select(StrategyVersionRow)
            .where(StrategyVersionRow.strategy_id == row.strategy_id)
            .order_by(StrategyVersionRow.version.desc())
            .limit(1)
        )
        current_version = ver_result.scalar_one_or_none()
        if not current_version:
            logger.warning(
                "Auto-apply skipped: no strategy version found for strategy %s", row.strategy_id
            )
            return

        new_config = copy.deepcopy(current_version.config)
        for change in row.proposed_changes or []:
            param = change.get("parameter") if isinstance(change, dict) else None
            value = change.get("proposed_value") if isinstance(change, dict) else None
            if param and value is not None:
                _apply_dot_path(new_config, param, value)

        config_hash = hashlib.sha256(
            json.dumps(new_config, sort_keys=True).encode()
        ).hexdigest()
        new_version = StrategyVersionRow(
            id=uuid.uuid4(),
            strategy_id=row.strategy_id,
            version=current_version.version + 1,
            config=new_config,
            parameters=current_version.parameters,
            created_by=row.user_id,
            change_summary=f"AI auto-applied: {row.title}",
            config_hash=config_hash,
        )
        session.add(new_version)
        await session.flush()

        strat_result = await session.execute(
            select(StrategyRow).where(StrategyRow.id == row.strategy_id)
        )
        strat = strat_result.scalar_one_or_none()
        if strat:
            strat.current_version_id = new_version.id

        now = datetime.now(timezone.utc)
        repo = AIRecommendationRepository(session)
        await repo.update_status(row.id, "applied", applied_at=now, reviewed_at=now)
        await persist_audit_entry(
            session,
            make_audit_entry(
                user_id=row.user_id,
                entity_type="ai_recommendation",
                entity_id=str(row.id),
                action="recommendation_auto_applied",
                old_value={
                    "status": row.status,
                    "strategy_version": current_version.version,
                },
                new_value={
                    "status": "applied",
                    "strategy_version": current_version.version + 1,
                    "new_version_id": str(new_version.id),
                    "proposed_changes": row.proposed_changes,
                },
                service="ai",
            ),
        )
        await session.commit()

        logger.info(
            "Auto-applied recommendation %s to strategy %s — created version %d",
            row.id, row.strategy_id, new_version.version,
        )


# ── Request models ────────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    strategy_config: dict[str, Any] = {}
    user_id: str = ""
    backtest_results: list[dict[str, Any]] = []
    live_performance: dict[str, Any] = {}
    force: bool = False
    no_auto_apply: bool = False  # Loop passes True so it controls apply itself


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health() -> dict:
    (db_check,) = await asyncio.gather(check_database())
    return await finalize_health_payload("ai", {"database": db_check})


@app.post("/analyze/{strategy_id}")
async def analyze_strategy(strategy_id: str, body: AnalyzeRequest | None = None) -> dict:
    """
    Run AI analysis for a strategy. Persists recommendation to DB if generated.
    Returns status=completed with recommendation_id, or status=skipped.
    """
    engine: AIRecommendationEngine = app.state.engine
    if body is None:
        body = AnalyzeRequest()

    recommendation: AIRecommendation | None = await engine.analyze_strategy(
        strategy_id=strategy_id,
        strategy_config=body.strategy_config,
        user_id=body.user_id,
        backtest_results=body.backtest_results or None,
        live_performance=body.live_performance or None,
        force=body.force,
    )

    if recommendation is None:
        return {"strategy_id": strategy_id, "status": "queued", "reason": "cooldown_or_rate_limit"}

    # Persist to DB
    row = AIRecommendationRow(
        id=recommendation.id,
        user_id=uuid.UUID(str(recommendation.user_id)),
        strategy_id=uuid.UUID(str(recommendation.strategy_id)),
        strategy_version=recommendation.strategy_version,
        type=recommendation.type.value,
        status=recommendation.status.value,
        priority=recommendation.priority,
        title=recommendation.title,
        summary=recommendation.summary,
        reasoning=recommendation.reasoning,
        evidence=recommendation.evidence,
        proposed_changes=[c.model_dump(mode="json") for c in recommendation.proposed_changes],
        risk_assessment=recommendation.risk_assessment,
        explainability=recommendation.explainability,
        expires_at=recommendation.expires_at,
    )

    async with AsyncSessionFactory() as session:
        repo = AIRecommendationRepository(session)
        await repo.expire_pending_for_strategy(uuid.UUID(str(recommendation.strategy_id)))
        await repo.save(row)
        await session.commit()

    logger.info(
        "Persisted recommendation %s for strategy %s (type: %s)",
        row.id, strategy_id, row.type,
    )

    if settings.ai_auto_apply_enabled and not body.no_auto_apply and row.type in _AUTO_APPLY_TYPES and row.proposed_changes:
        logger.info("Auto-apply enabled — applying recommendation %s immediately", row.id)
        try:
            await _auto_apply_recommendation(row)
        except Exception:
            logger.exception(
                "Auto-apply failed for recommendation %s — recommendation remains in DB as pending",
                row.id,
            )

    return {
        "strategy_id": strategy_id,
        "status": "completed",
        "recommendation_id": str(row.id),
    }


@app.post("/internal/record-acceptance/{strategy_id}")
async def record_acceptance(strategy_id: str) -> dict:
    """Internal: reset rejection counter when user approves a recommendation."""
    engine: AIRecommendationEngine = app.state.engine
    engine.record_acceptance(strategy_id)
    return {"strategy_id": strategy_id, "status": "ok"}


@app.post("/internal/record-rejection/{strategy_id}")
async def record_rejection(strategy_id: str) -> dict:
    """Internal: increment rejection counter when user dismisses a recommendation."""
    engine: AIRecommendationEngine = app.state.engine
    engine.record_rejection(strategy_id)
    return {"strategy_id": strategy_id, "status": "ok"}
