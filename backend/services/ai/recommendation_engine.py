"""
AI Recommendation Engine — uses Claude API to analyze strategy performance
and generate actionable, bounded parameter adjustment recommendations.

Safety model:
  - All recommendations are PENDING by default
  - Auto-apply requires explicit user opt-in with per-session daily limits
  - Parameter changes are bounded by strategy parameter min/max definitions
  - No single recommendation changes more than MAX_PARAMS_PER_RECOMMENDATION parameters
  - Consecutive rejections trigger a cooldown period
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

import anthropic

from core.config import get_settings
from core.models.entities import (
    AIRecommendation,
    ParameterChange,
)
from core.models.enums import RecommendationStatus, RecommendationType
from .context_builder import AnalysisContext, ContextBuilder
from .prompts import build_analysis_prompt
from .response_parser import RecommendationParser

logger = logging.getLogger(__name__)
settings = get_settings()

MAX_PARAMS_PER_RECOMMENDATION = 3
MAX_PARAM_CHANGE_PCT = 50.0    # Hard limit: no single param changes by more than 50%


class AIRecommendationEngine:
    """
    Orchestrates the full recommendation lifecycle:
      1. Build analysis context
      2. Call Claude API
      3. Parse + validate response
      4. Store recommendation as PENDING
      5. Notify user for review
    """

    def __init__(self) -> None:
        self._client = anthropic.Anthropic(
            api_key=settings.anthropic_api_key.get_secret_value()
        )
        self._parser = RecommendationParser()
        self._context_builder = ContextBuilder()
        self._cooldown_tracker: dict[str, datetime] = {}  # strategy_id → last recommendation time
        self._rejection_tracker: dict[str, int] = {}  # strategy_id → consecutive rejections

    async def analyze_strategy(
        self,
        strategy_id: str,
        strategy_config: dict[str, Any],
        user_id: str,
        backtest_results: list[dict[str, Any]] | None = None,
        live_performance: dict[str, Any] | None = None,
        force: bool = False,
    ) -> AIRecommendation | None:
        """
        Trigger a full AI analysis for a strategy.
        Returns a new recommendation or None if cooldown/rate limit applies.
        """
        # Cooldown check
        if not force and self._is_in_cooldown(strategy_id):
            logger.info("Strategy %s is in AI recommendation cooldown", strategy_id)
            return None

        # Build context
        context = self._context_builder.build(
            strategy_id=strategy_id,
            strategy_config=strategy_config,
            backtest_results=backtest_results or [],
            live_performance=live_performance or {},
        )

        # Build prompt
        prompt = build_analysis_prompt(context)

        # Call Claude
        try:
            raw_response = await self._call_claude(prompt)
        except Exception as exc:
            logger.error("Claude API call failed for strategy %s: %s", strategy_id, exc)
            return None

        # Parse response
        try:
            parsed = self._parser.parse(raw_response, strategy_config)
        except Exception as exc:
            logger.error("Failed to parse AI response for strategy %s: %s", strategy_id, exc)
            return None

        if not parsed:
            return None

        # Validate parameter changes
        validated_changes = self._validate_changes(parsed.get("proposed_changes", []), strategy_config)
        if not validated_changes and parsed.get("proposed_changes"):
            logger.warning(
                "All proposed changes were out of bounds for strategy %s — keeping recommendation without changes",
                strategy_id,
            )

        # Build recommendation entity
        recommendation = AIRecommendation(
            user_id=user_id,  # type: ignore
            strategy_id=strategy_id,  # type: ignore
            strategy_version=strategy_config.get("version", 1),
            type=RecommendationType(parsed["type"]),
            status=RecommendationStatus.PENDING,
            priority=parsed.get("priority", "medium"),
            title=parsed["title"],
            summary=parsed["summary"],
            reasoning=parsed["reasoning"],
            evidence=parsed.get("evidence", {}),
            proposed_changes=validated_changes,
            risk_assessment=parsed.get("risk_assessment", {}),
            explainability={
                "primary_driver": parsed.get("primary_driver", ""),
                "confidence": parsed.get("confidence", 0.5),
                "model": settings.ai_model_analysis,
                "context_tokens_used": len(prompt) // 4,  # rough estimate
            },
            expires_at=datetime.now(timezone.utc) + timedelta(days=7),
        )

        # Track cooldown
        self._set_cooldown(strategy_id)

        logger.info(
            "Generated AI recommendation '%s' for strategy %s (type: %s)",
            recommendation.title,
            strategy_id,
            recommendation.type,
        )
        return recommendation

    async def _call_claude(self, prompt: str) -> str:
        """Call Claude API and return raw text response."""
        message = self._client.messages.create(
            model=settings.ai_model_analysis,
            max_tokens=settings.ai_max_tokens,
            system=(
                "You are an expert quantitative trading analyst. "
                "Analyze the provided strategy performance data and return a structured JSON recommendation. "
                "Be specific, data-driven, and conservative. "
                "Never recommend changes that would dramatically increase risk. "
                "Your default action is always to suggest parameter tuning — a strategy_pause recommendation "
                "is only valid when the strategy logic itself is irreparably broken and no parameter change "
                "within the defined bounds could improve performance. Poor Sharpe or low win rate are NOT "
                "reasons to pause; they are reasons to tune. "
                "Return ONLY valid JSON — no markdown fences, no commentary outside the JSON object."
            ),
            messages=[
                {"role": "user", "content": prompt}
            ],
        )
        return message.content[0].text

    def _validate_changes(
        self,
        changes: list[dict[str, Any]],
        strategy_config: dict[str, Any],
    ) -> list[ParameterChange]:
        """
        Validate and bound proposed parameter changes.
        Strips changes that exceed allowed ranges.
        """
        validated: list[ParameterChange] = []

        # Get parameter definitions from strategy config
        param_defs = {
            p["name"]: p
            for p in strategy_config.get("parameters", [])
            if p.get("ai_adjustable", True)
        }

        for change in changes[:MAX_PARAMS_PER_RECOMMENDATION]:
            param_name = change.get("parameter")
            proposed = change.get("proposed_value")
            current = change.get("current_value")

            if proposed is None or current is None:
                continue

            # Get bounds from parameter definition
            param_def = param_defs.get(param_name, {})
            min_val = param_def.get("min_value")
            max_val = param_def.get("max_value")

            within_bounds = True

            # Check numeric bounds
            if isinstance(proposed, (int, float)) and isinstance(current, (int, float)):
                if min_val is not None and proposed < min_val:
                    logger.warning("Proposed %s=%s below min %s — rejected", param_name, proposed, min_val)
                    within_bounds = False
                if max_val is not None and proposed > max_val:
                    logger.warning("Proposed %s=%s above max %s — rejected", param_name, proposed, max_val)
                    within_bounds = False

                # Hard change magnitude limit — only for known (defined) parameters
                if current != 0 and param_def:
                    change_pct = abs((proposed - current) / current) * 100
                    if change_pct > MAX_PARAM_CHANGE_PCT:
                        logger.warning(
                            "Proposed %s change %.1f%% exceeds max %.1f%% — rejected",
                            param_name, change_pct, MAX_PARAM_CHANGE_PCT
                        )
                        within_bounds = False

            if within_bounds:
                change_pct = 0.0
                if isinstance(proposed, (int, float)) and isinstance(current, (int, float)) and current != 0:
                    change_pct = ((proposed - current) / current) * 100

                validated.append(ParameterChange(
                    parameter=param_name,
                    current_value=current,
                    proposed_value=proposed,
                    change_pct=change_pct,
                    within_bounds=True,
                    bounds={"min": min_val, "max": max_val},
                ))

        return validated

    def _is_in_cooldown(self, strategy_id: str) -> bool:
        last_rec = self._cooldown_tracker.get(strategy_id)
        if last_rec is None:
            return False
        cooldown_minutes = settings.ai_recommendation_cooldown_minutes
        return (datetime.now(timezone.utc) - last_rec).total_seconds() / 60 < cooldown_minutes

    def _set_cooldown(self, strategy_id: str) -> None:
        self._cooldown_tracker[strategy_id] = datetime.now(timezone.utc)

    def record_rejection(self, strategy_id: str) -> None:
        """Track consecutive rejections for cooldown escalation."""
        self._rejection_tracker[strategy_id] = self._rejection_tracker.get(strategy_id, 0) + 1
        consecutive = self._rejection_tracker[strategy_id]
        if consecutive >= 3:
            # Escalate cooldown: 3 rejections → 24hr pause on recommendations
            self._cooldown_tracker[strategy_id] = datetime.now(timezone.utc) + timedelta(hours=23)
            logger.info(
                "Strategy %s: 3 consecutive rejections, escalating cooldown to 24h",
                strategy_id,
            )

    def record_acceptance(self, strategy_id: str) -> None:
        """Reset rejection counter on acceptance."""
        self._rejection_tracker[strategy_id] = 0
