"""Parses and validates Claude API JSON responses for AI recommendations."""
from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = {"type", "title", "summary", "reasoning"}
VALID_TYPES = {
    "parameter_adjustment", "new_signal", "risk_rule_change",
    "strategy_pause", "regime_adaptation", "symbol_change",
}


class RecommendationParser:
    """Parses raw Claude text output into a structured recommendation dict."""

    def parse(
        self,
        raw_response: str,
        strategy_config: dict[str, Any],
    ) -> dict[str, Any] | None:
        """
        Parse Claude's JSON response.
        Returns None if the response is malformed or fails validation.
        """
        cleaned = raw_response.strip()

        # Strip markdown code fences if present
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            cleaned = "\n".join(
                line for line in lines
                if not line.startswith("```")
            ).strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            logger.warning("Failed to parse AI response as JSON: %s", exc)
            return None

        if not isinstance(data, dict):
            logger.warning("AI response is not a JSON object")
            return None

        # Validate required fields
        missing = REQUIRED_FIELDS - set(data.keys())
        if missing:
            logger.warning("AI response missing required fields: %s", missing)
            return None

        # Validate type
        if data.get("type") not in VALID_TYPES:
            logger.warning("Invalid recommendation type: %s", data.get("type"))
            return None

        # Normalise proposed_changes list
        changes = data.get("proposed_changes", [])
        if not isinstance(changes, list):
            data["proposed_changes"] = []

        return data
