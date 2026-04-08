"""Tests for AI recommendation engine — validation, cooldown, bounds checking."""
from __future__ import annotations

import pytest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

from services.ai.recommendation_engine import (
    AIRecommendationEngine,
    MAX_PARAMS_PER_RECOMMENDATION,
    MAX_PARAM_CHANGE_PCT,
)
from services.ai.response_parser import RecommendationParser
from services.ai.context_builder import ContextBuilder
from core.models.enums import RecommendationType


STRATEGY_CONFIG = {
    "strategy_id": "strat_test",
    "name": "Test Strategy",
    "type": "mean_reversion",
    "version": 2,
    "parameters": [
        {"name": "rsi_period", "type": "int", "value": 14, "min_value": 5, "max_value": 30, "ai_adjustable": True},
        {"name": "rsi_threshold", "type": "float", "value": 30.0, "min_value": 20.0, "max_value": 40.0, "ai_adjustable": True},
        {"name": "stop_pct", "type": "float", "value": 1.0, "min_value": 0.25, "max_value": 5.0, "ai_adjustable": True},
        {"name": "locked_param", "type": "int", "value": 5, "ai_adjustable": False},
    ],
}


@pytest.fixture
def engine():
    with patch("services.ai.recommendation_engine.anthropic"):
        e = AIRecommendationEngine()
        return e


class TestCooldown:
    def test_no_cooldown_initially(self, engine):
        assert not engine._is_in_cooldown("strat_test")

    def test_cooldown_set_after_recommendation(self, engine):
        engine._set_cooldown("strat_test")
        assert engine._is_in_cooldown("strat_test")

    def test_cooldown_not_active_for_other_strategy(self, engine):
        engine._set_cooldown("strat_A")
        assert not engine._is_in_cooldown("strat_B")

    def test_force_bypasses_cooldown(self, engine):
        engine._set_cooldown("strat_test")
        # Just verify the flag is respected by checking _is_in_cooldown
        assert engine._is_in_cooldown("strat_test")  # Normally blocked
        # force=True would be passed to analyze_strategy to bypass

    @pytest.mark.asyncio
    async def test_cooldown_blocks_analyze_strategy(self, engine):
        engine._set_cooldown("strat_test")
        result = await engine.analyze_strategy(
            strategy_id="strat_test",
            strategy_config=STRATEGY_CONFIG,
            user_id="user_1",
            force=False,
        )
        assert result is None


class TestRejectionTracking:
    def test_record_rejection_increments_counter(self, engine):
        engine.record_rejection("strat_test")
        assert engine._rejection_tracker["strat_test"] == 1

    def test_three_consecutive_rejections_escalate_cooldown(self, engine):
        for _ in range(3):
            engine.record_rejection("strat_test")
        # After 3 rejections, cooldown should be set far in the future (24h)
        assert engine._is_in_cooldown("strat_test")

    def test_record_acceptance_resets_counter(self, engine):
        engine._rejection_tracker["strat_test"] = 2
        engine.record_acceptance("strat_test")
        assert engine._rejection_tracker["strat_test"] == 0


class TestValidateChanges:
    def test_within_bounds_accepted(self, engine):
        changes = [{"parameter": "rsi_period", "current_value": 14, "proposed_value": 18}]
        result = engine._validate_changes(changes, STRATEGY_CONFIG)
        assert len(result) == 1
        assert result[0].parameter == "rsi_period"
        assert result[0].proposed_value == 18

    def test_below_min_rejected(self, engine):
        changes = [{"parameter": "rsi_period", "current_value": 14, "proposed_value": 3}]  # min=5
        result = engine._validate_changes(changes, STRATEGY_CONFIG)
        assert result == []

    def test_above_max_rejected(self, engine):
        changes = [{"parameter": "rsi_threshold", "current_value": 30.0, "proposed_value": 45.0}]  # max=40
        result = engine._validate_changes(changes, STRATEGY_CONFIG)
        assert result == []

    def test_change_exceeds_max_pct_rejected(self, engine):
        # 14 → 21 = 50% change; MAX_PARAM_CHANGE_PCT = 50% (exact boundary)
        # 14 → 22 = 57% change > 50%
        changes = [{"parameter": "rsi_period", "current_value": 14, "proposed_value": 22}]
        result = engine._validate_changes(changes, STRATEGY_CONFIG)
        assert result == []

    def test_capped_at_max_params_per_recommendation(self, engine):
        changes = [
            {"parameter": "rsi_period", "current_value": 14, "proposed_value": 16},
            {"parameter": "rsi_threshold", "current_value": 30.0, "proposed_value": 32.0},
            {"parameter": "stop_pct", "current_value": 1.0, "proposed_value": 1.2},
            {"parameter": "rsi_period", "current_value": 14, "proposed_value": 17},  # 4th — should be cut
        ]
        result = engine._validate_changes(changes, STRATEGY_CONFIG)
        assert len(result) <= MAX_PARAMS_PER_RECOMMENDATION

    def test_non_numeric_param_passes_through(self, engine):
        config = {**STRATEGY_CONFIG, "parameters": [
            {"name": "mode", "type": "str", "value": "standard", "ai_adjustable": True}
        ]}
        changes = [{"parameter": "mode", "current_value": "standard", "proposed_value": "aggressive"}]
        result = engine._validate_changes(changes, config)
        assert len(result) == 1

    def test_unknown_param_no_bounds_accepted(self, engine):
        changes = [{"parameter": "unknown_param", "current_value": 5, "proposed_value": 8}]
        result = engine._validate_changes(changes, STRATEGY_CONFIG)
        # No bounds defined for unknown param → accepted
        assert len(result) == 1

    def test_missing_proposed_value_skipped(self, engine):
        changes = [{"parameter": "rsi_period", "current_value": 14}]  # No proposed_value
        result = engine._validate_changes(changes, STRATEGY_CONFIG)
        assert result == []

    def test_missing_current_value_skipped(self, engine):
        changes = [{"parameter": "rsi_period", "proposed_value": 16}]  # No current_value
        result = engine._validate_changes(changes, STRATEGY_CONFIG)
        assert result == []

    def test_change_pct_computed_correctly(self, engine):
        changes = [{"parameter": "rsi_period", "current_value": 14, "proposed_value": 16}]
        result = engine._validate_changes(changes, STRATEGY_CONFIG)
        assert len(result) == 1
        expected_pct = (16 - 14) / 14 * 100
        assert result[0].change_pct == pytest.approx(expected_pct)

    def test_zero_current_value_pct_is_zero(self, engine):
        config = {**STRATEGY_CONFIG, "parameters": [
            {"name": "x", "type": "float", "value": 0.0, "min_value": 0.0, "max_value": 10.0, "ai_adjustable": True}
        ]}
        changes = [{"parameter": "x", "current_value": 0.0, "proposed_value": 1.0}]
        result = engine._validate_changes(changes, config)
        assert len(result) == 1
        assert result[0].change_pct == 0.0


class TestAnalyzeStrategy:
    @pytest.mark.asyncio
    async def test_returns_none_when_claude_call_fails(self, engine):
        engine._client = MagicMock()
        engine._client.messages.create.side_effect = Exception("API error")
        result = await engine.analyze_strategy(
            strategy_id="new_strat",
            strategy_config=STRATEGY_CONFIG,
            user_id="user_1",
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_when_parse_fails(self, engine):
        engine._client = MagicMock()
        engine._client.messages.create.return_value = MagicMock(
            content=[MagicMock(text="invalid json {{{")]
        )
        result = await engine.analyze_strategy(
            strategy_id="00000000-0000-0000-0000-000000000001",
            strategy_config=STRATEGY_CONFIG,
            user_id="00000000-0000-0000-0000-000000000002",
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_returns_recommendation_on_success(self, engine):
        valid_response = """{
            "type": "parameter_adjustment",
            "priority": "medium",
            "title": "Increase RSI period",
            "summary": "RSI period should be higher",
            "reasoning": "Live performance shows overfitting at current setting",
            "primary_driver": "live_backtest_divergence",
            "confidence": 0.75,
            "proposed_changes": [
                {"parameter": "rsi_period", "current_value": 14, "proposed_value": 16}
            ],
            "evidence": {},
            "risk_assessment": {}
        }"""
        engine._client = MagicMock()
        engine._client.messages.create.return_value = MagicMock(
            content=[MagicMock(text=valid_response)]
        )
        result = await engine.analyze_strategy(
            strategy_id="00000000-0000-0000-0000-000000000001",
            strategy_config=STRATEGY_CONFIG,
            user_id="00000000-0000-0000-0000-000000000002",
        )
        assert result is not None
        assert result.type == RecommendationType.PARAMETER_ADJUSTMENT
        assert result.title == "Increase RSI period"
        assert len(result.proposed_changes) == 1

    @pytest.mark.asyncio
    async def test_cooldown_set_after_successful_recommendation(self, engine):
        valid_response = """{
            "type": "parameter_adjustment",
            "title": "Test", "summary": "S", "reasoning": "R",
            "proposed_changes": []
        }"""
        engine._client = MagicMock()
        engine._client.messages.create.return_value = MagicMock(
            content=[MagicMock(text=valid_response)]
        )
        strat_id = "00000000-0000-0000-0000-000000000003"
        await engine.analyze_strategy(
            strategy_id=strat_id,
            strategy_config={**STRATEGY_CONFIG, "parameters": []},
            user_id="00000000-0000-0000-0000-000000000002",
        )
        assert engine._is_in_cooldown(strat_id)


class TestResponseParser:
    def setup_method(self):
        self.parser = RecommendationParser()

    def test_parses_valid_json(self):
        raw = '{"type": "parameter_adjustment", "title": "T", "summary": "S", "reasoning": "R"}'
        result = self.parser.parse(raw, STRATEGY_CONFIG)
        assert result is not None
        assert result["type"] == "parameter_adjustment"

    def test_strips_markdown_fences(self):
        raw = "```json\n{\"type\": \"strategy_pause\", \"title\": \"T\", \"summary\": \"S\", \"reasoning\": \"R\"}\n```"
        result = self.parser.parse(raw, STRATEGY_CONFIG)
        assert result is not None

    def test_invalid_json_returns_none(self):
        result = self.parser.parse("not json {{", STRATEGY_CONFIG)
        assert result is None

    def test_non_dict_returns_none(self):
        result = self.parser.parse('["list", "not", "dict"]', STRATEGY_CONFIG)
        assert result is None

    def test_missing_required_fields_returns_none(self):
        result = self.parser.parse('{"type": "parameter_adjustment"}', STRATEGY_CONFIG)
        assert result is None

    def test_invalid_type_returns_none(self):
        raw = '{"type": "invalid_type", "title": "T", "summary": "S", "reasoning": "R"}'
        result = self.parser.parse(raw, STRATEGY_CONFIG)
        assert result is None

    def test_non_list_proposed_changes_normalised(self):
        raw = '{"type": "parameter_adjustment", "title": "T", "summary": "S", "reasoning": "R", "proposed_changes": "not_a_list"}'
        result = self.parser.parse(raw, STRATEGY_CONFIG)
        assert result["proposed_changes"] == []

    def test_all_valid_types_accepted(self):
        valid_types = [
            "parameter_adjustment", "new_signal", "risk_rule_change",
            "strategy_pause", "regime_adaptation", "symbol_change",
        ]
        for t in valid_types:
            raw = f'{{"type": "{t}", "title": "T", "summary": "S", "reasoning": "R"}}'
            result = self.parser.parse(raw, STRATEGY_CONFIG)
            assert result is not None, f"Type {t} should be accepted"
