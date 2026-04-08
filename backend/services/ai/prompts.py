"""
Prompt templates for Claude AI analysis calls.
Prompts are structured to elicit JSON-only responses with bounded recommendations.
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .context_builder import AnalysisContext


def build_analysis_prompt(context: "AnalysisContext") -> str:
    """
    Build the full analysis prompt for Claude.
    The prompt includes structured performance data and explicit instructions
    to return a JSON recommendation object.
    """
    return f"""You are analyzing an algorithmic trading strategy to identify improvement opportunities.

## Strategy Information
Name: {context.strategy_name}
Type: {context.strategy_type}
Current Version: {context.strategy_version}
Account Size: ${context.account_equity:,.2f}
Scaling Tier: {context.scaling_tier}
Current Market Regime: {context.current_regime}

## Current Strategy Parameters
```json
{json.dumps(context.current_parameters, indent=2)}
```

## Backtest Performance (last 3 versions)
```json
{json.dumps(context.backtest_metrics, indent=2)}
```

## Live Trading Performance (last 30 days)
```json
{json.dumps(context.live_performance, indent=2)}
```

## Market Regime Context
```json
{json.dumps(context.regime_context, indent=2)}
```

## Recent Order Book Behavior
```json
{json.dumps(context.order_book_stats, indent=2)}
```

## Recent Model Signal Drivers
```json
{json.dumps(context.signal_explainability, indent=2)}
```

## Adjustable Parameters (with bounds)
```json
{json.dumps(context.adjustable_parameters, indent=2)}
```

---

Analyze this data and return a single JSON recommendation object.

Focus on:
1. Live vs backtest performance divergence (this is the most important signal of overfitting or regime mismatch)
2. Whether current parameters suit the current market regime
3. Risk-adjusted performance vs. the account's scaling tier constraints
4. Walk-forward out-of-sample validation of any proposed changes

Return ONLY a JSON object with this exact schema:
{{
  "type": "<one of: parameter_adjustment|new_signal|risk_rule_change|strategy_pause|regime_adaptation|symbol_change>",
  "priority": "<low|medium|high>",
  "title": "<concise title under 80 chars>",
  "summary": "<2-3 sentence summary of the recommendation>",
  "reasoning": "<detailed reasoning paragraph citing specific data points>",
  "primary_driver": "<main reason for this recommendation>",
  "confidence": <0.0 to 1.0>,
  "proposed_changes": [
    {{
      "parameter": "<parameter path e.g. entry_rules.primary_signal.period>",
      "current_value": <current value>,
      "proposed_value": <proposed value>,
      "rationale": "<why this specific change>"
    }}
  ],
  "evidence": {{
    "live_vs_backtest_divergence": "<description>",
    "key_metrics": {{}},
    "supporting_data": []
  }},
  "risk_assessment": {{
    "overfitting_risk": "<low|medium|high>",
    "parameter_change_magnitude": "<small|moderate|large>",
    "backtest_validation_status": "<none|pending|walk_forward_confirmed>"
  }}
}}

Rules:
- Propose at most 3 parameter changes
- Each proposed value MUST be within the bounds listed in "Adjustable Parameters"
- If live win_rate < backtest win_rate by more than 15 percentage points, treat this as a regime mismatch signal
- Backtest data is the primary evaluation criterion. Live trade data is supplementary — do NOT require live trades before making recommendations. If live trades are zero, base your analysis entirely on backtest metrics and note that live validation is pending.
- Do NOT suggest waiting for more live trades as a precondition for recommending changes — the purpose of this system is to improve strategies before or alongside live trading.
- If the strategy has been consistently profitable for 60+ days, only recommend minor refinements
- Do NOT recommend disabling safety features (stop losses, max positions, daily loss limits)
- If you recommend strategy_pause, provide specific recovery conditions

IMPORTANT — recommendation priority order:
1. ALWAYS prefer parameter_adjustment first. Poor metrics (low Sharpe, low win rate, drawdown) are usually fixable by tuning parameters — suggest specific bounded changes.
2. Use regime_adaptation if the market regime clearly doesn't suit the strategy type and parameter changes alone won't help.
3. Use risk_rule_change if the core signal is sound but sizing or stop rules are causing losses.
4. Use new_signal only if you can identify a concrete missing signal that would complement the existing logic.
5. Only recommend strategy_pause as a LAST RESORT — when you have exhausted all tuning options AND the strategy logic itself is fundamentally broken. A negative Sharpe or low win rate alone does NOT justify a pause; propose parameter adjustments instead. If you pause, you MUST explain exactly why tuning cannot fix the issue.
"""


def build_regime_analysis_prompt(
    regime_data: dict,
    account_equity: float,
    scaling_tier: str,
) -> str:
    return f"""Analyze the current market regime and return a JSON assessment.

## Market Data
```json
{json.dumps(regime_data, indent=2)}
```

Account Equity: ${account_equity:,.2f}
Scaling Tier: {scaling_tier}

Return JSON with this schema:
{{
  "detected_regime": "<trending_bull|trending_bear|ranging_low_vol|ranging_high_vol|crisis|unknown>",
  "confidence": <0.0 to 1.0>,
  "vix_percentile": <0-100>,
  "trend_strength": "<strong|moderate|weak|none>",
  "suitable_strategy_types": ["<strategy_type>"],
  "unsuitable_strategy_types": ["<strategy_type>"],
  "risk_adjustment_suggested": "<increase|decrease|maintain>",
  "reasoning": "<paragraph>"
}}
"""
