"""
Bayesian hyperparameter optimization for trading strategies using Optuna.

Each Optuna trial:
  1. Samples a parameter set from the search space (TPE sampler)
  2. Builds a strategy config with those parameters applied
  3. Runs a full in-process backtest against historical data
     (optionally using walk-forward validation across multiple folds)
  4. Returns the optimization objective (default: average Sharpe across folds)

Optuna converges on the empirically best parameters across N trials,
using its surrogate model to guide the search intelligently rather than
sampling randomly or requiring Claude to guess.

Walk-forward validation
-----------------------
When ``backtest_config["walk_forward_folds"] > 1``, the historical bar set is
split into N expanding anchor/test folds.  For each fold, the strategy is
primed on the anchor window, then evaluated only on the immediately following
test window.  The objective is the *average* OOS Sharpe ratio across all folds.
After optimization, the best parameters must also pass a walk-forward
validation gate: average OOS Sharpe / average IS Sharpe must be at least 0.5.
The winning parameter set must also pass a local robustness gate: one-step
numeric neighbors are rescored and the median neighbor Sharpe must retain at
least 70% of the winning Sharpe.
"""
from __future__ import annotations

import copy
import logging
import math
from dataclasses import dataclass, field
from decimal import Decimal
from statistics import median
from typing import Any

logger = logging.getLogger(__name__)

# Objective to maximize. Sharpe is the best single risk-adjusted metric.
# Negative values are penalized so unprofitable configs don't appear optimal.
OBJECTIVE = "sharpe_ratio"

# Minimum trades required before the Sharpe score is used as-is.
# Below this floor a gradient penalty guides Optuna toward more active
# configurations — a hard cliff at 5 was gamed by parking at exactly
# 5 trades (minimum to escape the penalty) with a tiny total loss and
# a near-zero negative Sharpe, which beat every higher-trade trial.
# Raised to 20: statistically meaningless to measure Sharpe on <20 trades.
MIN_TRADES_THRESHOLD = 20
WALK_FORWARD_OOS_IS_SHARPE_THRESHOLD = 0.5
PARAMETER_ROBUSTNESS_SHARPE_THRESHOLD = 0.7
PARAMETER_ROBUSTNESS_FLOAT_DIVISIONS = 20


@dataclass
class ParameterSpec:
    """Describes a tunable parameter and its search bounds."""
    name: str          # dot-notation path into the config, e.g. "exitRules.takeProfit.value"
    type: str          # "int" | "float" | "categorical"
    low: float | None = None
    high: float | None = None
    choices: list[Any] | None = None
    log_scale: bool = False   # use log scale for parameters spanning orders of magnitude
    step: float | None = None


@dataclass(frozen=True)
class ParameterNeighbor:
    """One local sensitivity point around the winning parameter set."""
    name: str
    direction: str
    value: Any
    step: float


@dataclass
class ParameterRobustnessResult:
    """Summary of local neighbor sensitivity around the optimizer winner."""
    neighbors_tested: int
    failed_neighbors: int
    best_sharpe: float
    neighbor_median_sharpe: float
    neighbor_sharpe_ratio: float
    threshold: float = PARAMETER_ROBUSTNESS_SHARPE_THRESHOLD

    @property
    def passed(self) -> bool:
        return self.neighbor_sharpe_ratio >= self.threshold

    def as_validation_metrics(self) -> dict[str, float]:
        return {
            "parameter_robustness_neighbors_tested": float(self.neighbors_tested),
            "parameter_robustness_failed_neighbors": float(self.failed_neighbors),
            "parameter_robustness_best_sharpe": self.best_sharpe,
            "parameter_robustness_neighbor_median_sharpe": self.neighbor_median_sharpe,
            "parameter_robustness_neighbor_ratio": self.neighbor_sharpe_ratio,
            "parameter_robustness_threshold": self.threshold,
            "parameter_robustness_passed": 1.0 if self.passed else 0.0,
        }


@dataclass
class OptimizationResult:
    best_params: dict[str, Any]          # dot-notation path → best value
    best_metrics: dict[str, float]       # sharpe, win_rate, return_pct, etc. for the optimizer objective run
    all_trials: list[dict[str, Any]]     # full trial history for display
    n_trials: int
    n_pruned: int                        # trials cut short for poor early performance
    objective_value: float               # best objective score achieved
    parameter_importances: dict[str, float] = field(default_factory=dict)
    oos_metrics: dict[str, float] = field(default_factory=dict)
    validation_metrics: dict[str, float] = field(default_factory=dict)
    # oos_metrics: Sharpe, return, etc. on held-out OOS period (never seen by Optuna).
    # Empty dict when oos_holdout_pct == 0 (OOS evaluation disabled).
    # validation_metrics: walk-forward IS/OOS Sharpe summary and pass threshold.


def _apply_dot_path(config: dict, path: str, value: Any) -> None:
    keys = path.split(".")
    node = config
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], dict):
            node[key] = {}
        node = node[key]
    node[keys[-1]] = value


_ML_SIGNAL_PARAMETERS = [
    # training_window min raised to 100 — below that, 3-class label balance
    # becomes impossible with a realistic lookahead, causing near-universal
    # class-imbalance aborts and 0-trade trials.
    {"name": "training_window",      "type": "int",         "value": 200,           "min_value": 100,  "max_value": 500,  "ai_adjustable": True},
    # lookahead_bars max capped at 10 — above that, vol_target_k > 1.5 produces
    # almost all-neutral labels (rare 10-day 3%+ moves) → dead-zone trials.
    {"name": "lookahead_bars",       "type": "int",         "value": 5,             "min_value": 2,    "max_value": 10,   "ai_adjustable": True},
    # vol_target_k max reduced from 3.0 — k > 2 with daily bars requires
    # implausibly large future returns to generate long/short labels, leaving
    # nearly everything neutral and triggering the class-imbalance guard.
    {"name": "vol_target_k",         "type": "float",       "value": 1.5,           "min_value": 0.5,  "max_value": 2.0,  "ai_adjustable": True},
    {"name": "use_multiclass",       "type": "categorical", "value": True,          "choices": [True, False],              "ai_adjustable": False},
    {"name": "confidence_threshold", "type": "float",       "value": 0.45,          "min_value": 0.33, "max_value": 0.70, "ai_adjustable": True},
    {"name": "n_estimators",         "type": "int",         "value": 100,           "min_value": 50,   "max_value": 300,  "ai_adjustable": True},
    {"name": "max_depth",            "type": "int",         "value": 3,             "min_value": 2,    "max_value": 12,   "ai_adjustable": True},
    {"name": "learning_rate",        "type": "float",       "value": 0.1,           "min_value": 0.01, "max_value": 0.3,  "ai_adjustable": True},
    {"name": "take_profit_pct",      "type": "float",       "value": 2.0,           "min_value": 0.75, "max_value": 5.0,  "ai_adjustable": True},
    {"name": "stop_loss_pct",        "type": "float",       "value": 1.0,           "min_value": 0.25, "max_value": 2.0,  "ai_adjustable": True},
    # max_hold_bars is not tuned — it defaults to lookahead_bars in the strategy,
    # keeping the holding window consistent with the label horizon.  Tuning them
    # independently caused structural mismatches (model trained on 20-bar labels
    # but position held for only 3 bars, missing the TP target window entirely).
    {"name": "max_hold_bars",        "type": "int",         "value": 10,            "min_value": 3,    "max_value": 30,   "ai_adjustable": False},
    {"name": "position_size_pct",    "type": "float",       "value": 5.0,           "min_value": 2.0,  "max_value": 20.0, "ai_adjustable": True},
    {"name": "model_type",           "type": "categorical", "value": "gradient_boosting", "choices": ["gradient_boosting", "xgboost", "lightgbm"], "ai_adjustable": True},
]

# ── Intraday-specific parameter set ─────────────────────────────────────────
# Tighter TP/SL ranges (intraday moves are smaller than daily swings).
# Shorter lookahead and training windows match the faster bar cadence.
# Session and confirmation params are not tuned by Optuna — they require
# domain knowledge and are set via the strategy config form.
_ML_SIGNAL_INTRADAY_PARAMETERS = [
    {"name": "training_window",      "type": "int",         "value": 300,           "min_value": 150,  "max_value": 1000, "ai_adjustable": True},
    {"name": "lookahead_bars",       "type": "int",         "value": 6,             "min_value": 2,    "max_value": 12,   "ai_adjustable": True},
    {"name": "vol_target_k",         "type": "float",       "value": 1.2,           "min_value": 0.5,  "max_value": 2.0,  "ai_adjustable": True},
    {"name": "use_multiclass",       "type": "categorical", "value": True,          "choices": [True, False],              "ai_adjustable": False},
    {"name": "confidence_threshold", "type": "float",       "value": 0.45,          "min_value": 0.33, "max_value": 0.70, "ai_adjustable": True},
    {"name": "n_estimators",         "type": "int",         "value": 100,           "min_value": 50,   "max_value": 300,  "ai_adjustable": True},
    {"name": "max_depth",            "type": "int",         "value": 3,             "min_value": 2,    "max_value": 8,    "ai_adjustable": True},
    {"name": "learning_rate",        "type": "float",       "value": 0.1,           "min_value": 0.01, "max_value": 0.3,  "ai_adjustable": True},
    # Tighter TP/SL: intraday 15M–1H bars have smaller typical moves
    {"name": "take_profit_pct",      "type": "float",       "value": 1.0,           "min_value": 0.3,  "max_value": 3.0,  "ai_adjustable": True},
    {"name": "stop_loss_pct",        "type": "float",       "value": 0.5,           "min_value": 0.15, "max_value": 1.5,  "ai_adjustable": True},
    # max_hold_bars not tuned — defaults to lookahead_bars in the strategy
    {"name": "max_hold_bars",        "type": "int",         "value": 6,             "min_value": 2,    "max_value": 20,   "ai_adjustable": False},
    {"name": "position_size_pct",    "type": "float",       "value": 5.0,           "min_value": 2.0,  "max_value": 15.0, "ai_adjustable": True},
    {"name": "model_type",           "type": "categorical", "value": "gradient_boosting", "choices": ["gradient_boosting", "xgboost", "lightgbm"], "ai_adjustable": True},
]

_ML_SIGNAL_SWING_PARAMETERS = _ML_SIGNAL_PARAMETERS  # ml_signal_swing uses the same bounds

_HYBRID_PARAMETERS = [
    *_ML_SIGNAL_PARAMETERS,
    {"name": "breakout_period",         "type": "int",   "value": 20,  "min_value": 10,  "max_value": 60,   "ai_adjustable": True},
    {"name": "hybrid_entry_threshold",  "type": "float", "value": 0.30, "min_value": 0.10, "max_value": 0.70, "ai_adjustable": True},
    {"name": "hybrid_ml_weight",        "type": "float", "value": 0.60, "min_value": 0.20, "max_value": 0.90, "ai_adjustable": True},
    {"name": "hybrid_breakout_weight",  "type": "float", "value": 0.30, "min_value": 0.00, "max_value": 0.60, "ai_adjustable": True},
    {"name": "hybrid_sentiment_weight", "type": "float", "value": 0.10, "min_value": 0.00, "max_value": 0.40, "ai_adjustable": True},
]

# ── Breakout strategy parameter set ─────────────────────────────────────────
_BREAKOUT_PARAMETERS = [
    {"name": "breakout_period",  "type": "int",   "value": 20,  "min_value": 10,  "max_value": 60,   "ai_adjustable": True},
    {"name": "atr_period",       "type": "int",   "value": 14,  "min_value": 7,   "max_value": 30,   "ai_adjustable": True},
    {"name": "atr_stop_mult",    "type": "float", "value": 1.5, "min_value": 0.5, "max_value": 3.0,  "ai_adjustable": True},
    {"name": "atr_tp_mult",      "type": "float", "value": 3.0, "min_value": 1.0, "max_value": 6.0,  "ai_adjustable": True},
    {"name": "max_hold_bars",    "type": "int",   "value": 40,  "min_value": 10,  "max_value": 100,  "ai_adjustable": True},
    {"name": "position_size_pct","type": "float", "value": 5.0, "min_value": 2.0, "max_value": 15.0, "ai_adjustable": True},
    {"name": "min_atr_pct",      "type": "float", "value": 0.0, "min_value": 0.0, "max_value": 2.0,  "ai_adjustable": True},
]

# ── Momentum strategy parameter set ────────────────────────────────────────
# Momentum must tune the ranking and selection logic directly. Falling back to
# generic numeric inference causes the optimizer to waste trials on unrelated
# risk/session fields that do not define the momentum edge.
_MOMENTUM_PARAMETERS = [
    {"name": "lookback_months",       "type": "int",   "value": 12,  "min_value": 3,   "max_value": 12,  "ai_adjustable": True},
    {"name": "skip_recent_months",    "type": "int",   "value": 1,   "min_value": 0,   "max_value": 2,   "ai_adjustable": True},
    {"name": "top_quantile",          "type": "float", "value": 0.4, "min_value": 0.2, "max_value": 1.0, "ai_adjustable": True},
    {"name": "min_universe_size",     "type": "int",   "value": 3,   "min_value": 2,   "max_value": 5,   "ai_adjustable": True},
    {"name": "risk.maxOpenPositions", "type": "int",   "value": 5,   "min_value": 1,   "max_value": 5,   "ai_adjustable": True},
    {"name": "position_size_pct",     "type": "float", "value": 10,  "min_value": 5.0, "max_value": 25.0,"ai_adjustable": True},
]

_PAIRS_TRADING_PARAMETERS = [
    {"name": "lookback_bars",         "type": "int",   "value": 60,  "min_value": 30,  "max_value": 240, "ai_adjustable": True},
    {"name": "entry_zscore",          "type": "float", "value": 2.0, "min_value": 1.0, "max_value": 3.5, "ai_adjustable": True},
    {"name": "exit_zscore",           "type": "float", "value": 0.5, "min_value": 0.1, "max_value": 1.5, "ai_adjustable": True},
    {"name": "stop_zscore",           "type": "float", "value": 3.5, "min_value": 2.0, "max_value": 5.0, "ai_adjustable": True},
    {"name": "min_correlation",       "type": "float", "value": 0.4, "min_value": 0.1, "max_value": 0.95,"ai_adjustable": True},
    {"name": "min_return_correlation","type": "float", "value": 0.25,"min_value": 0.0, "max_value": 0.9, "ai_adjustable": True},
    {"name": "max_half_life_bars",    "type": "int",   "value": 12,  "min_value": 2,   "max_value": 120, "ai_adjustable": True},
    {"name": "min_zero_crossings",    "type": "int",   "value": 3,   "min_value": 0,   "max_value": 12,  "ai_adjustable": True},
    {"name": "max_hold_bars",         "type": "int",   "value": 30,  "min_value": 5,   "max_value": 120, "ai_adjustable": True},
    {"name": "position_size_pct",     "type": "float", "value": 8.0, "min_value": 2.0, "max_value": 20.0,"ai_adjustable": True},
    {"name": "min_hedge_ratio",       "type": "float", "value": 0.25,"min_value": 0.05, "max_value": 1.5,"ai_adjustable": True},
    {"name": "max_hedge_ratio",       "type": "float", "value": 4.0, "min_value": 1.0, "max_value": 8.0, "ai_adjustable": True},
]


def _merge_missing_parameter_defs(
    params_list: list[dict[str, Any]],
    canonical_list: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    existing_names = {
        str(param.get("name"))
        for param in params_list
        if isinstance(param, dict) and param.get("name")
    }
    merged = [dict(param) for param in params_list if isinstance(param, dict)]
    for param in canonical_list:
        if param["name"] not in existing_names:
            merged.append(dict(param))
    return merged


def _positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _momentum_universe_symbols(strategy_config: dict[str, Any]) -> list[str]:
    universe = strategy_config.get("universe")
    if not isinstance(universe, dict):
        return []
    symbols = universe.get("symbols")
    if not isinstance(symbols, list):
        return []
    normalized = [str(symbol).strip() for symbol in symbols if str(symbol).strip()]
    return normalized


def _normalize_momentum_parameter_defs(
    params_list: list[dict[str, Any]],
    strategy_config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Clamp momentum search bounds to values that can actually change holdings.

    Cross-sectional momentum picks ``ceil(universe_size * top_quantile)`` names,
    then caps that count by ``min(risk.maxOpenPositions, universe.maxConcurrentSymbols)``.
    Any top_quantile above ``effective_cap / universe_size`` is therefore flat.
    Likewise, ``risk.maxOpenPositions`` values above the universe cap cannot
    change behavior. Normalize both so Optuna stops spending trials in dead zones.
    """
    universe_cfg = strategy_config.get("universe")
    risk_cfg = strategy_config.get("risk")
    universe_max_positions = (
        _positive_int(universe_cfg.get("maxConcurrentSymbols"))
        if isinstance(universe_cfg, dict)
        else None
    )
    configured_risk_cap = (
        _positive_int(risk_cfg.get("maxOpenPositions"))
        if isinstance(risk_cfg, dict)
        else None
    )
    universe_symbols = _momentum_universe_symbols(strategy_config)
    fallback_universe_size = max(
        6,
        universe_max_positions or 0,
        configured_risk_cap or 0,
    )
    universe_size = len(universe_symbols) if universe_symbols else fallback_universe_size

    cap_candidates = [universe_size]
    if universe_max_positions is not None:
        cap_candidates.append(universe_max_positions)
    if configured_risk_cap is not None:
        cap_candidates.append(configured_risk_cap)
    effective_position_cap = max(1, min(cap_candidates))
    selection_step = round(1.0 / universe_size, 8)

    normalized: list[dict[str, Any]] = []
    for param in params_list:
        if not isinstance(param, dict):
            continue
        updated = dict(param)
        name = str(updated.get("name", ""))
        current_value = updated.get("value")

        if name == "top_quantile":
            min_quantile = selection_step
            max_quantile = min(
                float(updated.get("max_value", 1.0)),
                round(effective_position_cap / universe_size, 8),
            )
            if max_quantile > 0:
                min_quantile = min(min_quantile, max_quantile)
            updated["min_value"] = round(min_quantile, 8)
            updated["max_value"] = round(max_quantile, 8)
            updated["step"] = selection_step
            try:
                current_quantile = float(current_value)
            except (TypeError, ValueError):
                current_quantile = min_quantile
            selected_count = max(
                1,
                min(effective_position_cap, math.ceil(universe_size * max(current_quantile, selection_step))),
            )
            updated["value"] = round(selected_count / universe_size, 8)

        elif name == "risk.maxOpenPositions":
            max_positions = min(
                int(updated.get("max_value", effective_position_cap)),
                effective_position_cap,
            )
            min_positions = min(int(updated.get("min_value", 1)), max_positions)
            updated["min_value"] = min_positions
            updated["max_value"] = max_positions
            updated["value"] = max(
                min_positions,
                min(max_positions, _positive_int(current_value) or max_positions),
            )

        elif name == "min_universe_size":
            max_universe_size = min(int(updated.get("max_value", universe_size)), universe_size)
            min_universe_size = min(int(updated.get("min_value", 2)), max_universe_size)
            updated["min_value"] = min_universe_size
            updated["max_value"] = max_universe_size
            updated["value"] = max(
                min_universe_size,
                min(max_universe_size, _positive_int(current_value) or max_universe_size),
            )

        normalized.append(updated)
    return normalized


def _extract_parameter_specs(strategy_config: dict) -> list[ParameterSpec]:
    """
    Derive search bounds from the strategy's parameter definitions.
    Falls back to sensible defaults for known parameter names when
    min/max are not specified.
    """
    specs: list[ParameterSpec] = []

    params_list = strategy_config.get("parameters") or []

    # Inject canonical parameter lists for ML Signal variants when the strategy
    # config lacks an explicit `parameters` key (e.g. created before the form
    # was updated to persist the list).
    strategy_type = strategy_config.get("strategy_type", "")
    if not params_list:
        if strategy_type in ("ml_signal", "ml_signal_swing"):
            params_list = _ML_SIGNAL_PARAMETERS
        elif strategy_type == "ml_signal_intraday":
            params_list = _ML_SIGNAL_INTRADAY_PARAMETERS
        elif strategy_type == "breakout":
            params_list = _BREAKOUT_PARAMETERS
        elif strategy_type == "hybrid":
            params_list = _HYBRID_PARAMETERS
        elif strategy_type == "momentum":
            params_list = _MOMENTUM_PARAMETERS
        elif strategy_type == "pairs_trading":
            params_list = _PAIRS_TRADING_PARAMETERS

    # Clamp stored confidence_threshold bounds for old ml_signal strategies
    # that were created with max_value=0.85.  Above ~0.70 the 3-class model
    # almost never fires (P(long) > 0.70 is rare when neutral absorbs ~50%
    # of probability mass), so the optimizer games the threshold by parking at
    # the high end and generating only the minimum number of trades.
    if params_list and strategy_type in ("ml_signal", "ml_signal_swing", "ml_signal_intraday", "hybrid"):
        params_list = [
            {**p, "max_value": min(p.get("max_value", 0.70), 0.70)}
            if p.get("name") == "confidence_threshold" else p
            for p in params_list
        ]

    if params_list:
        if strategy_type == "pairs_trading":
            params_list = _merge_missing_parameter_defs(params_list, _PAIRS_TRADING_PARAMETERS)
        elif strategy_type == "momentum":
            params_list = _merge_missing_parameter_defs(params_list, _MOMENTUM_PARAMETERS)
            params_list = _normalize_momentum_parameter_defs(params_list, strategy_config)
        for p in params_list:
            if not p.get("ai_adjustable", True):
                continue
            name = p.get("name", "")
            ptype = p.get("type", "float")

            if ptype == "categorical":
                choices = p.get("choices")
                if choices and len(choices) > 1:
                    specs.append(ParameterSpec(name=name, type="categorical", choices=choices))
                continue

            low = p.get("min_value")
            high = p.get("max_value")
            current = p.get("value")

            # If no explicit bounds, derive from current value
            if low is None and current is not None:
                low = max(1, current * 0.25) if ptype == "int" else current * 0.1
            if high is None and current is not None:
                high = current * 4.0 if ptype == "int" else current * 4.0

            if low is not None and high is not None and low < high:
                specs.append(ParameterSpec(
                    name=name,
                    type="int" if ptype == "int" else "float",
                    low=float(low),
                    high=float(high),
                    step=float(p["step"]) if p.get("step") is not None else None,
                ))
        return specs

    # No parameter list — derive from flattened config using known heuristics
    return _infer_specs_from_config(strategy_config)


def _infer_specs_from_config(config: dict, prefix: str = "") -> list[ParameterSpec]:
    """
    Walk the config dict and generate specs for numeric leaves using
    known parameter name heuristics.
    """
    SKIP_KEYS = {"name", "type", "version", "description", "parameters",
                 "aiAssistance", "dataSources", "universe", "strategy_id", "strategy_type"}
    specs: list[ParameterSpec] = []

    for k, v in config.items():
        if k in SKIP_KEYS:
            continue
        full_key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            specs.extend(_infer_specs_from_config(v, prefix=full_key))
        elif isinstance(v, bool):
            continue  # skip boolean flags — they change strategy logic, not parameters
        elif isinstance(v, int) and v > 0:
            # Period-like integers
            low = max(2, v // 4)
            high = v * 4
            specs.append(ParameterSpec(name=full_key, type="int", low=float(low), high=float(high)))
        elif isinstance(v, float) and v > 0:
            low = v * 0.1
            high = v * 4.0
            specs.append(ParameterSpec(name=full_key, type="float", low=low, high=high))

    return specs


def _decimal_places(value: Any) -> int:
    text = format(Decimal(str(value)).normalize(), "f")
    if "." not in text:
        return 0
    return len(text.rstrip("0").split(".")[1])


def _infer_parameter_sensitivity_step(spec: ParameterSpec, current_value: Any) -> float | None:
    """Infer a deterministic local neighbor step when the config does not provide one."""
    if spec.type == "categorical":
        return None
    if spec.type == "int":
        return float(spec.step) if spec.step and spec.step > 0 else 1.0
    if spec.low is None or spec.high is None:
        return None
    if spec.step is not None and spec.step > 0:
        return float(spec.step)

    width = max(float(spec.high) - float(spec.low), 0.0)
    precision = max(
        2,
        _decimal_places(spec.low),
        _decimal_places(spec.high),
        _decimal_places(current_value),
    )
    minimum_unit = 10 ** (-precision)
    raw_step = width / PARAMETER_ROBUSTNESS_FLOAT_DIVISIONS if width > 0 else minimum_unit
    step = round(max(raw_step, minimum_unit), precision)
    return step if step > 0 else minimum_unit


def _normalize_neighbor_value(spec: ParameterSpec, raw_value: Any, current_value: Any) -> Any:
    """Clamp and round neighbor values so they stay inside the search space."""
    if spec.type == "int":
        low = int(spec.low) if spec.low is not None else int(raw_value)
        high = int(spec.high) if spec.high is not None else int(raw_value)
        return max(low, min(high, int(round(float(raw_value)))))

    low = float(spec.low) if spec.low is not None else float(raw_value)
    high = float(spec.high) if spec.high is not None else float(raw_value)
    precision = max(
        2,
        _decimal_places(spec.low),
        _decimal_places(spec.high),
        _decimal_places(current_value),
    )
    clamped = max(low, min(high, float(raw_value)))
    return round(clamped, precision)


def _build_parameter_neighbors(
    best_params: dict[str, Any],
    specs: list[ParameterSpec],
) -> list[ParameterNeighbor]:
    """Return one-step up/down numeric neighbors around the winning parameter set."""
    neighbors: list[ParameterNeighbor] = []
    seen: set[tuple[str, Any]] = set()

    for spec in specs:
        if spec.type not in {"int", "float"}:
            continue
        if spec.name not in best_params:
            continue

        current_value = best_params[spec.name]
        step = _infer_parameter_sensitivity_step(spec, current_value)
        if step is None or step <= 0:
            continue

        for direction, offset in (("down", -step), ("up", step)):
            normalized = _normalize_neighbor_value(spec, float(current_value) + offset, current_value)
            if spec.type == "float" and abs(float(normalized) - float(current_value)) < 1e-9:
                continue
            if spec.type == "int" and int(normalized) == int(current_value):
                continue
            key = (spec.name, normalized)
            if key in seen:
                continue
            seen.add(key)
            neighbors.append(
                ParameterNeighbor(
                    name=spec.name,
                    direction=direction,
                    value=normalized,
                    step=float(step),
                )
            )

    return neighbors


async def _evaluate_parameter_robustness(
    *,
    best_config: dict[str, Any],
    best_params: dict[str, Any],
    specs: list[ParameterSpec],
    best_sharpe: float,
    evaluate_metrics: Any,
) -> ParameterRobustnessResult:
    """Score one-step neighbors around the winner and summarize local stability."""
    neighbors = _build_parameter_neighbors(best_params, specs)
    if not neighbors:
        return ParameterRobustnessResult(
            neighbors_tested=0,
            failed_neighbors=0,
            best_sharpe=best_sharpe,
            neighbor_median_sharpe=best_sharpe,
            neighbor_sharpe_ratio=1.0,
        )

    failed_neighbors = 0
    neighbor_sharpes: list[float] = []
    for neighbor in neighbors:
        candidate = copy.deepcopy(best_config)
        _apply_dot_path(candidate, neighbor.name, neighbor.value)
        try:
            metrics = await evaluate_metrics(candidate)
            neighbor_sharpes.append(float(metrics.get("sharpe_ratio") or 0.0))
        except Exception as exc:
            failed_neighbors += 1
            neighbor_sharpes.append(0.0)
            logger.warning(
                "Parameter robustness evaluation failed for %s %s to %s: %s",
                neighbor.name,
                neighbor.direction,
                neighbor.value,
                exc,
            )

    median_neighbor_sharpe = float(median(neighbor_sharpes)) if neighbor_sharpes else best_sharpe
    ratio = 0.0 if best_sharpe <= 0 else median_neighbor_sharpe / best_sharpe
    return ParameterRobustnessResult(
        neighbors_tested=len(neighbors),
        failed_neighbors=failed_neighbors,
        best_sharpe=best_sharpe,
        neighbor_median_sharpe=median_neighbor_sharpe,
        neighbor_sharpe_ratio=ratio,
    )


def _suggest_params(trial: Any, specs: list[ParameterSpec]) -> dict[str, Any]:
    """Ask the Optuna trial to suggest values for all parameter specs."""
    params: dict[str, Any] = {}
    for spec in specs:
        safe_name = spec.name.replace(".", "__")  # Optuna param names can't contain dots
        if spec.type == "int":
            params[spec.name] = trial.suggest_int(safe_name, int(spec.low), int(spec.high))
        elif spec.type == "float":
            if spec.log_scale:
                params[spec.name] = trial.suggest_float(safe_name, spec.low, spec.high, log=True)
            elif spec.step is not None and spec.step > 0:
                params[spec.name] = trial.suggest_float(safe_name, spec.low, spec.high, step=spec.step)
            else:
                params[spec.name] = trial.suggest_float(safe_name, spec.low, spec.high)
        elif spec.type == "categorical" and spec.choices:
            params[spec.name] = trial.suggest_categorical(safe_name, spec.choices)
    return params


def _split_bars_for_folds(
    cached_bars: dict[str, list],
    n_folds: int,
    min_bars_per_fold: int = 100,
) -> list[dict[str, list]]:
    """Split cached bar lists into ``n_folds`` sequential, non-overlapping segments.

    Each fold receives an equal share of the shortest symbol's bars so all
    symbols are aligned.  The last fold absorbs any remainder bars.

    Falls back to returning the full bar set as a single fold when:
      - ``n_folds <= 1``
      - any symbol has fewer than ``n_folds * min_bars_per_fold`` bars

    Args:
        cached_bars: symbol → chronologically-sorted bar list.
        n_folds: requested number of folds.
        min_bars_per_fold: minimum bars a fold must contain to be used.

    Returns:
        List of per-fold dicts (``symbol → bars slice``).  Length equals
        ``n_folds`` when there is sufficient data, otherwise 1.
    """
    if n_folds <= 1 or not cached_bars:
        return [cached_bars]

    min_bars = min(len(bars) for bars in cached_bars.values())
    fold_size = min_bars // n_folds

    if fold_size < min_bars_per_fold:
        logger.warning(
            "Walk-forward: only %d bars available — need %d per fold for %d folds "
            "(min_bars_per_fold=%d). Falling back to single full-period fold.",
            min_bars, min_bars_per_fold * n_folds, n_folds, min_bars_per_fold,
        )
        return [cached_bars]

    folds: list[dict[str, list]] = []
    for i in range(n_folds):
        start = i * fold_size
        end = start + fold_size if i < n_folds - 1 else min_bars
        folds.append({sym: bars[start:end] for sym, bars in cached_bars.items()})
    return folds


def _build_anchor_test_folds(
    cached_bars: dict[str, list],
    n_folds: int,
    min_bars_per_fold: int = 100,
) -> list[tuple[dict[str, list], dict[str, list]]]:
    """Build expanding walk-forward anchor/test folds.

    For ``n_folds=3`` the shortest symbol's history is divided into 4 sequential
    segments.  The folds become:

      1. anchor = segment 1,         test = segment 2
      2. anchor = segments 1-2,      test = segment 3
      3. anchor = segments 1-3,      test = segment 4

    The last test window absorbs any remainder bars.

    Returns an empty list when walk-forward is disabled or there is not enough
    history to create both a meaningful anchor and test window for every fold.
    """
    if n_folds <= 1 or not cached_bars:
        return []

    min_bars = min(len(bars) for bars in cached_bars.values())
    segment_size = min_bars // (n_folds + 1)

    if segment_size < min_bars_per_fold:
        logger.warning(
            "Walk-forward anchor/test folds unavailable: only %d bars available — "
            "need at least %d per segment for %d folds. Falling back to a single full-period run.",
            min_bars, min_bars_per_fold, n_folds,
        )
        return []

    folds: list[tuple[dict[str, list], dict[str, list]]] = []
    for i in range(n_folds):
        anchor_end = segment_size * (i + 1)
        test_end = segment_size * (i + 2) if i < n_folds - 1 else min_bars
        anchor_bars = {sym: bars[:anchor_end] for sym, bars in cached_bars.items()}
        test_bars = {sym: bars[anchor_end:test_end] for sym, bars in cached_bars.items()}
        folds.append((anchor_bars, test_bars))
    return folds


def _compute_oos_is_sharpe_ratio(is_sharpe: float, oos_sharpe: float) -> float:
    """Return OOS/IS Sharpe ratio, treating non-positive IS Sharpe as a failed validation."""
    if is_sharpe <= 0:
        return 0.0
    return oos_sharpe / is_sharpe


def _clamp_training_window(strategy_config: dict[str, Any], bars_by_symbol: dict[str, list]) -> dict[str, Any]:
    """Clamp training_window so a fold has enough bars left for labels and warm-up."""
    if not bars_by_symbol:
        return strategy_config
    fold_size = min(len(bars) for bars in bars_by_symbol.values())
    lookahead = int(strategy_config.get("lookahead_bars", 5))
    max_window = max(30, fold_size - lookahead - 10)
    sampled_window = int(strategy_config.get("training_window", 200))
    return {**strategy_config, "training_window": min(sampled_window, max_window)}


async def run_optimization(
    base_config: dict[str, Any],
    backtest_config: dict[str, Any],
    strategy_type: str,
    n_trials: int = 30,
    objective: str = OBJECTIVE,
    progress_callback: Any | None = None,
) -> OptimizationResult:
    """
    Run Bayesian optimization over the strategy's parameter space.

    Args:
        base_config: The current strategy version config dict.
        backtest_config: start_date, end_date, symbols, data_granularity, initial_capital.
        strategy_type: e.g. "sma_crossover"
        n_trials: Number of Optuna trials to run.
        objective: Metric to maximize (default: sharpe_ratio).
        progress_callback: Optional async callable(trial_number, total, metrics) for live updates.

    Returns:
        OptimizationResult with best params, full trial history, and parameter importances.
    """
    import optuna
    from services.backtest.engine import BacktestEngine
    from services.strategy.loader import get_strategy_class
    from core.models.entities import BacktestConfig, BacktestJob, BacktestStatus
    from core.models.entities import UnifiedCandle
    from services.backtest.data_feeds.alpaca_feed import AlpacaHistoricalFeed
    from datetime import datetime
    import uuid

    # Silence Optuna's own logging — we log progress ourselves
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    specs = _extract_parameter_specs({**base_config, "strategy_type": strategy_type})
    if not specs:
        raise ValueError("No tunable parameters found in strategy config")

    logger.info(
        "Starting Optuna optimization: %d parameters, %d trials, objective=%s",
        len(specs), n_trials, objective,
    )
    for s in specs:
        logger.info("  %s [%s]: %.2f – %.2f", s.name, s.type, s.low or 0, s.high or 0)

    # Pre-load historical data once — share across all trials to avoid
    # re-fetching from Alpaca on every trial (the biggest time cost)
    feed = AlpacaHistoricalFeed()
    start_dt = datetime.fromisoformat(f"{backtest_config['start_date']}T00:00:00+00:00")
    end_dt = datetime.fromisoformat(f"{backtest_config['end_date']}T23:59:59+00:00")
    symbols: list[str] = backtest_config["symbols"]
    timeframe: str = backtest_config.get("data_granularity", "1Day")
    strategy_class = get_strategy_class(strategy_type)
    strategy_instance = strategy_class(config={**base_config, "strategy_type": strategy_type})
    context_symbols = list(strategy_instance.get_context_symbols(list(symbols)))
    load_symbols = context_symbols + [symbol for symbol in symbols if symbol not in context_symbols]

    logger.info("Pre-loading %s bars for %s…", timeframe, load_symbols)
    cached_bars: dict[str, list[UnifiedCandle]] = {}
    for sym in load_symbols:
        bars = await feed.get_bars(sym, timeframe=timeframe, start=start_dt, end=end_dt)
        cached_bars[sym] = bars
        logger.info("  Loaded %d bars for %s", len(bars), sym)

    # ── OOS holdout split ─────────────────────────────────────────────────
    # If oos_holdout_pct > 0, carve off the final N% of bars before optimization.
    # Optuna never sees these bars; they're used for a final validation run after
    # best parameters are found.  Default 0 = disabled (backward compat).
    oos_holdout_pct = float(backtest_config.get("oos_holdout_pct", 0.0))
    oos_bars: dict[str, list] = {}
    is_bars = cached_bars  # bars used for in-sample optimization

    if 0 < oos_holdout_pct < 1.0:
        is_bars = {}
        for sym, bars in cached_bars.items():
            split_idx = max(1, int(len(bars) * (1.0 - oos_holdout_pct)))
            is_bars[sym] = bars[:split_idx]
            oos_bars[sym] = bars[split_idx:]
        logger.info(
            "OOS holdout: %.0f%% of bars reserved (%d IS bars, %d OOS bars per symbol)",
            oos_holdout_pct * 100,
            min(len(b) for b in is_bars.values()),
            min(len(b) for b in oos_bars.values()),
        )

    bt_config_template = BacktestConfig(
        strategy_version_id=uuid.UUID("00000000-0000-0000-0000-000000000000"),
        start_date=backtest_config["start_date"],
        end_date=backtest_config["end_date"],
        symbols=symbols,
        data_granularity=timeframe,
        initial_capital=backtest_config.get("initial_capital", 10000.0),
        warm_up_periods=backtest_config.get("warm_up_periods", 30),
        use_level2=False,
    )

    def _make_job(bt_config: BacktestConfig) -> BacktestJob:
        return BacktestJob(
            id=uuid.uuid4(),
            user_id=uuid.UUID("00000000-0000-0000-0000-000000000000"),
            strategy_id=uuid.UUID("00000000-0000-0000-0000-000000000000"),
            strategy_version_id=uuid.UUID("00000000-0000-0000-0000-000000000000"),
            config=bt_config,
            status=BacktestStatus.RUNNING,
        )

    def _prime_strategy_on_bars(strategy: Any, bars_by_symbol: dict[str, list]) -> None:
        from core.models.events import BarEvent

        if not bars_by_symbol:
            return

        initial_capital = (
            bt_config_template.initial_capital
            if isinstance(bt_config_template.initial_capital, Decimal)
            else Decimal(str(bt_config_template.initial_capital))
        )
        strategy.initialize(
            symbols=list(symbols),
            initial_capital=initial_capital,
            is_backtest=True,
        )
        context_symbol_set = set(strategy.get_context_symbols(list(symbols)))

        ordered_bars: list[tuple[Any, int, Any]] = []
        seq = 0
        ordered_symbols = list(context_symbols) + list(symbols)
        seen_symbols = set(ordered_symbols)
        for symbol in bars_by_symbol:
            if symbol in seen_symbols:
                continue
            ordered_symbols.append(symbol)
            seen_symbols.add(symbol)

        for symbol in ordered_symbols:
            bars = bars_by_symbol.get(symbol, [])
            for bar in bars:
                ordered_bars.append((bar.timestamp, seq, bar))
                seq += 1
        ordered_bars.sort(key=lambda item: (item[0], item[1]))

        for _, _, bar in ordered_bars:
            strategy.current_equity = initial_capital
            event = BarEvent(timestamp=bar.timestamp, candle=bar)
            if bar.symbol in context_symbol_set:
                strategy.on_context_bar(event)
            else:
                strategy.on_bar(event)

    async def _run_metrics_for_bars(strategy_config: dict[str, Any], bars_by_symbol: dict[str, list]) -> dict[str, Any]:
        engine = BacktestEngine(
            strategy=strategy_class(config=strategy_config),
            config=bt_config_template,
            preloaded_bars=bars_by_symbol,
        )
        result = await engine.run(_make_job(bt_config_template))
        return result.metrics.model_dump()

    async def _run_primed_test_metrics(
        strategy_config: dict[str, Any],
        anchor_bars: dict[str, list],
        test_bars: dict[str, list],
    ) -> dict[str, Any]:
        strategy = strategy_class(config=strategy_config)
        _prime_strategy_on_bars(strategy, anchor_bars)

        test_config = bt_config_template.model_copy(update={"warm_up_periods": 0})
        engine = BacktestEngine(
            strategy=strategy,
            config=test_config,
            preloaded_bars=test_bars,
            initialize_strategy=False,
        )
        result = await engine.run(_make_job(test_config))
        return result.metrics.model_dump()

    async def _evaluate_candidate_metrics(
        strategy_config: dict[str, Any],
        bars_by_symbol: dict[str, list],
    ) -> dict[str, float]:
        n_wf_folds = int(backtest_config.get("walk_forward_folds", 1))
        anchor_test_folds = _build_anchor_test_folds(bars_by_symbol, n_wf_folds)

        fold_metrics_list: list[dict[str, Any]] = []
        if anchor_test_folds:
            for anchor_bars, test_bars in anchor_test_folds:
                fold_config = _clamp_training_window(strategy_config, anchor_bars)
                fold_metrics_list.append(
                    await _run_primed_test_metrics(fold_config, anchor_bars, test_bars)
                )
        else:
            fold_config = _clamp_training_window(strategy_config, bars_by_symbol)
            fold_metrics_list.append(await _run_metrics_for_bars(fold_config, bars_by_symbol))

        n_actual_folds = len(fold_metrics_list)
        total_trades = sum(int(m.get("total_trades") or 0) for m in fold_metrics_list)
        raw_sharpe = sum(float(m.get("sharpe_ratio") or 0) for m in fold_metrics_list) / n_actual_folds
        sharpe = max(-20.0, min(20.0, raw_sharpe))
        avg_win_rate = sum(float(m.get("win_rate") or 0) for m in fold_metrics_list) / n_actual_folds
        avg_sortino = sum(float(m.get("sortino_ratio") or 0) for m in fold_metrics_list) / n_actual_folds
        avg_return = sum(float(m.get("total_return_pct") or 0) for m in fold_metrics_list) / n_actual_folds
        worst_drawdown = max(float(m.get("max_drawdown_pct") or 0) for m in fold_metrics_list)
        avg_profit_factor = sum(float(m.get("profit_factor") or 0) for m in fold_metrics_list) / n_actual_folds

        return {
            "sharpe_ratio": sharpe,
            "win_rate": avg_win_rate,
            "sortino_ratio": avg_sortino,
            "total_return_pct": avg_return,
            "max_drawdown_pct": worst_drawdown,
            "total_trades": float(total_trades),
            "profit_factor": avg_profit_factor,
            "n_folds": float(n_actual_folds),
        }

    trial_records: list[dict[str, Any]] = []
    n_pruned = 0
    _main_loop = None  # set before study.optimize is called; used by progress_callback

    def objective_fn(trial: Any) -> float:
        nonlocal n_pruned

        # Sample parameters
        trial_params = _suggest_params(trial, specs)

        # Build trial config
        trial_config = copy.deepcopy(base_config)
        for path, value in trial_params.items():
            _apply_dot_path(trial_config, path, value)
        trial_config["strategy_id"] = "optuna_trial"
        trial_config["strategy_type"] = strategy_type

        # Reject inverted risk/reward early — TP < SL requires an unreachable
        # win rate to break even and wastes trials on structurally losing configs.
        tp = float(trial_config.get("take_profit_pct", 2.0))
        sl = float(trial_config.get("stop_loss_pct", 1.0))
        if tp < sl * 0.75:
            n_pruned += 1
            raise optuna.exceptions.TrialPruned()

        try:
            import asyncio as _asyncio

            # asyncio.run() creates a fresh event loop in the current thread,
            # which is safe because objective_fn runs in a ThreadPoolExecutor
            # (study.optimize is dispatched via run_in_executor below).
            aggregated_metrics = _asyncio.run(_evaluate_candidate_metrics(trial_config, is_bars))
        except Exception as exc:
            import traceback
            logger.warning("Trial %d failed: %s\n%s", trial.number, exc, traceback.format_exc())
            n_pruned += 1
            raise optuna.exceptions.TrialPruned()

        total_trades = int(aggregated_metrics["total_trades"])
        sharpe = float(aggregated_metrics["sharpe_ratio"])
        avg_win_rate = float(aggregated_metrics["win_rate"])
        avg_return = float(aggregated_metrics["total_return_pct"])
        worst_drawdown = float(aggregated_metrics["max_drawdown_pct"])
        avg_profit_factor = float(aggregated_metrics["profit_factor"])
        n_actual_folds = int(aggregated_metrics["n_folds"])

        # Penalize under-trading — fewer than MIN_TRADES_THRESHOLD trades has
        # no statistical validity.  A hard cliff at the threshold was gamed by
        # the optimizer (park at exactly the minimum, minimise total loss, get
        # a near-zero negative Sharpe that beats every higher-trade config).
        # Instead: apply a smooth gradient below the floor so Optuna gets a
        # directional signal toward more trades.
        #   - 0  trades  → -30   (floor)
        #   - 10 trades  → -20   (halfway)
        #   - 19 trades  → -10.5 (just below threshold)
        #   - 20+ trades → sharpe (normal scoring)
        if total_trades < MIN_TRADES_THRESHOLD:
            deficit_frac = (MIN_TRADES_THRESHOLD - total_trades) / MIN_TRADES_THRESHOLD
            obj_value = -10.0 * (1.0 + 2.0 * deficit_frac)
        else:
            obj_value = float(aggregated_metrics.get(objective) or 0.0)
            # Extra penalty for extreme drawdown (worst fold drives this)
            if worst_drawdown > 50:
                obj_value -= (worst_drawdown - 50) * 0.1

        trial_records.append({
            "trial": trial.number,
            "params": trial_params,
            "metrics": {
                "sharpe_ratio": sharpe,
                "win_rate": avg_win_rate,
                "total_return_pct": avg_return,
                "max_drawdown_pct": worst_drawdown,
                "total_trades": total_trades,
                "profit_factor": avg_profit_factor,
            },
            "objective_value": obj_value,
            "pruned": False,
            "n_folds": n_actual_folds,
        })

        if progress_callback and _main_loop is not None:
            import asyncio as _asyncio
            try:
                # objective_fn runs in a ThreadPoolExecutor thread — asyncio.run()
                # would create a nested event loop (forbidden on running loops) or an
                # isolated loop that cannot share connections with the main loop.
                # run_coroutine_threadsafe schedules the callback on the main loop and
                # blocks the worker thread until it completes (timeout=5s to avoid hang).
                future = _asyncio.run_coroutine_threadsafe(
                    progress_callback(trial.number + 1, n_trials, trial_records[-1]),
                    _main_loop,
                )
                future.result(timeout=5)
            except Exception:
                pass

        return obj_value

    # Capture the main event loop before dispatching to thread pool so the
    # progress_callback can schedule onto it via run_coroutine_threadsafe.
    import asyncio
    _main_loop = asyncio.get_event_loop()

    # Create study with TPE sampler (Tree-structured Parzen Estimator)
    # This is the core Bayesian optimization algorithm
    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=max(5, n_trials // 5))
    study = optuna.create_study(direction="maximize", sampler=sampler)

    # Run Optuna in a thread pool — study.optimize is synchronous and must not
    # block the FastAPI event loop.
    await _main_loop.run_in_executor(
        None,
        lambda: study.optimize(objective_fn, n_trials=n_trials, show_progress_bar=False),
    )

    completed = [t for t in study.trials if t.state.name == "COMPLETE"]
    if not completed:
        raise ValueError(
            f"All {n_trials} Optuna trials were pruned or failed. "
            "Check that your symbols are valid, the date range has data, "
            "and the strategy config has at least one tunable numeric parameter."
        )

    best_trial = study.best_trial
    best_params: dict[str, Any] = {}
    for spec in specs:
        safe_name = spec.name.replace(".", "__")
        if safe_name in best_trial.params:
            best_params[spec.name] = best_trial.params[safe_name]

    best_record = next(
        (r for r in trial_records if r["trial"] == best_trial.number),
        {"metrics": {}}
    )

    importances: dict[str, float] = {}
    try:
        raw_importances = optuna.importance.get_param_importances(study)
        for spec in specs:
            safe_name = spec.name.replace(".", "__")
            if safe_name in raw_importances:
                importances[spec.name] = round(raw_importances[safe_name], 4)
    except Exception:
        pass

    logger.info(
        "Optimization complete: best objective=%.4f at trial %d (%d/%d completed)",
        best_trial.value, best_trial.number, len(completed), n_trials,
    )
    logger.info("Best params: %s", best_params)

    best_config = copy.deepcopy(base_config)
    for path, value in best_params.items():
        _apply_dot_path(best_config, path, value)
    best_config["strategy_id"] = "optuna_best"
    best_config["strategy_type"] = strategy_type

    # ── Walk-forward validation gate ─────────────────────────────────────────
    # Validate the best parameters on true anchor/test folds:
    #   - IS Sharpe: full backtest over the anchor bars
    #   - OOS Sharpe: prime on the anchor, then score only the following test window
    validation_metrics: dict[str, float] = {}
    validation_folds = _build_anchor_test_folds(
        is_bars,
        int(backtest_config.get("walk_forward_folds", 1)),
    )
    if validation_folds:
        logger.info(
            "Running walk-forward validation for best params across %d anchor/test folds…",
            len(validation_folds),
        )
        is_sharpes: list[float] = []
        oos_sharpes: list[float] = []
        for anchor_bars, test_bars in validation_folds:
            fold_config = _clamp_training_window(best_config, anchor_bars)
            is_metrics = await _run_metrics_for_bars(fold_config, anchor_bars)
            oos_metrics = await _run_primed_test_metrics(fold_config, anchor_bars, test_bars)
            is_sharpes.append(float(is_metrics.get("sharpe_ratio") or 0.0))
            oos_sharpes.append(float(oos_metrics.get("sharpe_ratio") or 0.0))

        avg_is_sharpe = sum(is_sharpes) / len(is_sharpes) if is_sharpes else 0.0
        avg_oos_sharpe = sum(oos_sharpes) / len(oos_sharpes) if oos_sharpes else 0.0
        oos_is_ratio = _compute_oos_is_sharpe_ratio(avg_is_sharpe, avg_oos_sharpe)
        validation_metrics = {
            "walk_forward_folds": float(len(validation_folds)),
            "walk_forward_is_sharpe": avg_is_sharpe,
            "walk_forward_oos_sharpe": avg_oos_sharpe,
            "walk_forward_oos_is_sharpe_ratio": oos_is_ratio,
            "walk_forward_oos_is_threshold": WALK_FORWARD_OOS_IS_SHARPE_THRESHOLD,
        }
        logger.info(
            "Walk-forward validation: IS sharpe=%.3f, OOS sharpe=%.3f, OOS/IS ratio=%.3f",
            avg_is_sharpe,
            avg_oos_sharpe,
            oos_is_ratio,
        )
        if oos_is_ratio < WALK_FORWARD_OOS_IS_SHARPE_THRESHOLD:
            raise ValueError(
                "Walk-forward validation failed: "
                f"OOS/IS Sharpe ratio {oos_is_ratio:.3f} < "
                f"{WALK_FORWARD_OOS_IS_SHARPE_THRESHOLD:.3f}"
            )

    robustness_result = await _evaluate_parameter_robustness(
        best_config=best_config,
        best_params=best_params,
        specs=specs,
        best_sharpe=float(best_record["metrics"].get("sharpe_ratio") or 0.0),
        evaluate_metrics=lambda cfg: _evaluate_candidate_metrics(cfg, is_bars),
    )
    validation_metrics.update(robustness_result.as_validation_metrics())
    logger.info(
        "Parameter robustness: median neighbor sharpe=%.3f, best sharpe=%.3f, ratio=%.3f (%d neighbors)",
        robustness_result.neighbor_median_sharpe,
        robustness_result.best_sharpe,
        robustness_result.neighbor_sharpe_ratio,
        robustness_result.neighbors_tested,
    )
    if not robustness_result.passed:
        raise ValueError(
            "Parameter robustness validation failed: "
            f"neighbor median Sharpe ratio {robustness_result.neighbor_sharpe_ratio:.3f} < "
            f"{PARAMETER_ROBUSTNESS_SHARPE_THRESHOLD:.3f}"
        )

    # ── OOS evaluation ────────────────────────────────────────────────────────
    # Run the best parameters on the held-out OOS bars (never seen by Optuna).
    # Skipped when oos_holdout_pct == 0 (oos_bars is empty).
    oos_metrics_dict: dict[str, float] = {}
    if oos_bars:
        logger.info("Running OOS evaluation on held-out bars…")
        try:
            oos_metrics_dict = {
                k: v for k, v in (await _run_metrics_for_bars(best_config, oos_bars)).items()
                if isinstance(v, (int, float))
            }
            logger.info(
                "OOS evaluation: sharpe=%.3f, return=%.1f%%, trades=%d",
                oos_metrics_dict.get("sharpe_ratio", 0),
                oos_metrics_dict.get("total_return_pct", 0),
                int(oos_metrics_dict.get("total_trades", 0)),
            )
        except Exception as exc:
            logger.warning("OOS evaluation failed: %s", exc)

    return OptimizationResult(
        best_params=best_params,
        best_metrics=best_record["metrics"],
        all_trials=trial_records,
        n_trials=len(trial_records),
        n_pruned=n_pruned,
        objective_value=best_trial.value,
        parameter_importances=importances,
        oos_metrics=oos_metrics_dict,
        validation_metrics=validation_metrics,
    )
