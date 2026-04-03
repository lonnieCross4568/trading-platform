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
split into N sequential, non-overlapping segments.  A fresh backtest is run on
each segment and the objective is the *average* Sharpe ratio across all folds.
This penalizes strategies that overfit to a single market regime while
preserving parameters that generalize across periods.
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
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


@dataclass
class ParameterSpec:
    """Describes a tunable parameter and its search bounds."""
    name: str          # dot-notation path into the config, e.g. "exitRules.takeProfit.value"
    type: str          # "int" | "float" | "categorical"
    low: float | None = None
    high: float | None = None
    choices: list[Any] | None = None
    log_scale: bool = False   # use log scale for parameters spanning orders of magnitude


@dataclass
class OptimizationResult:
    best_params: dict[str, Any]          # dot-notation path → best value
    best_metrics: dict[str, float]       # sharpe, win_rate, return_pct, etc.
    all_trials: list[dict[str, Any]]     # full trial history for display
    n_trials: int
    n_pruned: int                        # trials cut short for poor early performance
    objective_value: float               # best objective score achieved
    parameter_importances: dict[str, float] = field(default_factory=dict)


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

    # Clamp stored confidence_threshold bounds for old ml_signal strategies
    # that were created with max_value=0.85.  Above ~0.70 the 3-class model
    # almost never fires (P(long) > 0.70 is rare when neutral absorbs ~50%
    # of probability mass), so the optimizer games the threshold by parking at
    # the high end and generating only the minimum number of trades.
    if params_list and strategy_type in ("ml_signal", "ml_signal_swing", "ml_signal_intraday"):
        params_list = [
            {**p, "max_value": min(p.get("max_value", 0.70), 0.70)}
            if p.get("name") == "confidence_threshold" else p
            for p in params_list
        ]

    if params_list:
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
    from datetime import datetime, timezone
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

    logger.info("Pre-loading %s bars for %s…", timeframe, symbols)
    cached_bars: dict[str, list[UnifiedCandle]] = {}
    for sym in symbols:
        bars = await feed.get_bars(sym, timeframe=timeframe, start=start_dt, end=end_dt)
        cached_bars[sym] = bars
        logger.info("  Loaded %d bars for %s", len(bars), sym)

    trial_records: list[dict[str, Any]] = []
    n_pruned = 0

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

        # Resolve strategy class (fresh instance created per fold below)
        strategy_class = get_strategy_class(strategy_type)

        # Build BacktestConfig / BacktestJob
        bt_config = BacktestConfig(
            strategy_version_id=uuid.UUID("00000000-0000-0000-0000-000000000000"),
            start_date=backtest_config["start_date"],
            end_date=backtest_config["end_date"],
            symbols=symbols,
            data_granularity=timeframe,
            initial_capital=backtest_config.get("initial_capital", 10000.0),
            warm_up_periods=backtest_config.get("warm_up_periods", 30),
            use_level2=False,
        )
        job = BacktestJob(
            id=uuid.uuid4(),
            user_id=uuid.UUID("00000000-0000-0000-0000-000000000000"),
            strategy_id=uuid.UUID("00000000-0000-0000-0000-000000000000"),
            strategy_version_id=uuid.UUID("00000000-0000-0000-0000-000000000000"),
            config=bt_config,
            status=BacktestStatus.RUNNING,
        )

        # Walk-forward: split bars and run one backtest per fold, then average.
        # Falls back to a single full-period backtest when walk_forward_folds <= 1.
        n_wf_folds = int(backtest_config.get("walk_forward_folds", 1))
        fold_sets = _split_bars_for_folds(cached_bars, n_wf_folds)

        try:
            import asyncio as _asyncio

            async def _run_fold(strat, bars) -> dict:
                engine = BacktestEngine(strategy=strat, config=bt_config, preloaded_bars=bars)
                result = await engine.run(job)
                return result.metrics.model_dump()

            # asyncio.run() creates a fresh event loop in the current thread,
            # which is safe because objective_fn runs in a ThreadPoolExecutor
            # (study.optimize is dispatched via run_in_executor below).
            fold_metrics_list: list[dict] = []
            for fold_bars in fold_sets:
                # Clamp training_window to fit within this fold's bar count —
                # prevents 0-trade trials when Optuna samples a large window
                # that exceeds the fold size.
                fold_size = min(len(bars) for bars in fold_bars.values()) if fold_bars else 0
                lookahead = int(trial_config.get("lookahead_bars", 5))
                max_window = max(30, fold_size - lookahead - 10)
                sampled_window = int(trial_config.get("training_window", 200))
                fold_config = {**trial_config, "training_window": min(sampled_window, max_window)}
                fold_strategy = strategy_class(config=fold_config)
                fold_metrics_list.append(_asyncio.run(_run_fold(fold_strategy, fold_bars)))
        except Exception as exc:
            import traceback
            logger.warning("Trial %d failed: %s\n%s", trial.number, exc, traceback.format_exc())
            n_pruned += 1
            raise optuna.exceptions.TrialPruned()

        # Aggregate across folds: sum trades, average everything else
        n_actual_folds = len(fold_metrics_list)
        total_trades = sum(int(m.get("total_trades") or 0) for m in fold_metrics_list)
        raw_sharpe = sum(float(m.get("sharpe_ratio") or 0) for m in fold_metrics_list) / n_actual_folds
        # Clamp to [-20, 20] to prevent extreme values (from near-zero equity
        # variance on very few or very uniform trades) from distorting Optuna's
        # surrogate model.  -20 is well below any legitimate strategy floor.
        sharpe = max(-20.0, min(20.0, raw_sharpe))
        avg_win_rate = sum(float(m.get("win_rate") or 0) for m in fold_metrics_list) / n_actual_folds
        avg_return = sum(float(m.get("total_return_pct") or 0) for m in fold_metrics_list) / n_actual_folds
        worst_drawdown = max(float(m.get("max_drawdown_pct") or 0) for m in fold_metrics_list)
        avg_profit_factor = sum(float(m.get("profit_factor") or 0) for m in fold_metrics_list) / n_actual_folds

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
            obj_value = sharpe if objective == "sharpe_ratio" else float(
                sum(float(m.get(objective) or 0) for m in fold_metrics_list) / n_actual_folds
            )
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

        if progress_callback:
            import asyncio as _asyncio
            try:
                _asyncio.run(progress_callback(trial.number + 1, n_trials, trial_records[-1]))
            except Exception:
                pass

        return obj_value

    # Create study with TPE sampler (Tree-structured Parzen Estimator)
    # This is the core Bayesian optimization algorithm
    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=max(5, n_trials // 5))
    study = optuna.create_study(direction="maximize", sampler=sampler)

    # Run Optuna in a thread pool — study.optimize is synchronous and must not
    # block the FastAPI event loop. Each trial uses asyncio.run() internally,
    # which is safe from a worker thread.
    import asyncio
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(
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

    return OptimizationResult(
        best_params=best_params,
        best_metrics=best_record["metrics"],
        all_trials=trial_records,
        n_trials=len(trial_records),
        n_pruned=n_pruned,
        objective_value=best_trial.value,
        parameter_importances=importances,
    )
