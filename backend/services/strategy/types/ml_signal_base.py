"""
MLSignalBase — Abstract base class for ML Signal strategy variants.

All ML Signal strategies (Swing, Intraday) inherit from this class.
Subclasses implement:
  _get_feature_names()          → list of feature name strings
  _compute_extra_features()     → extra feature values beyond the 14-base set
  _confirm_entry()              → optional entry confirmation gate (default: True)

The base handles:
  - Bar history buffering
  - GBM model training (3-class or binary)
  - Feature importance EMA tracking with active mask pruning
  - Exit logic (TP/SL/time/reversal) using intrabar high/low
  - Entry logic (long/short with Kelly sizing, regime filter, edge filter)
  - All indicator math: RSI, MACD, Bollinger %B, ATR
"""
from __future__ import annotations

import abc
import logging
from collections import deque
from contextvars import copy_context
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID

from ..base import BaseStrategy
from core.config import get_settings
from core.correlation import correlation_headers
from core.models.enums import OrderSide, OrderType
from core.models.events import BarEvent, FillEvent, SignalEvent
from ...risk.engine import get_scaling_tier

logger = logging.getLogger(__name__)
settings = get_settings()

# Minimum samples required to attempt training
_MIN_TRAINING_SAMPLES = 30

# ── Base 14-feature set ──────────────────────────────────────────────────────
# Subclasses may extend this list via _get_feature_names().
_BASE_FEATURE_NAMES: list[str] = [
    "ret_1", "ret_3", "ret_5", "ret_10",
    "ret_20", "ret_50",
    "rsi", "macd_hist", "bb_pct_b",
    "atr_pct",
    "vol_ratio",
    "price_pos",
    "sma20_dist",
    "vol_regime",
]
_N_BASE_FEATURES: int = len(_BASE_FEATURE_NAMES)  # 14
_CROSS_ASSET_FEATURE_NAMES: list[str] = [
    "benchmark_ret_1",
    "benchmark_ret_5",
    "benchmark_ret_20",
    "relative_strength_5",
    "relative_strength_20",
    "benchmark_corr_20",
    "benchmark_beta_20",
]


@dataclass
class _TrainingCandidate:
    deployable: bool
    model: Any | None = None
    active_mask: list[bool] | None = None
    feat_imp_ema: list[float] | None = None
    drift_baseline: dict[str, Any] | None = None
    drift_recent_rows: list[list[float]] | None = None
    validation_metrics: dict[str, Any] | None = None
    model_hyperparameters: dict[str, Any] | None = None


@dataclass
class _KellySizingResult:
    size_pct: float
    full_kelly_pct: float
    applied_kelly_pct: float
    base_cap_pct: float
    risk_budget_pct: float
    risk_cap_pct: float
    odds: float
    capped_by: list[str]
    below_min_floor: bool = False


@dataclass
class _PreparedFeatureVector:
    names: list[str]
    values: list[float]


@dataclass
class _PredictionSnapshot:
    prob_long: float
    prob_short: float
    class_probs: dict[int, float] | None
    agreement_ok: bool
    agreement_side: OrderSide | None
    ensemble_enabled: bool
    context: dict[str, Any]


class _WeightedVotingEnsembleModel:
    def __init__(
        self,
        *,
        primary_model: Any,
        secondary_model: Any,
        primary_name: str,
        secondary_name: str,
        primary_weight: float,
        secondary_weight: float,
        require_agreement: bool,
    ) -> None:
        self.primary_model = primary_model
        self.secondary_model = secondary_model
        self.primary_name = primary_name
        self.secondary_name = secondary_name
        self.primary_weight = primary_weight
        self.secondary_weight = secondary_weight
        self.require_agreement = require_agreement
        self.classes_: list[int] = []
        self.shap_base_model = primary_model

    def fit(self, X: Any, y: Any) -> "_WeightedVotingEnsembleModel":
        self.primary_model.fit(X, y)
        self.secondary_model.fit(X, y)
        primary_classes = [int(cls) for cls in getattr(self.primary_model, "classes_", [])]
        secondary_classes = [int(cls) for cls in getattr(self.secondary_model, "classes_", [])]
        combined = primary_classes or secondary_classes
        if secondary_classes and secondary_classes != combined:
            combined = sorted(set(primary_classes) | set(secondary_classes))
        self.classes_ = list(combined)
        return self

    def _aligned_probabilities(self, model: Any, probabilities: Any) -> list[list[float]]:
        classes = [int(cls) for cls in getattr(model, "classes_", [])]
        if not self.classes_:
            self.classes_ = list(classes)
        index_by_class = {cls: idx for idx, cls in enumerate(classes)}
        aligned: list[list[float]] = []
        for row in probabilities:
            row_values = [float(value) for value in row]
            aligned.append([row_values[index_by_class[cls]] if cls in index_by_class else 0.0 for cls in self.classes_])
        return aligned

    def component_predict_proba(self, X: Any) -> dict[str, list[list[float]]]:
        primary = self._aligned_probabilities(self.primary_model, self.primary_model.predict_proba(X))
        secondary = self._aligned_probabilities(self.secondary_model, self.secondary_model.predict_proba(X))
        return {
            self.primary_name: primary,
            self.secondary_name: secondary,
        }

    def predict_proba(self, X: Any) -> list[list[float]]:
        components = self.component_predict_proba(X)
        primary_rows = components[self.primary_name]
        secondary_rows = components[self.secondary_name]
        blended: list[list[float]] = []
        for primary_row, secondary_row in zip(primary_rows, secondary_rows):
            blended.append([
                self.primary_weight * primary_value + self.secondary_weight * secondary_value
                for primary_value, secondary_value in zip(primary_row, secondary_row)
            ])
        return blended

    def predict(self, X: Any) -> list[int]:
        probabilities = self.predict_proba(X)
        predictions: list[int] = []
        for row in probabilities:
            if not row:
                predictions.append(0)
                continue
            best_idx = max(range(len(row)), key=row.__getitem__)
            predictions.append(int(self.classes_[best_idx]))
        return predictions

    @property
    def feature_importances_(self) -> list[float]:
        primary_importances = getattr(self.primary_model, "feature_importances_", None)
        secondary_importances = getattr(self.secondary_model, "feature_importances_", None)
        if primary_importances is None and secondary_importances is None:
            raise AttributeError("feature_importances_ unavailable")
        if primary_importances is None:
            return list(secondary_importances)
        if secondary_importances is None:
            return list(primary_importances)
        return [
            self.primary_weight * float(primary_value) + self.secondary_weight * float(secondary_value)
            for primary_value, secondary_value in zip(primary_importances, secondary_importances)
        ]


def _forward_path_label(
    highs: list[float],
    lows: list[float],
    entry_close: float,
    start: int,
    end: int,
    tp_pct: float,
    sl_pct: float,
    use_multiclass: bool,
) -> int:
    """
    Simulate the intrabar exit mechanism over bars [start, end] for a hypothetical
    long entry at entry_close.  Returns:
      1 = long won (TP touched before SL)
      2 = short won (SL touched before TP) — only when use_multiclass=True
      0 = neither triggered (time exit / neutral)

    Mirrors the exit logic in on_bar() so training labels match live behaviour.
    A long label (1) means TP hit first; a short label (2) means SL hit first.
    Neutral (0) means neither was touched in the lookahead window.
    """
    tp_price = entry_close * (1 + tp_pct)
    sl_price = entry_close * (1 - sl_pct)

    for bar_idx in range(start, end + 1):
        bar_high = highs[bar_idx]
        bar_low = lows[bar_idx]

        tp_hit = bar_high >= tp_price
        sl_hit = bar_low <= sl_price

        # When both TP and SL are touched on the same bar, the outcome is
        # ambiguous — treat as neutral to avoid mislabelling.
        if tp_hit and sl_hit:
            return 0
        if sl_hit:
            return 2 if use_multiclass else 0
        if tp_hit:
            return 1

    return 0


class MLSignalBase(BaseStrategy, abc.ABC):
    """
    Abstract base for ML Signal strategy variants.

    Subclasses provide additional features via ``_compute_extra_features``
    and may gate entries via ``_confirm_entry``.
    """

    STRATEGY_TYPE: str = ""
    DISPLAY_NAME: str = ""

    # ── Feature registry ─────────────────────────────────────────────────

    def _get_feature_names(self) -> list[str]:
        """Return the ordered list of feature names used by this variant.
        Override in subclasses to extend beyond the base 14."""
        return list(_BASE_FEATURE_NAMES) + self._cross_asset_feature_names()

    def _get_n_features(self) -> int:
        return len(self._get_feature_names())

    def _history_buffer_maxlen(self) -> int:
        training_window = int(self.config.get("training_window", 200))
        lookahead = int(self.config.get("lookahead_bars", 5))
        return training_window + lookahead + 60

    def _cross_asset_features_enabled(self) -> bool:
        return bool(
            self.config.get("cross_asset_features_enabled", False)
            or self.config.get("use_cross_asset_features", False)
            or self.config.get("cross_asset_reference_symbols")
            or self.config.get("cross_asset_reference_symbol")
        )

    def _cross_asset_feature_names(self) -> list[str]:
        if not self._cross_asset_features_enabled():
            return []
        return list(_CROSS_ASSET_FEATURE_NAMES)

    # ── Initialization ────────────────────────────────────────────────────

    def _setup_indicators(self, symbol: str) -> None:
        n_features = self._get_n_features()
        if not hasattr(self, "_bar_history"):
            self._bar_history: dict[str, deque[tuple[float, float, float, float, float]]] = {}
            self._bar_timestamps: dict[str, deque[datetime]] = {}
            self._context_bar_history: dict[str, deque[tuple[datetime, float]]] = {}
            self._model: dict[str, Any] = {}
            self._model_trained: dict[str, bool] = {}
            self._bars_since_retrain: dict[str, int] = {}
            self._position_bars_held: dict[str, int] = {}
            self._feat_imp_ema: dict[str, list[float]] = {}
            self._active_mask: dict[str, list[bool]] = {}
            # Background retraining state (PERF-02)
            # _stable_prediction_mask holds the frozen mask used for predictions
            # while a background retrain is in progress, preventing model/mask
            # dimension mismatches mid-training.
            self._stable_prediction_mask: dict[str, list[bool]] = {}
            self._retrain_futures: dict[str, Any] = {}
            self._confidence_ema: dict[str, float | None] = {}
            self._trade_outcomes: dict[str, deque[int]] = {}
            self._closed_trade_returns: dict[str, deque[tuple[datetime, float]]] = {}
            self._recent_feature_vectors: dict[str, deque[list[float]]] = {}
            self._drift_baseline: dict[str, dict[str, Any]] = {}
            self._concept_drift_state: dict[str, dict[str, Any]] = {}
            self._edge_decay_state: dict[str, dict[str, Any]] = {}
            self._validation_metrics: dict[str, dict[str, Any]] = {}
            self._model_hyperparameters: dict[str, dict[str, Any]] = {}
            self._background_retrain_counts: dict[str, int] = {}
            self._kelly_warning_keys: set[str] = set()
            self._shap_explainers: dict[str, Any] = {}
            self._shap_explainer_model_ids: dict[str, int | None] = {}
            self._shap_warning_keys: set[str] = set()
            import concurrent.futures
            self._retrain_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"ml_retrain_{self.__class__.__name__}",
            )
            self._analysis_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"ml_analysis_{self.__class__.__name__}",
            )

        max_buf = self._history_buffer_maxlen()
        self._bar_history[symbol] = deque(maxlen=max_buf)
        self._bar_timestamps[symbol] = deque(maxlen=max_buf)
        self._model[symbol] = None
        self._model_trained[symbol] = False
        self._shap_explainers[symbol] = None
        self._shap_explainer_model_ids[symbol] = None
        self._bars_since_retrain[symbol] = 0
        self._position_bars_held[symbol] = 0
        self._feat_imp_ema[symbol] = [1.0 / n_features] * n_features
        self._active_mask[symbol] = [True] * n_features
        self._retrain_futures[symbol] = None
        self._confidence_ema[symbol] = None
        self._trade_outcomes[symbol] = deque(
            maxlen=max(int(self.config.get("drift_trade_window", 20)), 5)
        )
        self._closed_trade_returns[symbol] = deque(
            maxlen=max(int(self.config.get("edge_decay_max_trade_samples", 500)), 60)
        )
        self._recent_feature_vectors[symbol] = deque(
            maxlen=max(int(self.config.get("drift_feature_window", 30)), 5)
        )
        self._drift_baseline[symbol] = {}
        self._model_hyperparameters[symbol] = self._resolved_model_hyperparameters(symbol)
        self._background_retrain_counts[symbol] = 0
        self._validation_metrics[symbol] = {
            "enabled": True,
            "train_samples": 0,
            "validation_samples": 0,
            "train_accuracy": None,
            "validation_accuracy": None,
            "accuracy_gap": None,
            "train_confidence": None,
            "passed": None,
            "reason": "",
            "model_hyperparameters": dict(self._model_hyperparameters[symbol]),
            "hyperparameter_tuning": {
                "enabled": False,
                "executed": False,
                "reason": "not_attempted",
            },
        }
        self._concept_drift_state[symbol] = {
            "paused": False,
            "retrain_attempted": False,
            "pause_reason": "",
            "reasons": [],
            "rolling_win_rate": None,
            "feature_breach_count": 0,
            "max_feature_zscore": 0.0,
            "confidence_ema": None,
        }
        self._edge_decay_state[symbol] = {
            "paused": False,
            "pause_reason": "",
            "rolling_sharpe": None,
            "baseline_sharpe": None,
            "threshold_sharpe": None,
            "recent_trade_count": 0,
            "baseline_trade_count": 0,
            "below_threshold_days": 0,
            "last_eval_date": None,
            "analysis_requested": False,
            "analysis_status": "idle",
        }

    def _warn_invalid_kelly_once(
        self,
        symbol: str,
        *,
        take_profit_pct: float,
        stop_loss_pct: float,
    ) -> None:
        key = f"{symbol}:invalid_kelly:{take_profit_pct}:{stop_loss_pct}"
        if key in self._kelly_warning_keys:
            return
        self._kelly_warning_keys.add(key)
        logger.warning(
            "%s %s disabled Kelly sizing because take_profit_pct=%s and stop_loss_pct=%s "
            "must both be positive",
            self.__class__.__name__,
            symbol,
            take_profit_pct,
            stop_loss_pct,
        )

    # ── Warm-up support ───────────────────────────────────────────────────

    def _update_indicators(self, event: BarEvent) -> None:
        """Accumulate bar history during engine warm-up."""
        self._append_bar(event.candle)

    def _append_bar(self, candle: Any) -> None:
        """Append a candle to the bar history buffer and trim to max size."""
        sym = candle.symbol
        if sym not in self._bar_history:
            return
        self._record_entry_filter_bar(candle)
        self._bar_timestamps[sym].append(self._coerce_utc(candle.timestamp).replace(tzinfo=None))
        self._bar_history[sym].append((
            float(candle.open),
            float(candle.high),
            float(candle.low),
            float(candle.close),
            float(candle.volume),
        ))

    def get_context_symbols(self, trading_symbols: list[str]) -> list[str]:
        if not self._cross_asset_features_enabled():
            return []

        trading_symbol_set = set(trading_symbols)
        resolved: list[str] = []
        seen: set[str] = set()
        for symbol in trading_symbols:
            reference_symbol = self._cross_asset_reference_symbol(symbol)
            if not reference_symbol or reference_symbol in trading_symbol_set or reference_symbol in seen:
                continue
            seen.add(reference_symbol)
            resolved.append(reference_symbol)
        return resolved

    def on_context_bar(self, event: BarEvent) -> None:
        symbol = event.candle.symbol
        history = self._context_bar_history.get(symbol)
        if history is None:
            history = deque(maxlen=self._history_buffer_maxlen())
            self._context_bar_history[symbol] = history
        history.append((
            event.timestamp,
            float(event.candle.close),
        ))

    def _cross_asset_reference_symbol(self, symbol: str) -> str | None:
        configured = self.config.get("cross_asset_reference_symbols")
        if isinstance(configured, dict):
            for key in (symbol, symbol.upper(), symbol.lower(), "*", "default"):
                value = configured.get(key)
                if isinstance(value, str) and value.strip():
                    reference_symbol = value.strip()
                    return reference_symbol if reference_symbol != symbol else None

        global_reference = self.config.get("cross_asset_reference_symbol")
        if isinstance(global_reference, str) and global_reference.strip():
            reference_symbol = global_reference.strip()
            return reference_symbol if reference_symbol != symbol else None

        normalized = symbol.upper().replace("-", "/")
        if "/" in symbol:
            if normalized.startswith("BTC/"):
                return "ETH/USD"
            return None

        benchmark_symbol = str(self.config.get("benchmark_symbol", "SPY")).strip()
        if not benchmark_symbol or benchmark_symbol == symbol:
            return None
        return benchmark_symbol

    def on_fill(self, event: FillEvent) -> None:
        existing = self._open_positions.get(event.symbol)
        pre_side = existing.get("side") if existing else None
        pre_qty = float(existing.get("quantity", 0.0)) if existing else 0.0
        pre_entry = float(existing.get("entry_price", 0.0)) if existing else 0.0

        super().on_fill(event)

        if existing is None or pre_qty <= 0:
            return

        closed_trade = False
        pnl = 0.0
        fill_qty = min(float(event.quantity), pre_qty)
        if pre_side == OrderSide.BUY and event.side == OrderSide.SELL:
            post = self._open_positions.get(event.symbol)
            closed_trade = post is None or post.get("side") != OrderSide.BUY
            pnl = (float(event.price) - pre_entry) * fill_qty
        elif pre_side == OrderSide.SELL and event.side == OrderSide.BUY:
            post = self._open_positions.get(event.symbol)
            closed_trade = post is None or post.get("side") != OrderSide.SELL
            pnl = (pre_entry - float(event.price)) * fill_qty

        if closed_trade:
            self._position_bars_held[event.symbol] = 0
            self._trade_outcomes[event.symbol].append(1 if pnl > 0 else 0)
            notional = pre_entry * fill_qty
            if notional > 1e-8:
                self._closed_trade_returns[event.symbol].append(
                    (self._coerce_utc(event.timestamp), pnl / notional)
                )

    @staticmethod
    def _trade_sharpe_ratio(returns: list[float]) -> float:
        if len(returns) < 2:
            return 0.0
        mean_return = sum(returns) / len(returns)
        variance = sum((ret - mean_return) ** 2 for ret in returns) / (len(returns) - 1)
        if variance <= 1e-12:
            return 0.0
        return mean_return / (variance ** 0.5)

    def _edge_decay_session_date(self, timestamp: datetime) -> date:
        return self._coerce_utc(timestamp).astimezone(self._session_timezone()).date()

    @staticmethod
    def _validated_uuid_str(value: Any) -> str | None:
        if value in (None, ""):
            return None
        try:
            return str(UUID(str(value)))
        except (TypeError, ValueError):
            return None

    def _compute_edge_decay_metrics(
        self,
        symbol: str,
        as_of: datetime,
    ) -> dict[str, Any] | None:
        trade_history = list(self._closed_trade_returns.get(symbol, []))
        rolling_window = max(2, int(self.config.get("edge_decay_rolling_trades", 30)))
        baseline_days = max(1, int(self.config.get("edge_decay_baseline_days", 90)))
        baseline_min_trades = max(
            rolling_window,
            int(self.config.get("edge_decay_min_baseline_trades", rolling_window)),
        )
        threshold_ratio = float(self.config.get("edge_decay_threshold_ratio", 0.5))

        if len(trade_history) < rolling_window:
            return None

        cutoff = self._coerce_utc(as_of) - timedelta(days=baseline_days)
        recent_returns = [ret for _, ret in trade_history[-rolling_window:]]
        baseline_returns = [ret for ts, ret in trade_history if ts >= cutoff]
        rolling_sharpe = self._trade_sharpe_ratio(recent_returns)
        baseline_sharpe = self._trade_sharpe_ratio(baseline_returns)
        threshold_sharpe = baseline_sharpe * threshold_ratio
        eligible = len(baseline_returns) >= baseline_min_trades and baseline_sharpe > 0

        return {
            "eligible": eligible,
            "recent_trade_count": len(recent_returns),
            "baseline_trade_count": len(baseline_returns),
            "rolling_sharpe": rolling_sharpe,
            "baseline_sharpe": baseline_sharpe,
            "threshold_sharpe": threshold_sharpe,
            "threshold_ratio": threshold_ratio,
            "below_threshold": eligible and rolling_sharpe < threshold_sharpe,
            "reason": "" if eligible else "insufficient_baseline_or_non_positive_sharpe",
        }

    def _build_edge_decay_analysis_request(
        self,
        symbol: str,
        metrics: dict[str, Any],
    ) -> tuple[str, dict[str, Any]] | None:
        strategy_id = self._validated_uuid_str(self.strategy_id)
        user_id = self._validated_uuid_str(self.config.get("user_id"))
        if strategy_id is None or user_id is None:
            return None

        url = f"{settings.ai_service_url.rstrip('/')}/analyze/{strategy_id}"
        payload = {
            "strategy_config": self.config,
            "user_id": user_id,
            "backtest_results": [],
            "live_performance": {
                "total_trades": int(metrics.get("recent_trade_count", 0) or 0),
                "sharpe_ratio": float(metrics.get("rolling_sharpe", 0.0) or 0.0),
                "edge_decay": {
                    "symbol": symbol,
                    "rolling_sharpe": float(metrics.get("rolling_sharpe", 0.0) or 0.0),
                    "baseline_sharpe": float(metrics.get("baseline_sharpe", 0.0) or 0.0),
                    "threshold_sharpe": float(metrics.get("threshold_sharpe", 0.0) or 0.0),
                    "recent_trade_count": int(metrics.get("recent_trade_count", 0) or 0),
                    "baseline_trade_count": int(metrics.get("baseline_trade_count", 0) or 0),
                    "below_threshold_days": int(
                        self._edge_decay_state[symbol].get("below_threshold_days", 0) or 0
                    ),
                },
            },
            "force": True,
            "no_auto_apply": True,
        }
        return url, payload

    @staticmethod
    def _dispatch_edge_decay_analysis_request(url: str, payload: dict[str, Any]) -> None:
        import httpx

        response = httpx.post(
            url,
            json=payload,
            timeout=5.0,
            headers=correlation_headers(),
        )
        response.raise_for_status()

    def _schedule_edge_decay_analysis(self, symbol: str, metrics: dict[str, Any]) -> None:
        state = self._edge_decay_state[symbol]
        if state.get("analysis_requested"):
            return

        request = self._build_edge_decay_analysis_request(symbol, metrics)
        state["analysis_requested"] = True
        if request is None:
            state["analysis_status"] = "skipped_missing_ids"
            logger.warning(
                "%s %s edge decay analysis skipped: valid strategy_id/user_id not available",
                self.__class__.__name__,
                symbol,
            )
            return

        url, payload = request
        state["analysis_status"] = "queued"

        def _send() -> None:
            try:
                self._dispatch_edge_decay_analysis_request(url, payload)
            except Exception as exc:
                logger.warning(
                    "%s %s edge decay analysis trigger failed: %s",
                    self.__class__.__name__,
                    symbol,
                    exc,
                )

        self._analysis_executor.submit(copy_context().run, _send)

    def _handle_edge_decay(self, symbol: str, timestamp: datetime) -> bool:
        if not bool(self.config.get("edge_decay_enabled", True)):
            return False

        state = self._edge_decay_state[symbol]
        if state.get("paused"):
            return True

        session_date = self._edge_decay_session_date(timestamp)
        if state.get("last_eval_date") == session_date:
            return False

        state["last_eval_date"] = session_date
        metrics = self._compute_edge_decay_metrics(symbol, timestamp)
        if metrics is None:
            state["below_threshold_days"] = 0
            state["rolling_sharpe"] = None
            state["baseline_sharpe"] = None
            state["threshold_sharpe"] = None
            state["recent_trade_count"] = len(self._closed_trade_returns.get(symbol, []))
            state["baseline_trade_count"] = 0
            return False

        state["rolling_sharpe"] = float(metrics["rolling_sharpe"])
        state["baseline_sharpe"] = float(metrics["baseline_sharpe"])
        state["threshold_sharpe"] = float(metrics["threshold_sharpe"])
        state["recent_trade_count"] = int(metrics["recent_trade_count"])
        state["baseline_trade_count"] = int(metrics["baseline_trade_count"])

        if not metrics["eligible"]:
            if state.get("below_threshold_days", 0) > 0:
                logger.info(
                    "%s %s edge decay counter reset: %s",
                    self.__class__.__name__,
                    symbol,
                    metrics["reason"],
                )
            state["below_threshold_days"] = 0
            return False

        if not metrics["below_threshold"]:
            if state.get("below_threshold_days", 0) > 0:
                logger.info(
                    "%s %s edge decay counter reset (rolling_sharpe=%.3f baseline=%.3f)",
                    self.__class__.__name__,
                    symbol,
                    float(metrics["rolling_sharpe"]),
                    float(metrics["baseline_sharpe"]),
                )
            state["below_threshold_days"] = 0
            return False

        state["below_threshold_days"] = int(state.get("below_threshold_days", 0) or 0) + 1
        consecutive_days = max(1, int(self.config.get("edge_decay_consecutive_days", 5)))
        if state["below_threshold_days"] < consecutive_days:
            logger.info(
                "%s %s edge decay warning day %d/%d (rolling_sharpe=%.3f < threshold=%.3f)",
                self.__class__.__name__,
                symbol,
                state["below_threshold_days"],
                consecutive_days,
                float(metrics["rolling_sharpe"]),
                float(metrics["threshold_sharpe"]),
            )
            return False

        threshold_ratio = float(metrics.get("threshold_ratio", 0.5) or 0.5)
        state["paused"] = True
        state["pause_reason"] = (
            f"edge decay: rolling 30-trade sharpe {float(metrics['rolling_sharpe']):.3f} "
            f"below threshold {float(metrics['threshold_sharpe']):.3f} "
            f"({threshold_ratio:.0%} of 90-day baseline {float(metrics['baseline_sharpe']):.3f}) "
            f"for {consecutive_days} consecutive days"
        )
        logger.warning(
            "%s %s paused due to edge decay: %s",
            self.__class__.__name__,
            symbol,
            state["pause_reason"],
        )
        self._schedule_edge_decay_analysis(symbol, metrics)
        return True

    def _prediction_confidence(
        self,
        *,
        prob_long: float,
        prob_short: float,
        class_probs: dict[int, float] | None = None,
    ) -> float:
        if class_probs:
            return max(class_probs.values()) if class_probs else 0.0
        return max(prob_long, prob_short)

    def _update_confidence_ema(self, symbol: str, confidence: float) -> None:
        alpha = float(self.config.get("drift_confidence_alpha", 0.2))
        prev = self._confidence_ema.get(symbol)
        if prev is None:
            self._confidence_ema[symbol] = confidence
        else:
            self._confidence_ema[symbol] = confidence * alpha + prev * (1 - alpha)
        self._concept_drift_state[symbol]["confidence_ema"] = self._confidence_ema[symbol]

    def _effective_max_risk_per_trade_pct(self) -> float:
        configured = self.config.get("max_risk_per_trade_pct")
        if configured is not None:
            try:
                return max(float(configured) / 100, 0.0)
            except (TypeError, ValueError):
                return 0.0

        tier = get_scaling_tier(self.current_equity)
        return max(float(tier.max_risk_per_trade_pct) / 100, 0.0)

    def _compute_kelly_size_pct(self, symbol: str, probability: float) -> _KellySizingResult:
        try:
            base_cap_pct = max(float(self.config.get("position_size_pct", 5.0)) / 100, 0.0)
        except (TypeError, ValueError):
            base_cap_pct = 0.0

        try:
            kelly_fraction = float(self.config.get("kelly_fraction", 0.5))
        except (TypeError, ValueError):
            kelly_fraction = 0.5
        kelly_fraction = min(max(kelly_fraction, 0.0), 1.0)

        try:
            tp_pct = float(self.config.get("take_profit_pct", 2.0)) / 100
        except (TypeError, ValueError):
            tp_pct = 0.0
        try:
            sl_pct = float(self.config.get("stop_loss_pct", 1.0)) / 100
        except (TypeError, ValueError):
            sl_pct = 0.0

        risk_budget_pct = self._effective_max_risk_per_trade_pct()
        if tp_pct <= 0 or sl_pct <= 0:
            self._warn_invalid_kelly_once(
                symbol,
                take_profit_pct=tp_pct,
                stop_loss_pct=sl_pct,
            )
            return _KellySizingResult(
                size_pct=0.0,
                full_kelly_pct=0.0,
                applied_kelly_pct=0.0,
                base_cap_pct=base_cap_pct,
                risk_budget_pct=risk_budget_pct,
                risk_cap_pct=0.0,
                odds=0.0,
                capped_by=["invalid_tp_sl"],
            )

        p = min(max(probability, 0.0), 1.0)
        odds = tp_pct / sl_pct
        full_kelly_pct = max((p * odds - (1 - p)) / odds, 0.0)
        applied_kelly_pct = full_kelly_pct * kelly_fraction
        risk_cap_pct = risk_budget_pct / sl_pct if risk_budget_pct > 0 else 0.0

        size_pct = applied_kelly_pct
        capped_by: list[str] = []
        if base_cap_pct <= 0:
            size_pct = 0.0
            capped_by.append("position_size_pct")
        elif size_pct > base_cap_pct:
            size_pct = base_cap_pct
            capped_by.append("position_size_pct")

        if risk_cap_pct >= 0 and size_pct > risk_cap_pct:
            size_pct = risk_cap_pct
            capped_by.append("max_risk_per_trade_pct")

        try:
            kelly_min_pct = max(float(self.config.get("kelly_min_pct", 0.0)) / 100, 0.0)
        except (TypeError, ValueError):
            kelly_min_pct = 0.0
        below_min_floor = False
        if kelly_min_pct > 0 and 0 < size_pct < kelly_min_pct:
            size_pct = 0.0
            capped_by.append("kelly_min_pct")
            below_min_floor = True

        return _KellySizingResult(
            size_pct=size_pct,
            full_kelly_pct=full_kelly_pct,
            applied_kelly_pct=applied_kelly_pct,
            base_cap_pct=base_cap_pct,
            risk_budget_pct=risk_budget_pct,
            risk_cap_pct=risk_cap_pct,
            odds=odds,
            capped_by=capped_by,
            below_min_floor=below_min_floor,
        )

    def _size_pct_to_quantity(self, symbol: str, close: float, size_pct: float) -> Decimal:
        if close <= 0 or size_pct <= 0:
            return Decimal("0")

        size_fraction = Decimal(str(round(size_pct, 12)))
        budget = self.current_equity * size_fraction
        price = Decimal(str(close))
        if price <= 0:
            return Decimal("0")
        raw_qty = budget / price
        if "/" in symbol:
            qty: float | int = round(float(raw_qty), 8) if raw_qty >= Decimal("0.00001") else 0
        else:
            qty = int(raw_qty)
        if qty <= 0:
            return Decimal("0")
        return Decimal(str(qty))

    def _feature_drift_metrics(self, symbol: str) -> tuple[int, float]:
        baseline = self._drift_baseline.get(symbol, {})
        recent = list(self._recent_feature_vectors.get(symbol, []))
        baseline_mean = baseline.get("feature_mean")
        baseline_std = baseline.get("feature_std")
        if not recent or not baseline_mean or not baseline_std:
            return 0, 0.0

        min_samples = max(
            5,
            int(
                self.config.get(
                    "drift_feature_min_samples",
                    max(5, len(recent) // 2),
                )
            ),
        )
        if len(recent) < min_samples:
            return 0, 0.0

        n_features = len(recent[0])
        recent_mean = [
            sum(vec[idx] for vec in recent) / len(recent)
            for idx in range(n_features)
        ]
        zscores: list[float] = []
        for idx in range(n_features):
            std = float(baseline_std[idx]) if idx < len(baseline_std) else 0.0
            if std <= 1e-8:
                continue
            mean = float(baseline_mean[idx]) if idx < len(baseline_mean) else 0.0
            zscores.append(abs(recent_mean[idx] - mean) / std)

        z_threshold = float(self.config.get("drift_feature_z_threshold", 3.0))
        breach_count = sum(1 for z in zscores if z >= z_threshold)
        max_z = max(zscores) if zscores else 0.0
        return breach_count, max_z

    def _evaluate_concept_drift(self, symbol: str) -> list[str]:
        if not bool(self.config.get("concept_drift_enabled", True)):
            return []

        baseline = self._drift_baseline.get(symbol, {})
        if not baseline:
            return []

        reasons: list[str] = []
        confidence_ema = self._confidence_ema.get(symbol)
        baseline_conf = float(baseline.get("confidence", 0.0) or 0.0)
        conf_ratio = float(self.config.get("drift_confidence_floor_ratio", 0.75))
        if confidence_ema is not None and baseline_conf > 0 and confidence_ema < baseline_conf * conf_ratio:
            reasons.append(
                f"confidence_ema {confidence_ema:.3f} below baseline floor {baseline_conf * conf_ratio:.3f}"
            )

        outcomes = self._trade_outcomes.get(symbol)
        baseline_win = float(baseline.get("win_rate", 0.0) or 0.0)
        min_trades = max(3, int(self.config.get("drift_min_trades", 10)))
        if outcomes and len(outcomes) >= min_trades and baseline_win > 0:
            rolling_win = sum(outcomes) / len(outcomes)
            self._concept_drift_state[symbol]["rolling_win_rate"] = rolling_win
            win_ratio = float(self.config.get("drift_win_rate_floor_ratio", 0.7))
            if rolling_win < baseline_win * win_ratio:
                reasons.append(
                    f"rolling_win_rate {rolling_win:.3f} below baseline floor {baseline_win * win_ratio:.3f}"
                )

        breach_count, max_z = self._feature_drift_metrics(symbol)
        self._concept_drift_state[symbol]["feature_breach_count"] = breach_count
        self._concept_drift_state[symbol]["max_feature_zscore"] = max_z
        feature_breach_min = max(1, int(self.config.get("drift_feature_breach_count", 3)))
        if breach_count >= feature_breach_min:
            reasons.append(
                f"feature_distribution drift on {breach_count} features (max_z={max_z:.2f})"
            )
        return reasons

    def _update_drift_baseline(
        self,
        symbol: str,
        *,
        full_feature_rows: list[list[float]],
        train_confidence: float,
        train_accuracy: float,
    ) -> None:
        if not full_feature_rows:
            return

        n_features = len(full_feature_rows[0])
        means = [
            sum(row[idx] for row in full_feature_rows) / len(full_feature_rows)
            for idx in range(n_features)
        ]
        stds: list[float] = []
        for idx in range(n_features):
            mean = means[idx]
            variance = sum((row[idx] - mean) ** 2 for row in full_feature_rows) / len(full_feature_rows)
            stds.append(max(variance ** 0.5, 1e-6))

        self._drift_baseline[symbol] = {
            "confidence": train_confidence,
            "win_rate": train_accuracy,
            "feature_mean": means,
            "feature_std": stds,
        }
        self._confidence_ema[symbol] = train_confidence
        recent_window = self._recent_feature_vectors[symbol]
        recent_window.clear()
        for row in full_feature_rows[-recent_window.maxlen:]:
            recent_window.append(list(row))

    def _handle_concept_drift(self, symbol: str, confidence: float) -> bool:
        if not bool(self.config.get("concept_drift_enabled", True)):
            return False

        self._update_confidence_ema(symbol, confidence)
        reasons = self._evaluate_concept_drift(symbol)
        state = self._concept_drift_state[symbol]
        state["reasons"] = reasons

        if not reasons:
            if state.get("paused"):
                logger.info("%s %s drift pause cleared", self.__class__.__name__, symbol)
            state["paused"] = False
            state["retrain_attempted"] = False
            state["pause_reason"] = ""
            return False

        state["pause_reason"] = "; ".join(reasons)
        if not state.get("retrain_attempted", False):
            state["retrain_attempted"] = True
            logger.warning(
                "%s %s concept drift detected — retraining before allowing new entries: %s",
                self.__class__.__name__,
                symbol,
                state["pause_reason"],
            )
            future = self._retrain_futures.get(symbol)
            if future is None:
                self._apply_training_candidate(symbol, self._train_model(symbol, allow_tuning=False))
                self._bars_since_retrain[symbol] = 0
            return True

        state["paused"] = True
        logger.warning(
            "%s %s concept drift pause active: %s",
            self.__class__.__name__,
            symbol,
            state["pause_reason"],
        )
        return True

    def _collect_completed_retrain(self, symbol: str) -> bool:
        future = self._retrain_futures.get(symbol)
        if future is None or not future.done():
            return False

        try:
            training_candidate = future.result()
        except Exception as exc:
            logger.warning("Background retrain for %s raised: %s", symbol, exc)
        else:
            self._apply_training_candidate(symbol, training_candidate)

        # Promote or reject the candidate only after the future is collected so
        # predictions never mix a new model with an old mask.
        self._stable_prediction_mask.pop(symbol, None)
        self._retrain_futures[symbol] = None
        self._bars_since_retrain[symbol] = 0
        return True

    # ── Bar handler ───────────────────────────────────────────────────────

    def on_bar(self, event: BarEvent) -> list[SignalEvent]:
        candle = event.candle
        sym = candle.symbol

        self._append_bar(candle)

        training_window = int(self.config.get("training_window", 200))
        lookahead = int(self.config.get("lookahead_bars", 5))
        n_bars = len(self._bar_history[sym])
        if n_bars < training_window + lookahead:
            return []

        self._collect_completed_retrain(sym)
        self._bars_since_retrain[sym] += 1
        retrain_every = int(self.config.get("retrain_every", 50))
        if not self._model_trained[sym] or self._bars_since_retrain[sym] >= retrain_every:
            # ── Background retraining (PERF-02) ─────────────────────────────
            # Dispatch or run training as needed.
            if self._retrain_futures.get(sym) is None:
                if not self._model_trained[sym]:
                    # First training: synchronous — we cannot trade before we have a model.
                    self._apply_training_candidate(sym, self._train_model(sym, allow_tuning=False))
                    self._bars_since_retrain[sym] = 0
                else:
                    # Re-training: dispatch to background thread so the event loop
                    # stays responsive.  Freeze the current mask so predictions
                    # remain consistent with the still-active model while training runs.
                    self._stable_prediction_mask[sym] = list(
                        self._active_mask.get(sym, [])
                    )
                    self._retrain_futures[sym] = self._retrain_executor.submit(
                        self._train_model, sym, True
                    )
                    self._bars_since_retrain[sym] = 0

        if not self._model_trained[sym]:
            return []

        latest_full_features = self._compute_all_features(sym, len(self._bar_history[sym]) - 1)
        if latest_full_features is not None:
            self._recent_feature_vectors[sym].append(latest_full_features)

        use_multiclass = bool(self.config.get("use_multiclass", True))
        prediction = self._prediction_snapshot(sym, use_multiclass=use_multiclass)
        if prediction is None:
            return []
        class_probs = prediction.class_probs
        prob_long = prediction.prob_long
        prob_short = prediction.prob_short

        close = float(candle.close)
        confidence_threshold = float(self.config.get("confidence_threshold", 0.45))
        drift_blocks_entries = self._handle_concept_drift(
            sym,
            self._prediction_confidence(
                prob_long=prob_long,
                prob_short=prob_short,
                class_probs=class_probs,
            ),
        )
        edge_decay_blocks_entries = self._handle_edge_decay(sym, event.timestamp)
        signals: list[SignalEvent] = []

        # ── Exit logic ────────────────────────────────────────────────────
        if sym in self._open_positions:
            pos = self._open_positions[sym]
            pos_side = pos.get("side", OrderSide.BUY)
            managed_scale_out = bool(pos.get("scale_out_enabled"))
            entry_price = float(pos["entry_price"])
            self._position_bars_held[sym] = self._position_bars_held.get(sym, 0) + 1
            bars_held = self._position_bars_held[sym]

            tp_pct = float(self.config.get("take_profit_pct", 2.0)) / 100
            sl_pct = float(self.config.get("stop_loss_pct", 1.0)) / 100
            max_hold = int(self.config.get("max_hold_bars", lookahead))

            bar_high = float(candle.high)
            bar_low = float(candle.low)

            if managed_scale_out and not self.is_backtest:
                managed_signals = self._check_managed_protection_exits(sym, candle, event.timestamp)
                if managed_signals:
                    return managed_signals

            exit_reason = None
            if pos_side == OrderSide.BUY:
                # SL-first: matches _forward_path_label and check_stop_triggers
                if not managed_scale_out and bar_low <= entry_price * (1 - sl_pct):
                    exit_reason = "stop_loss"
                elif not managed_scale_out and bar_high >= entry_price * (1 + tp_pct):
                    exit_reason = "take_profit"
                elif bars_held >= max_hold:
                    exit_reason = "time_exit"
                elif prob_long < 0.5:
                    exit_reason = "signal_reversal"
            else:
                if not managed_scale_out and bar_high >= entry_price * (1 + sl_pct):
                    exit_reason = "stop_loss"
                elif not managed_scale_out and bar_low <= entry_price * (1 - tp_pct):
                    exit_reason = "take_profit"
                elif bars_held >= max_hold:
                    exit_reason = "time_exit"
                elif prob_short < 0.5:
                    exit_reason = "signal_reversal"

            if exit_reason:
                self._position_bars_held[sym] = 0
                exit_side = OrderSide.SELL if pos_side == OrderSide.BUY else OrderSide.BUY

                if exit_reason == "take_profit":
                    if pos_side == OrderSide.BUY:
                        tp_price = Decimal(str(round(entry_price * (1 + tp_pct), 8)))
                    else:
                        tp_price = Decimal(str(round(entry_price * (1 - tp_pct), 8)))
                    signals.append(self._make_exit_signal(
                        symbol=sym,
                        quantity=Decimal(str(pos["quantity"])),
                        timestamp=event.timestamp,
                        side=exit_side,
                        order_type=OrderType.LIMIT,
                        limit_price=tp_price,
                        reason=exit_reason,
                    ))
                elif exit_reason == "stop_loss":
                    if pos_side == OrderSide.BUY:
                        sl_price = Decimal(str(round(entry_price * (1 - sl_pct), 8)))
                    else:
                        sl_price = Decimal(str(round(entry_price * (1 + sl_pct), 8)))
                    signals.append(self._make_exit_signal(
                        symbol=sym,
                        quantity=Decimal(str(pos["quantity"])),
                        timestamp=event.timestamp,
                        side=exit_side,
                        order_type=OrderType.STOP,
                        limit_price=sl_price,
                        reason=exit_reason,
                    ))
                else:
                    signals.append(self._make_exit_signal(
                        symbol=sym,
                        quantity=Decimal(str(pos["quantity"])),
                        timestamp=event.timestamp,
                        side=exit_side,
                        reason=exit_reason,
                    ))
            return signals

        # ── Entry logic ───────────────────────────────────────────────────
        if drift_blocks_entries or edge_decay_blocks_entries:
            return signals
        if prediction.ensemble_enabled and not prediction.agreement_ok:
            return signals

        base_size_pct = float(self.config.get("position_size_pct", 5.0)) / 100
        use_kelly = bool(self.config.get("use_kelly", False))
        use_regime = bool(self.config.get("regime_filter", False))
        min_edge_pct = float(self.config.get("min_edge_pct", 0.0))

        if min_edge_pct > 0:
            tp_pct = float(self.config.get("take_profit_pct", 2.0)) / 100
            sl_pct = float(self.config.get("stop_loss_pct", 1.0)) / 100
            long_edge = prob_long * tp_pct - (1 - prob_long) * sl_pct
            short_edge = prob_short * tp_pct - (1 - prob_short) * sl_pct
            min_edge = min_edge_pct / 100
        else:
            long_edge = short_edge = min_edge = 0.0

        current_regime = self._classify_regime(sym) if use_regime else None

        if prob_long >= confidence_threshold:
            if min_edge_pct > 0 and long_edge < min_edge:
                return signals
            if use_regime and self._regime_blocks_entry(current_regime, OrderSide.BUY):
                return signals
            if not self._confirm_entry(sym, OrderSide.BUY):
                return signals
            if use_kelly:
                kelly_result = self._compute_kelly_size_pct(sym, prob_long)
                size_pct = kelly_result.size_pct
            else:
                size_pct = base_size_pct
                kelly_result = None
            qty = self._size_pct_to_quantity(sym, close, size_pct)
            if qty > 0:
                entry_signal_quality = max(
                    0.0,
                    min(
                        1.0,
                        (prob_long - confidence_threshold) / max(1.0 - confidence_threshold, 1e-9),
                    ),
                )
                context = {
                    "prob_up": round(prob_long, 3),
                    "prob_down": round(prob_short, 3),
                    "confidence_threshold": round(confidence_threshold, 4),
                    "entry_reason": "ml_signal_long",
                    "entry_signal_quality": round(entry_signal_quality, 4),
                    "kelly_size_pct": round(size_pct * 100, 4),
                }
                context.update(prediction.context)
                if current_regime is not None:
                    context["current_regime"] = current_regime
                if kelly_result is not None:
                    context.update({
                        "kelly_full_pct": round(kelly_result.full_kelly_pct * 100, 4),
                        "kelly_applied_pct": round(kelly_result.applied_kelly_pct * 100, 4),
                        "kelly_base_cap_pct": round(kelly_result.base_cap_pct * 100, 4),
                        "kelly_risk_cap_pct": round(kelly_result.risk_cap_pct * 100, 4),
                        "kelly_risk_budget_pct": round(kelly_result.risk_budget_pct * 100, 4),
                        "kelly_odds": round(kelly_result.odds, 6),
                        "kelly_capped_by": list(kelly_result.capped_by),
                    })
                context.update(self._prediction_shap_context(sym, OrderSide.BUY))
                signals.append(self._make_entry_signal(
                    symbol=sym,
                    quantity=qty,
                    timestamp=event.timestamp,
                    side=OrderSide.BUY,
                    context=context,
                ))
        elif bool(self.config.get("allow_short", False)) and prob_short >= confidence_threshold:
            if min_edge_pct > 0 and short_edge < min_edge:
                return signals
            if use_regime and self._regime_blocks_entry(current_regime, OrderSide.SELL):
                return signals
            if not self._confirm_entry(sym, OrderSide.SELL):
                return signals
            if use_kelly:
                kelly_result = self._compute_kelly_size_pct(sym, prob_short)
                size_pct = kelly_result.size_pct
            else:
                size_pct = base_size_pct
                kelly_result = None
            qty = self._size_pct_to_quantity(sym, close, size_pct)
            if qty > 0:
                entry_signal_quality = max(
                    0.0,
                    min(
                        1.0,
                        (prob_short - confidence_threshold) / max(1.0 - confidence_threshold, 1e-9),
                    ),
                )
                context = {
                    "prob_up": round(prob_long, 3),
                    "prob_down": round(prob_short, 3),
                    "confidence_threshold": round(confidence_threshold, 4),
                    "entry_reason": "ml_signal_short",
                    "entry_signal_quality": round(entry_signal_quality, 4),
                    "kelly_size_pct": round(size_pct * 100, 4),
                }
                context.update(prediction.context)
                if current_regime is not None:
                    context["current_regime"] = current_regime
                if kelly_result is not None:
                    context.update({
                        "kelly_full_pct": round(kelly_result.full_kelly_pct * 100, 4),
                        "kelly_applied_pct": round(kelly_result.applied_kelly_pct * 100, 4),
                        "kelly_base_cap_pct": round(kelly_result.base_cap_pct * 100, 4),
                        "kelly_risk_cap_pct": round(kelly_result.risk_cap_pct * 100, 4),
                        "kelly_risk_budget_pct": round(kelly_result.risk_budget_pct * 100, 4),
                        "kelly_odds": round(kelly_result.odds, 6),
                        "kelly_capped_by": list(kelly_result.capped_by),
                    })
                context.update(self._prediction_shap_context(sym, OrderSide.SELL))
                signals.append(self._make_entry_signal(
                    symbol=sym,
                    quantity=qty,
                    timestamp=event.timestamp,
                    side=OrderSide.SELL,
                    context=context,
                ))

        return self._filter_entry_signals(signals, event.timestamp)

    # ── Entry confirmation hook ───────────────────────────────────────────

    def _confirm_entry(self, symbol: str, side: OrderSide) -> bool:
        """Optional confirmation gate before entering a position.
        Override in subclasses to add L2, spread, or trend checks.
        Default: always confirmed."""
        return True

    # ── Regime classification ─────────────────────────────────────────────

    @staticmethod
    def _realized_vol(closes: list[float], window: int) -> float:
        """Sample standard deviation of simple returns over the trailing window."""
        if len(closes) < window + 1:
            return 0.0
        recent = closes[-(window + 1):]
        returns = [
            recent[idx] / recent[idx - 1] - 1
            for idx in range(1, window + 1)
            if recent[idx - 1] != 0
        ]
        if len(returns) < 2:
            return 0.0
        mean_return = sum(returns) / len(returns)
        variance = sum((ret - mean_return) ** 2 for ret in returns) / (len(returns) - 1)
        return variance ** 0.5

    @staticmethod
    def _adx(
        highs: list[float],
        lows: list[float],
        closes: list[float],
        period: int,
    ) -> tuple[float, float, float]:
        """Return (ADX, +DI, -DI) using Wilder smoothing."""
        if len(closes) < period * 2 + 1:
            return 0.0, 0.0, 0.0

        true_ranges: list[float] = []
        plus_dm_values: list[float] = []
        minus_dm_values: list[float] = []
        for idx in range(1, len(closes)):
            up_move = highs[idx] - highs[idx - 1]
            down_move = lows[idx - 1] - lows[idx]
            plus_dm_values.append(up_move if up_move > down_move and up_move > 0 else 0.0)
            minus_dm_values.append(down_move if down_move > up_move and down_move > 0 else 0.0)
            true_ranges.append(
                max(
                    highs[idx] - lows[idx],
                    abs(highs[idx] - closes[idx - 1]),
                    abs(lows[idx] - closes[idx - 1]),
                )
            )

        if len(true_ranges) < period * 2:
            return 0.0, 0.0, 0.0

        smoothed_tr = sum(true_ranges[:period])
        smoothed_plus_dm = sum(plus_dm_values[:period])
        smoothed_minus_dm = sum(minus_dm_values[:period])
        dx_values: list[float] = []
        plus_di = minus_di = 0.0

        for idx in range(period, len(true_ranges)):
            if idx > period:
                smoothed_tr = smoothed_tr - (smoothed_tr / period) + true_ranges[idx]
                smoothed_plus_dm = smoothed_plus_dm - (smoothed_plus_dm / period) + plus_dm_values[idx]
                smoothed_minus_dm = smoothed_minus_dm - (smoothed_minus_dm / period) + minus_dm_values[idx]

            plus_di = 100.0 * smoothed_plus_dm / (smoothed_tr + 1e-10)
            minus_di = 100.0 * smoothed_minus_dm / (smoothed_tr + 1e-10)
            dx = 100.0 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
            dx_values.append(dx)

        if len(dx_values) < period:
            return 0.0, plus_di, minus_di

        adx = sum(dx_values[:period]) / period
        for dx in dx_values[period:]:
            adx = ((adx * (period - 1)) + dx) / period
        return adx, plus_di, minus_di

    @staticmethod
    def _normalize_allowed_regimes(values: Any) -> set[str]:
        legacy_map = {
            "bull": {"trending_up_low_vol", "trending_up_high_vol"},
            "bear": {"trending_down_low_vol", "trending_down_high_vol"},
            "ranging": {
                "ranging_low_vol",
                "ranging_high_vol",
                "transition_low_vol",
                "transition_high_vol",
            },
        }

        if values is None:
            return set()
        if isinstance(values, str):
            raw_values = [part.strip().lower() for part in values.split(",") if part.strip()]
        elif isinstance(values, (list, tuple, set)):
            raw_values = [str(value).strip().lower() for value in values if str(value).strip()]
        else:
            return set()

        normalized: set[str] = set()
        for value in raw_values:
            normalized.update(legacy_map.get(value, {value}))
        return normalized

    def _allowed_regimes_for_side(self, side: OrderSide) -> set[str] | None:
        allowed = self.config.get("allowed_regimes")
        if allowed is None:
            return None

        if isinstance(allowed, dict):
            side_keys = (
                ("long", "buy", "default", "all")
                if side == OrderSide.BUY
                else ("short", "sell", "default", "all")
            )
            for key in side_keys:
                if key in allowed:
                    return self._normalize_allowed_regimes(allowed.get(key))
            return set()

        return self._normalize_allowed_regimes(allowed)

    def _regime_blocks_entry(self, regime: str | None, side: OrderSide) -> bool:
        if regime is None:
            return False

        explicit_allow = self._allowed_regimes_for_side(side)
        if explicit_allow is not None:
            return regime not in explicit_allow

        # Backward-compatible default: only suppress entries when the detected
        # trend is clearly against the trade direction. Ranging/transition
        # regimes remain tradeable unless the strategy opts into stricter
        # allowed_regimes config.
        if side == OrderSide.BUY:
            return regime.startswith("trending_down")
        if side == OrderSide.SELL:
            return regime.startswith("trending_up")
        return False

    def _classify_regime(self, symbol: str) -> str | None:
        history = list(self._bar_history[symbol])
        closes = [row[3] for row in history]
        highs = [row[1] for row in history]
        lows = [row[2] for row in history]

        adx_period = max(2, int(self.config.get("regime_adx_period", 14)))
        vol_short_window = max(2, int(self.config.get("regime_vol_short_window", 20)))
        vol_long_window = max(vol_short_window + 1, int(self.config.get("regime_vol_long_window", 90)))
        min_history = max(vol_long_window + 1, adx_period * 2 + 1)
        if len(closes) < min_history:
            return None

        trending_threshold = float(self.config.get("regime_adx_trending_threshold", 25.0))
        ranging_threshold = float(self.config.get("regime_adx_ranging_threshold", 20.0))
        if trending_threshold <= ranging_threshold:
            trending_threshold = ranging_threshold + 0.1

        adx_value, plus_di, minus_di = self._adx(highs, lows, closes, adx_period)
        vol_short = self._realized_vol(closes, vol_short_window)
        vol_long = self._realized_vol(closes, vol_long_window)
        vol_ratio = vol_short / vol_long if vol_long > 0 else 1.0
        vol_high_threshold = float(self.config.get("regime_vol_high_threshold", 1.1))
        vol_label = "high_vol" if vol_ratio >= vol_high_threshold else "low_vol"

        if adx_value > trending_threshold:
            direction = "up" if plus_di >= minus_di else "down"
            return f"trending_{direction}_{vol_label}"
        if adx_value < ranging_threshold:
            return f"ranging_{vol_label}"
        return f"transition_{vol_label}"

    def _build_candidate_mask(self, symbol: str, n_features: int) -> list[bool]:
        feat_threshold = float(self.config.get("feature_selection_threshold", 0.01))
        ema = self._feat_imp_ema.get(symbol, [1.0 / n_features] * n_features)
        total_ema = sum(ema) or 1.0
        norm_imp = [v / total_ema for v in ema]
        candidate_mask = [v >= feat_threshold for v in norm_imp]
        if sum(candidate_mask) < 4:
            top4 = sorted(range(n_features), key=lambda i: norm_imp[i], reverse=True)[:4]
            candidate_mask = [i in top4 for i in range(n_features)]
        return candidate_mask

    def _has_label_balance(
        self,
        symbol: str,
        y_rows: list[int],
        *,
        use_multiclass: bool,
        dataset_name: str,
    ) -> bool:
        if use_multiclass:
            n_long = sum(1 for y in y_rows if y == 1)
            n_short = sum(1 for y in y_rows if y == 2)
            n_neutral = sum(1 for y in y_rows if y == 0)
            if n_long < 3 or n_short < 3 or n_neutral < 3:
                logger.debug(
                    "%s %s: skipping train — %s class imbalance (%d long / %d short / %d neutral)",
                    self.__class__.__name__,
                    symbol,
                    dataset_name,
                    n_long,
                    n_short,
                    n_neutral,
                )
                return False
            return True

        n_pos = sum(y_rows)
        n_neg = len(y_rows) - n_pos
        if n_pos < 3 or n_neg < 3:
            logger.debug(
                "%s %s: skipping train — %s class imbalance (%d pos / %d neg)",
                self.__class__.__name__,
                symbol,
                dataset_name,
                n_pos,
                n_neg,
            )
            return False
        return True

    def _compute_validation_metrics(
        self,
        model: Any,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        ) -> dict[str, Any]:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            train_pred = model.predict(X_train)
            train_proba = model.predict_proba(X_train)

        train_accuracy = float(
            sum(int(pred == actual) for pred, actual in zip(train_pred, y_train)) / len(y_train)
        )
        train_confidence = float(sum(max(row) for row in train_proba) / len(train_proba))

        validation_enabled = len(X_val) > 0 and len(y_val) > 0
        if not validation_enabled:
            return {
                "enabled": False,
                "train_samples": len(y_train),
                "validation_samples": 0,
                "train_accuracy": train_accuracy,
                "validation_accuracy": None,
                "accuracy_gap": 0.0,
                "train_confidence": train_confidence,
                "passed": True,
                "reason": "validation_disabled",
            }

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            val_pred = model.predict(X_val)

        val_accuracy = float(
            sum(int(pred == actual) for pred, actual in zip(val_pred, y_val)) / len(y_val)
        )
        accuracy_gap = max(train_accuracy - val_accuracy, 0.0)
        min_accuracy = float(self.config.get("validation_min_accuracy", 0.45))
        max_gap = float(self.config.get("validation_max_gap", 0.15))

        reasons: list[str] = []
        if val_accuracy < min_accuracy:
            reasons.append(
                f"validation_accuracy {val_accuracy:.3f} below floor {min_accuracy:.3f}"
            )
        if accuracy_gap > max_gap:
            reasons.append(
                f"train_validation_gap {accuracy_gap:.3f} above limit {max_gap:.3f}"
            )

        return {
            "enabled": True,
            "train_samples": len(y_train),
            "validation_samples": len(y_val),
            "train_accuracy": train_accuracy,
            "validation_accuracy": val_accuracy,
            "accuracy_gap": accuracy_gap,
            "train_confidence": train_confidence,
            "passed": not reasons,
            "reason": "; ".join(reasons) if reasons else "passed",
        }

    @staticmethod
    def _safe_int(value: Any, default: int, minimum: int) -> int:
        try:
            return max(int(value), minimum)
        except (TypeError, ValueError):
            return max(default, minimum)

    @staticmethod
    def _safe_float(value: Any, default: float, minimum: float) -> float:
        try:
            return max(float(value), minimum)
        except (TypeError, ValueError):
            return max(default, minimum)

    def _resolved_model_hyperparameters(
        self,
        symbol: str,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        stored = self._model_hyperparameters.get(symbol, {})
        configured_model_type = stored.get(
            "model_type",
            self.config.get("model_type", "gradient_boosting"),
        )
        if bool(self.config.get("use_ensemble_model", False)) and "model_type" not in stored:
            configured_model_type = "ensemble"
        params = {
            "model_type": configured_model_type,
            "n_estimators": stored.get("n_estimators", self.config.get("n_estimators", 100)),
            "max_depth": stored.get("max_depth", self.config.get("max_depth", 3)),
            "min_samples_leaf": stored.get("min_samples_leaf", self.config.get("min_samples_leaf", 5)),
            "learning_rate": stored.get("learning_rate", self.config.get("learning_rate", 0.1)),
            "ensemble_primary_weight": stored.get(
                "ensemble_primary_weight",
                self.config.get("ensemble_primary_weight", 0.6),
            ),
            "ensemble_secondary_weight": stored.get(
                "ensemble_secondary_weight",
                self.config.get("ensemble_secondary_weight", 0.4),
            ),
            "ensemble_require_agreement": stored.get(
                "ensemble_require_agreement",
                self.config.get("ensemble_require_agreement", True),
            ),
        }
        if overrides:
            params.update(overrides)

        primary_weight = self._safe_float(params.get("ensemble_primary_weight"), 0.6, 0.0)
        secondary_weight = self._safe_float(params.get("ensemble_secondary_weight"), 0.4, 0.0)
        total_weight = primary_weight + secondary_weight
        if total_weight <= 1e-12:
            primary_weight = 0.6
            secondary_weight = 0.4
            total_weight = 1.0

        return {
            "model_type": str(params.get("model_type", "gradient_boosting")),
            "n_estimators": self._safe_int(params.get("n_estimators"), 100, 10),
            "max_depth": self._safe_int(params.get("max_depth"), 3, 1),
            "min_samples_leaf": self._safe_int(params.get("min_samples_leaf"), 5, 1),
            "learning_rate": self._safe_float(params.get("learning_rate"), 0.1, 1e-4),
            "ensemble_primary_weight": primary_weight / total_weight,
            "ensemble_secondary_weight": secondary_weight / total_weight,
            "ensemble_require_agreement": bool(params.get("ensemble_require_agreement", True)),
        }

    def _build_model(
        self,
        hyperparameters: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        resolved = dict(hyperparameters)
        model_type = str(resolved.get("model_type", "gradient_boosting"))
        n_estimators = self._safe_int(resolved.get("n_estimators"), 100, 10)
        max_depth = self._safe_int(resolved.get("max_depth"), 3, 1)
        min_samples_leaf = self._safe_int(resolved.get("min_samples_leaf"), 5, 1)
        learning_rate = self._safe_float(resolved.get("learning_rate"), 0.1, 1e-4)

        resolved.update({
            "model_type": model_type,
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "learning_rate": learning_rate,
        })

        if model_type == "ensemble":
            primary_weight = self._safe_float(resolved.get("ensemble_primary_weight"), 0.6, 0.0)
            secondary_weight = self._safe_float(resolved.get("ensemble_secondary_weight"), 0.4, 0.0)
            total_weight = primary_weight + secondary_weight
            if total_weight <= 1e-12:
                primary_weight = 0.6
                secondary_weight = 0.4
                total_weight = 1.0
            primary_weight /= total_weight
            secondary_weight /= total_weight

            primary_model, primary_resolved = self._build_model({
                **resolved,
                "model_type": "gradient_boosting",
            })
            secondary_model, secondary_resolved = self._build_model({
                **resolved,
                "model_type": "lightgbm",
            })
            if secondary_resolved.get("model_type") != "lightgbm":
                raise RuntimeError(
                    "ensemble model_type requires lightgbm to be installed and available"
                )

            ensemble = _WeightedVotingEnsembleModel(
                primary_model=primary_model,
                secondary_model=secondary_model,
                primary_name="gradient_boosting",
                secondary_name="lightgbm",
                primary_weight=primary_weight,
                secondary_weight=secondary_weight,
                require_agreement=bool(resolved.get("ensemble_require_agreement", True)),
            )
            resolved.update({
                "model_type": "ensemble",
                "ensemble_primary_model_type": primary_resolved.get("model_type", "gradient_boosting"),
                "ensemble_secondary_model_type": secondary_resolved.get("model_type", "lightgbm"),
                "ensemble_primary_weight": primary_weight,
                "ensemble_secondary_weight": secondary_weight,
                "ensemble_require_agreement": bool(resolved.get("ensemble_require_agreement", True)),
            })
            return ensemble, resolved

        if model_type == "xgboost":
            try:
                from xgboost import XGBClassifier

                model = XGBClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    subsample=0.8,
                    min_child_weight=max(1, min_samples_leaf),
                    use_label_encoder=False,
                    eval_metric="logloss",
                    random_state=42,
                    verbosity=0,
                )
                return model, resolved
            except ImportError:
                logger.warning("xgboost not installed, falling back to GradientBoosting")
                model_type = "gradient_boosting"
                resolved["model_type"] = model_type

        if model_type == "lightgbm":
            try:
                from lightgbm import LGBMClassifier

                model = LGBMClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    subsample=0.8,
                    min_child_samples=min_samples_leaf,
                    random_state=42,
                    verbosity=-1,
                )
                return model, resolved
            except ImportError:
                logger.warning("lightgbm not installed, falling back to GradientBoosting")
                model_type = "gradient_boosting"
                resolved["model_type"] = model_type

        from sklearn.ensemble import GradientBoostingClassifier

        model = GradientBoostingClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.8,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
        )
        return model, resolved

    def _fit_model(
        self,
        *,
        hyperparameters: dict[str, Any],
        X_train: Any,
        y_train: Any,
    ) -> tuple[Any, dict[str, Any]]:
        import warnings

        model, resolved_hyperparameters = self._build_model(hyperparameters)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train, y_train)
        return model, resolved_hyperparameters

    def _run_lightweight_hyperparameter_tuning(
        self,
        symbol: str,
        *,
        X_train: Any,
        y_train: Any,
        base_hyperparameters: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        trials_budget = max(1, int(self.config.get("retrain_hyperopt_trials", 20)))
        timeout_seconds = max(1.0, float(self.config.get("retrain_hyperopt_timeout_seconds", 60.0)))
        validation_pct = min(
            max(float(self.config.get("retrain_hyperopt_validation_pct", 0.2)), 0.1),
            0.4,
        )
        min_samples = max(5, int(self.config.get("retrain_hyperopt_min_validation_samples", 10)))
        min_train_samples = max(20, int(self.config.get("retrain_hyperopt_min_train_samples", 20)))

        tuning_validation_count = max(int(len(X_train) * validation_pct), min_samples)
        tuning_validation_count = min(tuning_validation_count, len(X_train) - 1)
        tuning_train_end = len(X_train) - tuning_validation_count
        if tuning_train_end < min_train_samples:
            return base_hyperparameters, {
                "enabled": True,
                "executed": False,
                "reason": "insufficient_inner_split",
                "trials_budget": trials_budget,
                "timeout_seconds": timeout_seconds,
            }

        X_inner_train = X_train[:tuning_train_end]
        y_inner_train = y_train[:tuning_train_end]
        X_inner_val = X_train[tuning_train_end:]
        y_inner_val = y_train[tuning_train_end:]

        try:
            import optuna
        except ImportError:
            return base_hyperparameters, {
                "enabled": True,
                "executed": False,
                "reason": "optuna_unavailable",
                "trials_budget": trials_budget,
                "timeout_seconds": timeout_seconds,
            }

        def objective(trial: Any) -> float:
            hyperparameters = self._resolved_model_hyperparameters(
                symbol,
                overrides={
                    "n_estimators": trial.suggest_int("n_estimators", 50, 300),
                    "max_depth": trial.suggest_int("max_depth", 2, 12),
                    "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
                    "learning_rate": base_hyperparameters["learning_rate"],
                    "model_type": base_hyperparameters["model_type"],
                },
            )
            model, _ = self._fit_model(
                hyperparameters=hyperparameters,
                X_train=X_inner_train,
                y_train=y_inner_train,
            )
            predictions = model.predict(X_inner_val)
            return float(
                sum(int(pred == actual) for pred, actual in zip(predictions, y_inner_val))
                / len(y_inner_val)
            )

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=42)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        try:
            study.optimize(objective, n_trials=trials_budget, timeout=timeout_seconds)
        except Exception as exc:
            logger.warning(
                "%s %s lightweight hyperparameter tuning failed: %s",
                self.__class__.__name__,
                symbol,
                exc,
            )
            return base_hyperparameters, {
                "enabled": True,
                "executed": False,
                "reason": f"tuning_failed:{exc}",
                "trials_budget": trials_budget,
                "timeout_seconds": timeout_seconds,
            }

        best_hyperparameters = self._resolved_model_hyperparameters(
            symbol,
            overrides=study.best_params,
        )
        return best_hyperparameters, {
            "enabled": True,
            "executed": True,
            "reason": "completed",
            "trials_budget": trials_budget,
            "trials_completed": len(study.trials),
            "timeout_seconds": timeout_seconds,
            "best_score": float(study.best_value),
            "best_params": {
                key: best_hyperparameters[key]
                for key in ("n_estimators", "max_depth", "min_samples_leaf")
            },
        }

    @staticmethod
    def _build_drift_baseline_snapshot(
        *,
        full_feature_rows: list[list[float]],
        train_confidence: float,
        train_accuracy: float,
    ) -> dict[str, Any] | None:
        if not full_feature_rows:
            return None

        n_features = len(full_feature_rows[0])
        means = [
            sum(row[idx] for row in full_feature_rows) / len(full_feature_rows)
            for idx in range(n_features)
        ]
        stds: list[float] = []
        for idx in range(n_features):
            mean = means[idx]
            variance = sum((row[idx] - mean) ** 2 for row in full_feature_rows) / len(full_feature_rows)
            stds.append(max(variance ** 0.5, 1e-6))

        return {
            "confidence": train_confidence,
            "win_rate": train_accuracy,
            "feature_mean": means,
            "feature_std": stds,
        }

    def _apply_training_candidate(
        self,
        symbol: str,
        candidate: _TrainingCandidate | None,
    ) -> None:
        if candidate is None:
            return

        if candidate.validation_metrics is not None:
            self._validation_metrics[symbol] = candidate.validation_metrics

        if not candidate.deployable:
            logger.warning(
                "%s %s validation gate rejected model deployment: %s",
                self.__class__.__name__,
                symbol,
                (candidate.validation_metrics or {}).get("reason", "validation_failed"),
            )
            return

        if candidate.model is None:
            return

        self._model[symbol] = candidate.model
        self._model_trained[symbol] = True
        self._shap_explainers[symbol] = None
        self._shap_explainer_model_ids[symbol] = None
        if candidate.active_mask is not None:
            self._active_mask[symbol] = candidate.active_mask
        if candidate.feat_imp_ema is not None:
            self._feat_imp_ema[symbol] = candidate.feat_imp_ema
        if candidate.model_hyperparameters is not None:
            self._model_hyperparameters[symbol] = dict(candidate.model_hyperparameters)
        if candidate.drift_baseline is not None:
            self._drift_baseline[symbol] = candidate.drift_baseline
            self._confidence_ema[symbol] = float(candidate.drift_baseline.get("confidence", 0.0))
            recent_window = self._recent_feature_vectors[symbol]
            recent_window.clear()
            for row in (candidate.drift_recent_rows or [])[-recent_window.maxlen:]:
                recent_window.append(list(row))

        metrics = candidate.validation_metrics or {}
        if metrics.get("enabled"):
            logger.info(
                "%s %s validation passed (train_acc=%.3f val_acc=%.3f gap=%.3f; train=%d val=%d)",
                self.__class__.__name__,
                symbol,
                float(metrics.get("train_accuracy", 0.0) or 0.0),
                float(metrics.get("validation_accuracy", 0.0) or 0.0),
                float(metrics.get("accuracy_gap", 0.0) or 0.0),
                int(metrics.get("train_samples", 0) or 0),
                int(metrics.get("validation_samples", 0) or 0),
            )

    # ── ML core ───────────────────────────────────────────────────────────

    def _train_model(self, symbol: str, allow_tuning: bool = False) -> _TrainingCandidate | None:
        try:
            import numpy as np
        except ImportError:
            logger.warning("numpy not installed — %s cannot train.", self.__class__.__name__)
            return

        n_features = self._get_n_features()
        history = list(self._bar_history[symbol])
        training_window = int(self.config.get("training_window", 200))
        lookahead = int(self.config.get("lookahead_bars", 5))
        use_vol_label = bool(self.config.get("use_vol_adjusted_label", True))
        vol_target_k = float(
            self.config.get("vol_target_k", self.config.get("target_return_pct", 1.5))
        )
        atr_period = int(self.config.get("atr_period", 14))
        use_multiclass = bool(self.config.get("use_multiclass", True))
        validation_holdout_pct = float(self.config.get("validation_holdout_pct", 0.20))
        validation_holdout_pct = min(max(validation_holdout_pct, 0.0), 0.5)
        validation_min_samples = max(1, int(self.config.get("validation_min_samples", 5)))
        validation_min_train_samples = max(20, int(self.config.get("validation_min_train_samples", 20)))

        # Build a candidate feature mask locally so the live model keeps using
        # the active mask until this retrain candidate actually passes validation
        # and is promoted by the main thread.
        candidate_mask = self._build_candidate_mask(symbol, n_features)

        end_idx = len(history) - lookahead - 1
        start_idx = max(30, end_idx - training_window)

        all_highs = [h[1] for h in history]
        all_lows = [h[2] for h in history]
        all_closes = [h[3] for h in history]

        X_rows: list[list[float]] = []
        full_feature_rows: list[list[float]] = []
        y_rows: list[int] = []

        tp_pct = float(self.config.get("take_profit_pct", 2.0)) / 100
        sl_pct = float(self.config.get("stop_loss_pct", 1.0)) / 100

        for i in range(start_idx, end_idx + 1):
            full_features = self._compute_all_features(symbol, i)
            if full_features is None:
                continue
            features = [f for f, enabled in zip(full_features, candidate_mask) if enabled]
            current_close = history[i][3]
            if current_close == 0:
                continue

            if use_vol_label:
                atr = self._atr(all_highs[:i + 1], all_lows[:i + 1], all_closes[:i + 1], atr_period)
                threshold = vol_target_k * atr / (current_close + 1e-10)
            else:
                threshold = vol_target_k / 100

            # Path-dependent label: simulate what the exit mechanism would do
            # over the next `lookahead` bars (matches intrabar TP/SL logic).
            # Labels must use the same tp_pct/sl_pct as execution — no threshold
            # override — otherwise the model trains on a different exit rule than
            # it trades with (label/execution mismatch).
            label = _forward_path_label(
                highs=all_highs,
                lows=all_lows,
                entry_close=current_close,
                start=i + 1,
                end=min(i + lookahead, len(history) - 1),
                tp_pct=tp_pct,
                sl_pct=sl_pct,
                use_multiclass=use_multiclass,
            )

            y_rows.append(label)
            X_rows.append(features)
            full_feature_rows.append(full_features)

        if len(X_rows) < _MIN_TRAINING_SAMPLES:
            return

        X = np.array(X_rows, dtype=float)
        y = np.array(y_rows, dtype=int)
        train_end = len(X)
        if validation_holdout_pct > 0:
            validation_count = max(int(len(X) * validation_holdout_pct), validation_min_samples)
            validation_count = min(validation_count, len(X) - 1)
            train_end = len(X) - validation_count
            if train_end < validation_min_train_samples:
                logger.debug(
                    "%s %s: skipping train — validation split leaves only %d training samples",
                    self.__class__.__name__,
                    symbol,
                    train_end,
                )
                return

        X_train = X[:train_end]
        y_train = y[:train_end]
        X_val = X[train_end:]
        y_val = y[train_end:]
        full_feature_train = full_feature_rows[:train_end]

        if not self._has_label_balance(
            symbol,
            list(y_train),
            use_multiclass=use_multiclass,
            dataset_name="training",
        ):
            return

        model_hyperparameters = self._resolved_model_hyperparameters(symbol)
        tuning_summary = {
            "enabled": False,
            "executed": False,
            "reason": "disabled",
        }
        if allow_tuning and self._model_trained.get(symbol, False):
            self._background_retrain_counts[symbol] = self._background_retrain_counts.get(symbol, 0) + 1
            retrain_count = self._background_retrain_counts[symbol]
            tuning_every = max(0, int(self.config.get("retrain_hyperopt_every", 0)))
            tuning_summary = {
                "enabled": tuning_every > 0,
                "executed": False,
                "retrain_count": retrain_count,
                "tune_every": tuning_every,
                "reason": "not_due" if tuning_every > 0 else "disabled",
            }
            if tuning_every > 0 and retrain_count % tuning_every == 0:
                model_hyperparameters, tuning_result = self._run_lightweight_hyperparameter_tuning(
                    symbol,
                    X_train=X_train,
                    y_train=y_train,
                    base_hyperparameters=model_hyperparameters,
                )
                tuning_summary.update(tuning_result)

        try:
            model, resolved_hyperparameters = self._fit_model(
                hyperparameters=model_hyperparameters,
                X_train=X_train,
                y_train=y_train,
            )
        except RuntimeError as exc:
            reason = str(exc)
            logger.warning(
                "%s %s training aborted: %s",
                self.__class__.__name__,
                symbol,
                reason,
            )
            return _TrainingCandidate(
                deployable=False,
                validation_metrics={
                    "enabled": False,
                    "train_samples": len(y_train),
                    "validation_samples": len(y_val),
                    "train_accuracy": None,
                    "validation_accuracy": None,
                    "accuracy_gap": None,
                    "train_confidence": None,
                    "passed": False,
                    "reason": reason,
                    "model_hyperparameters": dict(model_hyperparameters),
                    "hyperparameter_tuning": tuning_summary,
                },
                model_hyperparameters=model_hyperparameters,
            )

        validation_metrics = self._compute_validation_metrics(
            model,
            X_train,
            y_train,
            X_val,
            y_val,
        )
        validation_metrics["model_hyperparameters"] = dict(resolved_hyperparameters)
        validation_metrics["hyperparameter_tuning"] = tuning_summary
        if not validation_metrics["passed"]:
            return _TrainingCandidate(
                deployable=False,
                validation_metrics=validation_metrics,
                model_hyperparameters=resolved_hyperparameters,
            )

        drift_baseline = self._build_drift_baseline_snapshot(
            full_feature_rows=full_feature_train,
            train_confidence=float(validation_metrics["train_confidence"]),
            train_accuracy=float(validation_metrics["train_accuracy"]),
        )

        feat_imp_ema: list[float] | None = None
        if hasattr(model, "feature_importances_"):
            raw_imp = list(model.feature_importances_)
            active_indices = [i for i, enabled in enumerate(candidate_mask) if enabled]
            full_imp = [0.0] * n_features
            for feat_idx, imp in zip(active_indices, raw_imp):
                full_imp[feat_idx] = imp

            alpha = 0.3
            prev_ema = self._feat_imp_ema.get(symbol, [1.0 / n_features] * n_features)
            feat_imp_ema = [
                alpha * new + (1 - alpha) * old
                for new, old in zip(full_imp, prev_ema)
            ]

            updated_ema = feat_imp_ema
            total_upd = sum(updated_ema) or 1.0
            norm_upd = [v / total_upd for v in updated_ema]
            feat_names = self._get_feature_names()
            active_names = [
                f"{feat_names[i]}={norm_upd[i]:.3f}"
                for i in range(n_features)
                if candidate_mask[i]
            ]
            dropped_names = [
                feat_names[i] for i in range(n_features)
                if not candidate_mask[i]
            ]
            logger.info(
                "%s %s feature importances — candidate active (%d): %s | dropped (%d): %s",
                self.__class__.__name__, symbol, sum(candidate_mask),
                ", ".join(active_names),
                len(dropped_names), ", ".join(dropped_names) or "none",
            )

        if use_multiclass:
            n_long = sum(1 for y_value in y_train if y_value == 1)
            n_short = sum(1 for y_value in y_train if y_value == 2)
            n_neutral = sum(1 for y_value in y_train if y_value == 0)
            logger.info(
                "%s: trained on %d samples for %s with %d-sample validation holdout "
                "(long=%.0f%% short=%.0f%% neutral=%.0f%%, %d estimators, depth %d)",
                self.__class__.__name__,
                len(y_train),
                symbol,
                len(y_val),
                100 * n_long / len(y_train),
                100 * n_short / len(y_train),
                100 * n_neutral / len(y_train),
                int(resolved_hyperparameters["n_estimators"]),
                int(resolved_hyperparameters["max_depth"]),
            )
        else:
            n_pos = int(sum(y_train))
            logger.info(
                "%s: trained on %d samples for %s with %d-sample validation holdout "
                "(%.0f%% positive labels, %d estimators, depth %d)",
                self.__class__.__name__,
                len(y_train),
                symbol,
                len(y_val),
                100 * n_pos / len(y_train),
                int(resolved_hyperparameters["n_estimators"]),
                int(resolved_hyperparameters["max_depth"]),
            )

        return _TrainingCandidate(
            deployable=True,
            model=model,
            active_mask=candidate_mask,
            feat_imp_ema=feat_imp_ema,
            drift_baseline=drift_baseline,
            drift_recent_rows=full_feature_train,
            validation_metrics=validation_metrics,
            model_hyperparameters=resolved_hyperparameters,
        )

    def _warn_shap_once(self, symbol: str, category: str, message: str, *args: Any) -> None:
        key = f"{symbol}:{category}"
        if key in self._shap_warning_keys:
            return
        self._shap_warning_keys.add(key)
        logger.warning(message, *args)

    def _prediction_mask(self, symbol: str) -> list[bool] | None:
        return self._stable_prediction_mask.get(symbol) or self._active_mask.get(symbol)

    def _prepare_feature_vector(self, symbol: str, idx: int) -> _PreparedFeatureVector | None:
        full = self._compute_all_features(symbol, idx)
        if full is None:
            return None
        feature_names = self._get_feature_names()
        mask = self._prediction_mask(symbol)
        n = self._get_n_features()
        if mask is None or len(mask) != n:
            return _PreparedFeatureVector(names=list(feature_names), values=list(full))
        return _PreparedFeatureVector(
            names=[name for name, enabled in zip(feature_names, mask) if enabled],
            values=[value for value, enabled in zip(full, mask) if enabled],
        )

    def _get_tree_explainer(self, symbol: str) -> Any | None:
        if not bool(self.config.get("shap_explanations_enabled", True)):
            return None

        model = self._model.get(symbol)
        if model is None:
            return None

        explainer_model = getattr(model, "shap_base_model", model)

        cached_model_id = self._shap_explainer_model_ids.get(symbol)
        if cached_model_id == id(explainer_model):
            return self._shap_explainers.get(symbol)

        try:
            import shap
        except ImportError:
            self._warn_shap_once(
                symbol,
                "dependency_missing",
                "%s %s SHAP explanations disabled because the 'shap' package is not installed",
                self.__class__.__name__,
                symbol,
            )
            return None

        try:
            explainer = shap.TreeExplainer(explainer_model)
        except Exception as exc:
            self._warn_shap_once(
                symbol,
                "explainer_build_failed",
                "%s %s SHAP TreeExplainer initialization failed: %s",
                self.__class__.__name__,
                symbol,
                exc,
            )
            return None

        self._shap_explainers[symbol] = explainer
        self._shap_explainer_model_ids[symbol] = id(explainer_model)
        return explainer

    @staticmethod
    def _coerce_shap_contributions(
        values: Any,
        *,
        target_index: int,
        n_features: int,
    ) -> list[float] | None:
        try:
            import numpy as np
        except ImportError:
            return None

        if isinstance(values, list):
            if not values:
                return None
            target_index = min(max(target_index, 0), len(values) - 1)
            array = np.asarray(values[target_index], dtype=float)
            if array.ndim == 2:
                return array[0].tolist()
            if array.ndim == 1:
                return array.tolist()
            return None

        array = np.asarray(values, dtype=float)
        if array.ndim == 1:
            return array.tolist()
        if array.ndim == 2:
            if array.shape[0] == 1:
                return array[0].tolist()
            if array.shape[1] == 1:
                return array[:, 0].tolist()
            if array.shape[1] == n_features:
                target_index = min(max(target_index, 0), array.shape[0] - 1)
                return array[target_index].tolist()
            return None
        if array.ndim == 3:
            if array.shape[0] == 1 and array.shape[1] == n_features:
                target_index = min(max(target_index, 0), array.shape[2] - 1)
                return array[0, :, target_index].tolist()
            if array.shape[0] == 1 and array.shape[2] == n_features:
                target_index = min(max(target_index, 0), array.shape[1] - 1)
                return array[0, target_index, :].tolist()
            if array.shape[1] == 1 and array.shape[2] == n_features:
                target_index = min(max(target_index, 0), array.shape[0] - 1)
                return array[target_index, 0, :].tolist()
        return None

    def _prediction_shap_context(self, symbol: str, side: OrderSide) -> dict[str, Any]:
        prepared = self._prepare_feature_vector(symbol, len(self._bar_history[symbol]) - 1)
        if prepared is None or not prepared.values:
            return {}

        explainer = self._get_tree_explainer(symbol)
        if explainer is None:
            return {}

        try:
            import numpy as np
        except ImportError:
            return {}

        X = np.array(prepared.values, dtype=float).reshape(1, -1)
        try:
            try:
                shap_values = explainer.shap_values(X, check_additivity=False)
            except TypeError:
                shap_values = explainer.shap_values(X)
        except Exception as exc:
            self._warn_shap_once(
                symbol,
                "explanation_failed",
                "%s %s SHAP explanation failed: %s",
                self.__class__.__name__,
                symbol,
                exc,
            )
            return {}

        model = self._model.get(symbol)
        classes = [int(cls) for cls in getattr(model, "classes_", [])]
        if side == OrderSide.BUY:
            target_class = 1 if 1 in classes else (classes[-1] if classes else 1)
            support_sign = 1.0
            target_label = f"class_{target_class}" if classes else "prob_up"
        elif 2 in classes:
            target_class = 2
            support_sign = 1.0
            target_label = "class_2"
        else:
            target_class = 1 if 1 in classes else (classes[-1] if classes else 1)
            support_sign = -1.0
            target_label = "prob_up_negative_proxy"

        target_index = classes.index(target_class) if target_class in classes else 0
        contributions = self._coerce_shap_contributions(
            shap_values,
            target_index=target_index,
            n_features=len(prepared.values),
        )
        if not contributions or len(contributions) != len(prepared.values):
            return {}

        top_n = max(1, int(self.config.get("shap_top_features", 3)))
        candidates: list[dict[str, Any]] = []
        for name, feature_value, shap_value in zip(prepared.names, prepared.values, contributions):
            shap_value = float(shap_value)
            support_strength = support_sign * shap_value
            candidates.append({
                "feature": name,
                "feature_value": round(float(feature_value), 6),
                "shap_value": round(shap_value, 6),
                "abs_shap_value": round(abs(shap_value), 6),
                "supports_entry": support_strength > 0,
                "_support_strength": support_strength,
            })

        supportive = [item for item in candidates if item["_support_strength"] > 0]
        supportive.sort(key=lambda item: (item["_support_strength"], item["abs_shap_value"]), reverse=True)

        if len(supportive) < top_n:
            remainder = [
                item
                for item in sorted(
                    candidates,
                    key=lambda item: item["abs_shap_value"],
                    reverse=True,
                )
                if item not in supportive
            ]
            selected = supportive + remainder[:top_n - len(supportive)]
        else:
            selected = supportive[:top_n]

        if not selected:
            return {}

        top_features = []
        for rank, item in enumerate(selected[:top_n], start=1):
            top_features.append({
                "rank": rank,
                "feature": item["feature"],
                "feature_value": item["feature_value"],
                "shap_value": item["shap_value"],
                "abs_shap_value": item["abs_shap_value"],
                "supports_entry": item["supports_entry"],
            })

        return {
            "shap_source": "tree_explainer",
            "shap_target": target_label,
            "shap_top_features": top_features,
        }

    def _prediction_snapshot(
        self,
        symbol: str,
        *,
        use_multiclass: bool,
    ) -> _PredictionSnapshot | None:
        try:
            import numpy as np
        except ImportError:
            return None

        model = self._model.get(symbol)
        ensemble_enabled = model is not None and hasattr(model, "component_predict_proba")
        require_agreement = bool(getattr(model, "require_agreement", True)) if model is not None else True

        if not ensemble_enabled:
            if use_multiclass:
                class_probs = self._get_class_probs(symbol)
                if class_probs is None:
                    return None
                prob_long = class_probs.get(1, 0.0)
                prob_short = class_probs.get(2, 1.0 - prob_long)
                agreement_side = OrderSide.BUY if prob_long >= prob_short else OrderSide.SELL
                if 0 in class_probs and class_probs.get(0, 0.0) >= max(prob_long, prob_short):
                    agreement_side = None
                return _PredictionSnapshot(
                    prob_long=prob_long,
                    prob_short=prob_short,
                    class_probs=class_probs,
                    agreement_ok=True,
                    agreement_side=agreement_side,
                    ensemble_enabled=False,
                    context={},
                )

            prob_up = self._predict_prob_up(symbol)
            if prob_up is None:
                return None
            agreement_side = OrderSide.BUY if prob_up >= 0.5 else OrderSide.SELL
            return _PredictionSnapshot(
                prob_long=prob_up,
                prob_short=1.0 - prob_up,
                class_probs=None,
                agreement_ok=True,
                agreement_side=agreement_side,
                ensemble_enabled=False,
                context={},
            )

        if model is None:
            return None

        idx = len(self._bar_history[symbol]) - 1
        prepared = self._prepare_feature_vector(symbol, idx)
        if prepared is None:
            return None

        import warnings

        X = np.array(prepared.values, dtype=float).reshape(1, -1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            probabilities = model.predict_proba(X)

        if len(probabilities) == 0:
            return None

        classes = [int(cls) for cls in getattr(model, "classes_", [])]
        blended_probs = [float(value) for value in probabilities[0]]
        class_probs = {int(cls): float(prob) for cls, prob in zip(classes, blended_probs)}

        component_probabilities: dict[str, dict[int, float]] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw_component_probabilities = model.component_predict_proba(X)
        component_probabilities = {
            str(name): {
                int(cls): float(prob)
                for cls, prob in zip(classes, rows[0])
            }
            for name, rows in raw_component_probabilities.items()
            if len(rows) > 0
        }

        if use_multiclass:
            prob_long = class_probs.get(1, 0.0)
            prob_short = class_probs.get(2, 1.0 - prob_long)
            agreement_side: OrderSide | None = None
            raw_agreement = True
            if component_probabilities:
                member_top_classes: list[int] = []
                for member_probs in component_probabilities.values():
                    if not member_probs:
                        continue
                    top_class = max(member_probs.items(), key=lambda item: item[1])[0]
                    member_top_classes.append(int(top_class))
                if member_top_classes:
                    raw_agreement = len(set(member_top_classes)) == 1
                    if raw_agreement:
                        if member_top_classes[0] == 1:
                            agreement_side = OrderSide.BUY
                        elif member_top_classes[0] == 2:
                            agreement_side = OrderSide.SELL
            agreement_ok = raw_agreement if require_agreement else True
        else:
            prob_up = class_probs.get(1, 0.0)
            prob_long = prob_up
            prob_short = 1.0 - prob_up
            agreement_side = OrderSide.BUY if prob_up >= 0.5 else OrderSide.SELL
            raw_agreement = True
            if component_probabilities:
                member_directions = [
                    OrderSide.BUY if member_probs.get(1, 0.0) >= 0.5 else OrderSide.SELL
                    for member_probs in component_probabilities.values()
                ]
                if member_directions:
                    raw_agreement = len(set(member_directions)) == 1
                    if raw_agreement:
                        agreement_side = member_directions[0]
                    else:
                        agreement_side = None
            agreement_ok = raw_agreement if require_agreement else True

        context: dict[str, Any] = {}
        if ensemble_enabled:
            context = {
                "ensemble_enabled": True,
                "ensemble_agreement": agreement_ok,
                "ensemble_require_agreement": require_agreement,
                "ensemble_agreement_side": agreement_side.value if agreement_side else None,
                "ensemble_weights": {
                    "gradient_boosting": round(float(getattr(model, "primary_weight", 0.6)), 4),
                    "lightgbm": round(float(getattr(model, "secondary_weight", 0.4)), 4),
                },
                "ensemble_component_probabilities": {
                    name: {str(cls): round(prob, 6) for cls, prob in member_probs.items()}
                    for name, member_probs in component_probabilities.items()
                },
            }

        return _PredictionSnapshot(
            prob_long=prob_long,
            prob_short=prob_short,
            class_probs=class_probs if use_multiclass else None,
            agreement_ok=agreement_ok,
            agreement_side=agreement_side,
            ensemble_enabled=ensemble_enabled,
            context=context,
        )

    def _predict_prob_up(self, symbol: str) -> float | None:
        try:
            import numpy as np
        except ImportError:
            return None
        model = self._model.get(symbol)
        if model is None:
            return None
        idx = len(self._bar_history[symbol]) - 1
        prepared = self._prepare_feature_vector(symbol, idx)
        if prepared is None:
            return None
        import warnings
        X = np.array(prepared.values, dtype=float).reshape(1, -1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            proba = model.predict_proba(X)[0]
        classes = list(model.classes_)
        if 1 not in classes:
            return 0.0
        return float(proba[classes.index(1)])

    def _get_class_probs(self, symbol: str) -> dict[int, float] | None:
        try:
            import numpy as np
        except ImportError:
            return None
        model = self._model.get(symbol)
        if model is None:
            return None
        idx = len(self._bar_history[symbol]) - 1
        prepared = self._prepare_feature_vector(symbol, idx)
        if prepared is None:
            return None
        import warnings
        X = np.array(prepared.values, dtype=float).reshape(1, -1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            proba = model.predict_proba(X)[0]
        return {int(cls): float(p) for cls, p in zip(model.classes_, proba)}

    # ── Feature engineering ───────────────────────────────────────────────

    def _compute_features(self, symbol: str, idx: int) -> list[float] | None:
        """Return the active (masked) feature vector for bar at ``idx``.
        Training and prediction both call this so the mask is always consistent.

        During background retraining, _stable_prediction_mask holds the mask
        that was active when retraining was dispatched.  Using the stable mask
        here ensures predictions use the same feature set as the current model
        even if _active_mask was updated by the background thread.
        """
        prepared = self._prepare_feature_vector(symbol, idx)
        if prepared is None:
            return None
        return prepared.values

    def _compute_all_features(self, symbol: str, idx: int) -> list[float] | None:
        """Compute the full feature vector for bar at ``idx``.

        Combines the 14 base features with any extra features from
        ``_compute_extra_features``.  All inputs are look-backward only.
        """
        history = list(self._bar_history[symbol])
        if idx < 30:
            return None

        closes = [h[3] for h in history[:idx + 1]]
        highs = [h[1] for h in history[:idx + 1]]
        lows = [h[2] for h in history[:idx + 1]]
        volumes = [h[4] for h in history[:idx + 1]]

        features = self._compute_base_features(closes, highs, lows, volumes)
        extra = self._compute_extra_features(symbol, idx, closes, highs, lows, volumes)
        features.extend(extra)

        n = self._get_n_features()
        if len(features) != n:
            raise ValueError(
                f"{self.__class__.__name__} feature count mismatch: "
                f"got {len(features)}, expected {n}"
            )
        return features

    def _compute_base_features(
        self,
        closes: list[float],
        highs: list[float],
        lows: list[float],
        volumes: list[float],
    ) -> list[float]:
        """Compute the 14 base features from price/volume slices."""
        c = closes[-1]
        features: list[float] = []

        # 1–4. Short-term momentum (ret_1, ret_3, ret_5, ret_10)
        for n in (1, 3, 5, 10):
            if len(closes) > n and closes[-n - 1] != 0:
                features.append(closes[-1] / closes[-n - 1] - 1)
            else:
                features.append(0.0)

        # 5. Medium-term momentum (ret_20)
        if len(closes) > 20 and closes[-21] != 0:
            features.append(closes[-1] / closes[-21] - 1)
        else:
            features.append(0.0)

        # 6. Slow momentum / trend (ret_50)
        if len(closes) > 50 and closes[-51] != 0:
            features.append(closes[-1] / closes[-51] - 1)
        else:
            features.append(0.0)

        # 7. RSI (normalised to [0, 1])
        features.append(self._rsi(closes, int(self.config.get("rsi_period", 14))) / 100.0)

        # 8. MACD histogram (normalised by price)
        features.append(self._macd_hist(closes) / (c + 1e-10))

        # 9. Bollinger %B
        features.append(self._bb_pct_b(closes, int(self.config.get("bb_period", 20))))

        # 10. ATR as fraction of price
        atr = self._atr(highs, lows, closes, int(self.config.get("atr_period", 14)))
        features.append(atr / (c + 1e-10))

        # 11. Volume ratio vs rolling average
        vol_window = int(self.config.get("volume_window", 20))
        if len(volumes) >= vol_window:
            avg_vol = sum(volumes[-vol_window:]) / vol_window
            features.append(min(volumes[-1] / (avg_vol + 1e-10), 5.0))
        else:
            features.append(1.0)

        # 12. Price position within 20-bar high-low range
        lookback = 20
        if len(closes) >= lookback:
            recent_high = max(highs[-lookback:])
            recent_low = min(lows[-lookback:])
            denom = recent_high - recent_low
            features.append((c - recent_low) / (denom + 1e-10) if denom > 0 else 0.5)
        else:
            features.append(0.5)

        # 13. SMA-20 distance
        if len(closes) >= 20:
            sma20 = sum(closes[-20:]) / 20
            features.append((c - sma20) / (sma20 + 1e-10))
        else:
            features.append(0.0)

        # 14. Volatility regime: 10-bar / 30-bar realised vol ratio
        vol_short = self._realized_vol(closes, 10)
        vol_long = self._realized_vol(closes, 30)
        features.append(min(vol_short / vol_long, 3.0) if vol_long > 0 else 1.0)

        return features

    def _compute_extra_features(
        self,
        symbol: str,
        idx: int,
        closes: list[float],
        highs: list[float],
        lows: list[float],
        volumes: list[float],
    ) -> list[float]:
        """Override in subclasses to append additional features.
        Must return exactly ``_get_n_features() - _N_BASE_FEATURES`` values."""
        return self._compute_cross_asset_features(symbol, idx, closes)

    def _compute_cross_asset_features(
        self,
        symbol: str,
        idx: int,
        closes: list[float],
    ) -> list[float]:
        feature_names = self._cross_asset_feature_names()
        if not feature_names:
            return []

        defaults = [0.0] * len(feature_names)
        reference_symbol = self._cross_asset_reference_symbol(symbol)
        if reference_symbol is None:
            return defaults

        aligned_reference = self._aligned_reference_closes(symbol, reference_symbol, idx)
        if not aligned_reference:
            return defaults

        benchmark_ret_1 = self._window_return(aligned_reference, 1)
        benchmark_ret_5 = self._window_return(aligned_reference, 5)
        benchmark_ret_20 = self._window_return(aligned_reference, 20)
        asset_ret_5 = self._window_return(closes, 5)
        asset_ret_20 = self._window_return(closes, 20)
        benchmark_corr_20, benchmark_beta_20 = self._aligned_correlation_and_beta(
            closes,
            aligned_reference,
            window=20,
        )
        return [
            benchmark_ret_1,
            benchmark_ret_5,
            benchmark_ret_20,
            asset_ret_5 - benchmark_ret_5,
            asset_ret_20 - benchmark_ret_20,
            benchmark_corr_20,
            benchmark_beta_20,
        ]

    def _aligned_reference_closes(
        self,
        symbol: str,
        reference_symbol: str,
        idx: int,
    ) -> list[float | None]:
        timestamps = list(self._bar_timestamps.get(symbol, []))
        if idx >= len(timestamps):
            return []

        reference_points = self._reference_price_points(reference_symbol)
        if not reference_points:
            return []

        allow_equal_timestamp = reference_symbol not in self.symbols
        aligned: list[float | None] = []
        reference_idx = 0
        last_close: float | None = None

        for asset_ts in timestamps[:idx + 1]:
            while reference_idx < len(reference_points):
                reference_ts, reference_close = reference_points[reference_idx]
                if reference_ts < asset_ts or (allow_equal_timestamp and reference_ts == asset_ts):
                    last_close = reference_close
                    reference_idx += 1
                    continue
                break
            aligned.append(last_close)

        return aligned

    def _reference_price_points(self, reference_symbol: str) -> list[tuple[datetime, float]]:
        context_history = self._context_bar_history.get(reference_symbol)
        if context_history:
            return list(context_history)

        reference_bars = self._bar_history.get(reference_symbol)
        reference_timestamps = self._bar_timestamps.get(reference_symbol)
        if not reference_bars or not reference_timestamps:
            return []

        return [
            (ts, float(bar[3]))
            for ts, bar in zip(reference_timestamps, reference_bars)
        ]

    @staticmethod
    def _window_return(values: list[float] | list[float | None], lookback: int) -> float:
        if len(values) <= lookback:
            return 0.0

        current = values[-1]
        previous = values[-lookback - 1]
        if current is None or previous is None or previous == 0:
            return 0.0
        return float(current / previous - 1.0)

    @staticmethod
    def _aligned_correlation_and_beta(
        asset_closes: list[float],
        reference_closes: list[float | None],
        *,
        window: int,
    ) -> tuple[float, float]:
        if len(asset_closes) < 2 or len(reference_closes) < 2:
            return 0.0, 0.0

        asset_returns: list[float] = []
        reference_returns: list[float] = []
        sample_len = min(len(asset_closes), len(reference_closes))
        for i in range(1, sample_len):
            prev_asset = asset_closes[i - 1]
            curr_asset = asset_closes[i]
            prev_reference = reference_closes[i - 1]
            curr_reference = reference_closes[i]
            if prev_asset == 0 or prev_reference in (None, 0) or curr_reference is None:
                continue
            asset_returns.append(curr_asset / prev_asset - 1.0)
            reference_returns.append(curr_reference / prev_reference - 1.0)

        if len(asset_returns) < window or len(reference_returns) < window:
            return 0.0, 0.0

        x = asset_returns[-window:]
        y = reference_returns[-window:]
        mean_x = sum(x) / window
        mean_y = sum(y) / window
        cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
        var_x = sum((a - mean_x) ** 2 for a in x)
        var_y = sum((b - mean_y) ** 2 for b in y)
        if var_x <= 0 or var_y <= 0:
            return 0.0, 0.0

        corr = cov / ((var_x * var_y) ** 0.5)
        beta = cov / var_y
        return (
            max(-1.0, min(1.0, float(corr))),
            max(-5.0, min(5.0, float(beta))),
        )

    # ── Indicator helpers ─────────────────────────────────────────────────

    @staticmethod
    def _rsi(closes: list[float], period: int) -> float:
        """Wilder's RSI.
        Requires at least 2*period bars: first period bars seed the initial
        simple-average gain/loss; subsequent bars apply Wilder's smoothing
        (prev_avg * (period-1) + current) / period.
        Returns 50.0 when insufficient history.
        """
        if len(closes) <= period:
            return 50.0
        # Seed: simple average of first `period` changes
        seed_changes = [closes[i] - closes[i - 1] for i in range(1, period + 1)]
        avg_gain = sum(max(c, 0) for c in seed_changes) / period
        avg_loss = sum(abs(min(c, 0)) for c in seed_changes) / period
        # Wilder smoothing over remaining bars up to the most recent
        for i in range(period + 1, len(closes)):
            change = closes[i] - closes[i - 1]
            avg_gain = (avg_gain * (period - 1) + max(change, 0)) / period
            avg_loss = (avg_loss * (period - 1) + abs(min(change, 0))) / period
        if avg_gain == 0 and avg_loss == 0:
            return 50.0
        if avg_loss == 0:
            return 100.0
        return 100 - (100 / (1 + avg_gain / avg_loss))

    @staticmethod
    def _ema(values: list[float], period: int) -> float:
        k = 2 / (period + 1)
        result = values[0]
        for v in values[1:]:
            result = v * k + result * (1 - k)
        return result

    def _macd_hist(self, closes: list[float]) -> float:
        """MACD histogram = MACD line − signal line.

        Uses proper cumulative EMAs:
          MACD line   = EMA(12) − EMA(26), both running from bar 0
          Signal line = EMA(9) of MACD line values since EMA(26) is warmed up

        Requires ≥ 34 bars (26 EMA warmup + 9 signal warmup - 1).

        Prior implementation restarted EMA(12) and EMA(26) from fresh 26-bar
        windows for each of the 9 signal bars, producing near-zero values that
        carry no trend information.
        """
        if len(closes) < 34:
            return 0.0

        k12 = 2.0 / 13   # EMA(12) multiplier
        k26 = 2.0 / 27   # EMA(26) multiplier
        k9 = 2.0 / 10    # Signal line EMA(9) multiplier

        # Accumulate EMA12 and EMA26 over the full history from bar 0
        ema12 = closes[0]
        ema26 = closes[0]
        macd_values: list[float] = []

        for i in range(1, len(closes)):
            ema12 = closes[i] * k12 + ema12 * (1 - k12)
            ema26 = closes[i] * k26 + ema26 * (1 - k26)
            if i >= 25:  # start collecting after EMA(26) has seen 26 bars
                macd_values.append(ema12 - ema26)

        if len(macd_values) < 9:
            return 0.0

        # EMA(9) of MACD line values (signal line), accumulated from first MACD bar
        signal = macd_values[0]
        for v in macd_values[1:]:
            signal = v * k9 + signal * (1 - k9)

        return macd_values[-1] - signal

    @staticmethod
    def _bb_pct_b(closes: list[float], period: int) -> float:
        if len(closes) < period:
            return 0.5
        window = closes[-period:]
        mean = sum(window) / period
        std = (sum((x - mean) ** 2 for x in window) / period) ** 0.5
        if std == 0:
            return 0.5
        upper = mean + 2 * std
        lower = mean - 2 * std
        return (closes[-1] - lower) / (upper - lower + 1e-10)

    @staticmethod
    def _atr(
        highs: list[float],
        lows: list[float],
        closes: list[float],
        period: int,
    ) -> float:
        """Wilder's smoothed ATR (EMA with alpha=1/period).

        Initialised with a simple average of the first ``period`` true ranges,
        then smoothed forward.  More stable than the plain average because it
        weights recent volatility rather than treating all ``period`` bars equally.
        """
        if len(closes) < period + 1:
            return 0.0
        # Compute all true ranges
        trs = [
            max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
            for i in range(1, len(closes))
        ]
        if len(trs) < period:
            return 0.0
        # Seed with simple average of first `period` TRs
        atr = sum(trs[:period]) / period
        # Wilder's smoothing: ATR = (ATR_prev * (period-1) + TR) / period
        for tr in trs[period:]:
            atr = (atr * (period - 1) + tr) / period
        return atr
