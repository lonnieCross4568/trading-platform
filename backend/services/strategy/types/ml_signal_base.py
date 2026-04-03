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
from decimal import Decimal
from typing import Any

from ..base import BaseStrategy
from core.models.enums import OrderSide, OrderType
from core.models.events import BarEvent, SignalEvent

logger = logging.getLogger(__name__)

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

        if tp_hit and sl_hit:
            # Both touched on the same bar — ambiguous; treat as neutral
            return 0
        if tp_hit:
            return 1
        if sl_hit:
            return 2 if use_multiclass else 0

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
        return list(_BASE_FEATURE_NAMES)

    def _get_n_features(self) -> int:
        return len(self._get_feature_names())

    # ── Initialization ────────────────────────────────────────────────────

    def _setup_indicators(self, symbol: str) -> None:
        n_features = self._get_n_features()
        if not hasattr(self, "_bar_history"):
            self._bar_history: dict[str, list[tuple[float, float, float, float, float]]] = {}
            self._model: dict[str, Any] = {}
            self._model_trained: dict[str, bool] = {}
            self._bars_since_retrain: dict[str, int] = {}
            self._position_bars_held: dict[str, int] = {}
            self._feat_imp_ema: dict[str, list[float]] = {}
            self._active_mask: dict[str, list[bool]] = {}

        self._bar_history[symbol] = []
        self._model[symbol] = None
        self._model_trained[symbol] = False
        self._bars_since_retrain[symbol] = 0
        self._position_bars_held[symbol] = 0
        self._feat_imp_ema[symbol] = [1.0 / n_features] * n_features
        self._active_mask[symbol] = [True] * n_features

    # ── Warm-up support ───────────────────────────────────────────────────

    def _update_indicators(self, event: BarEvent) -> None:
        """Accumulate bar history during engine warm-up."""
        self._append_bar(event.candle)

    def _append_bar(self, candle: Any) -> None:
        """Append a candle to the bar history buffer and trim to max size."""
        sym = candle.symbol
        if sym not in self._bar_history:
            return
        self._bar_history[sym].append((
            float(candle.open),
            float(candle.high),
            float(candle.low),
            float(candle.close),
            float(candle.volume),
        ))
        training_window = int(self.config.get("training_window", 200))
        lookahead = int(self.config.get("lookahead_bars", 5))
        max_buf = training_window + lookahead + 60
        if len(self._bar_history[sym]) > max_buf:
            self._bar_history[sym] = self._bar_history[sym][-max_buf:]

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

        self._bars_since_retrain[sym] += 1
        retrain_every = int(self.config.get("retrain_every", 50))
        if not self._model_trained[sym] or self._bars_since_retrain[sym] >= retrain_every:
            self._train_model(sym)
            self._bars_since_retrain[sym] = 0

        if not self._model_trained[sym]:
            return []

        use_multiclass = bool(self.config.get("use_multiclass", True))
        if use_multiclass:
            class_probs = self._get_class_probs(sym)
            if class_probs is None:
                return []
            prob_long = class_probs.get(1, 0.0)
            prob_short = class_probs.get(2, 1.0 - prob_long)
        else:
            prob_up = self._predict_prob_up(sym)
            if prob_up is None:
                return []
            prob_long = prob_up
            prob_short = 1.0 - prob_up

        close = float(candle.close)
        confidence_threshold = float(self.config.get("confidence_threshold", 0.45))
        signals: list[SignalEvent] = []

        # ── Exit logic ────────────────────────────────────────────────────
        if sym in self._open_positions:
            pos = self._open_positions[sym]
            pos_side = pos.get("side", OrderSide.BUY)
            entry_price = float(pos["entry_price"])
            self._position_bars_held[sym] = self._position_bars_held.get(sym, 0) + 1
            bars_held = self._position_bars_held[sym]

            tp_pct = float(self.config.get("take_profit_pct", 2.0)) / 100
            sl_pct = float(self.config.get("stop_loss_pct", 1.0)) / 100
            max_hold = int(self.config.get("max_hold_bars", lookahead))

            bar_high = float(candle.high)
            bar_low = float(candle.low)

            exit_reason = None
            if pos_side == OrderSide.BUY:
                if bar_high >= entry_price * (1 + tp_pct):
                    exit_reason = "take_profit"
                elif bar_low <= entry_price * (1 - sl_pct):
                    exit_reason = "stop_loss"
                elif bars_held >= max_hold:
                    exit_reason = "time_exit"
                elif prob_long < 0.5:
                    exit_reason = "signal_reversal"
            else:
                if bar_low <= entry_price * (1 - tp_pct):
                    exit_reason = "take_profit"
                elif bar_high >= entry_price * (1 + sl_pct):
                    exit_reason = "stop_loss"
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
        base_size_pct = float(self.config.get("position_size_pct", 5.0)) / 100
        use_kelly = bool(self.config.get("use_kelly", False))
        kelly_fraction = float(self.config.get("kelly_fraction", 0.5))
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

        if prob_long >= confidence_threshold:
            if min_edge_pct > 0 and long_edge < min_edge:
                return signals
            if use_regime and self._classify_regime(sym) == "bear":
                return signals
            if not self._confirm_entry(sym, OrderSide.BUY):
                return signals
            if use_kelly:
                edge = 2 * prob_long - 1
                size_pct = base_size_pct * kelly_fraction * edge
            else:
                size_pct = base_size_pct
            budget = float(self.current_equity) * size_pct
            raw_qty = budget / close
            qty = round(raw_qty, 8) if raw_qty >= 0.00001 else 0
            if qty > 0:
                signals.append(self._make_entry_signal(
                    symbol=sym,
                    quantity=Decimal(str(qty)),
                    timestamp=event.timestamp,
                    side=OrderSide.BUY,
                    context={
                        "prob_up": round(prob_long, 3),
                        "entry_reason": "ml_signal_long",
                        "kelly_size_pct": round(size_pct * 100, 4),
                    },
                ))
        elif bool(self.config.get("allow_short", False)) and prob_short >= confidence_threshold:
            if min_edge_pct > 0 and short_edge < min_edge:
                return signals
            if use_regime and self._classify_regime(sym) == "bull":
                return signals
            if not self._confirm_entry(sym, OrderSide.SELL):
                return signals
            if use_kelly:
                edge = 2 * prob_short - 1
                size_pct = base_size_pct * kelly_fraction * edge
            else:
                size_pct = base_size_pct
            budget = float(self.current_equity) * size_pct
            raw_qty = budget / close
            qty = round(raw_qty, 8) if raw_qty >= 0.00001 else 0
            if qty > 0:
                signals.append(self._make_entry_signal(
                    symbol=sym,
                    quantity=Decimal(str(qty)),
                    timestamp=event.timestamp,
                    side=OrderSide.SELL,
                    context={
                        "prob_up": round(prob_long, 3),
                        "entry_reason": "ml_signal_short",
                        "kelly_size_pct": round(size_pct * 100, 4),
                    },
                ))

        return signals

    # ── Entry confirmation hook ───────────────────────────────────────────

    def _confirm_entry(self, symbol: str, side: OrderSide) -> bool:
        """Optional confirmation gate before entering a position.
        Override in subclasses to add L2, spread, or trend checks.
        Default: always confirmed."""
        return True

    # ── Regime classification ─────────────────────────────────────────────

    def _classify_regime(self, symbol: str) -> str | None:
        closes = [h[3] for h in self._bar_history[symbol]]
        fast_period = int(self.config.get("regime_sma_fast", 20))
        slow_period = int(self.config.get("regime_sma_slow", 50))
        range_threshold = float(self.config.get("regime_range_threshold", 0.005))

        if len(closes) < slow_period:
            return None

        fast_sma = sum(closes[-fast_period:]) / fast_period
        slow_sma = sum(closes[-slow_period:]) / slow_period

        if slow_sma == 0:
            return None

        diff_pct = (fast_sma - slow_sma) / slow_sma
        if diff_pct > range_threshold:
            return "bull"
        if diff_pct < -range_threshold:
            return "bear"
        return "ranging"

    # ── ML core ───────────────────────────────────────────────────────────

    def _train_model(self, symbol: str) -> None:
        try:
            import numpy as np
        except ImportError:
            logger.warning("numpy not installed — %s cannot train.", self.__class__.__name__)
            return

        n_features = self._get_n_features()
        history = self._bar_history[symbol]
        training_window = int(self.config.get("training_window", 200))
        lookahead = int(self.config.get("lookahead_bars", 5))
        use_vol_label = bool(self.config.get("use_vol_adjusted_label", True))
        vol_target_k = float(
            self.config.get("vol_target_k", self.config.get("target_return_pct", 1.5))
        )
        atr_period = int(self.config.get("atr_period", 14))
        use_multiclass = bool(self.config.get("use_multiclass", True))

        # Refresh active feature mask before building the training matrix so
        # training and prediction always use the same feature set.
        feat_threshold = float(self.config.get("feature_selection_threshold", 0.01))
        ema = self._feat_imp_ema.get(symbol, [1.0 / n_features] * n_features)
        total_ema = sum(ema) or 1.0
        norm_imp = [v / total_ema for v in ema]
        new_mask = [v >= feat_threshold for v in norm_imp]
        if sum(new_mask) < 4:
            top4 = sorted(range(n_features), key=lambda i: norm_imp[i], reverse=True)[:4]
            new_mask = [i in top4 for i in range(n_features)]
        self._active_mask[symbol] = new_mask

        end_idx = len(history) - lookahead - 1
        start_idx = max(30, end_idx - training_window)

        all_highs = [h[1] for h in history]
        all_lows = [h[2] for h in history]
        all_closes = [h[3] for h in history]

        X_rows: list[list[float]] = []
        y_rows: list[int] = []

        tp_pct = float(self.config.get("take_profit_pct", 2.0)) / 100
        sl_pct = float(self.config.get("stop_loss_pct", 1.0)) / 100

        for i in range(start_idx, end_idx + 1):
            features = self._compute_features(symbol, i)
            if features is None:
                continue
            current_close = history[i][3]
            if current_close == 0:
                continue

            if use_vol_label:
                atr = self._atr(all_highs[:i + 1], all_lows[:i + 1], all_closes[:i + 1], atr_period)
                threshold = vol_target_k * atr / (current_close + 1e-10)
            else:
                threshold = vol_target_k / 100

            # Use take_profit_pct/stop_loss_pct if they are set and tighter
            # than the vol_target threshold so labels match the actual exit
            # mechanism.  When tp_pct/sl_pct are very loose (defaults) they
            # should not override the vol-calibrated threshold.
            effective_tp = max(tp_pct, threshold)
            effective_sl = max(sl_pct, threshold)

            # Path-dependent label: simulate what the exit mechanism would do
            # over the next `lookahead` bars (matches intrabar TP/SL logic).
            label = _forward_path_label(
                highs=all_highs,
                lows=all_lows,
                entry_close=current_close,
                start=i + 1,
                end=min(i + lookahead, len(history) - 1),
                tp_pct=effective_tp,
                sl_pct=effective_sl,
                use_multiclass=use_multiclass,
            )

            y_rows.append(label)
            X_rows.append(features)

        if len(X_rows) < _MIN_TRAINING_SAMPLES:
            return

        if use_multiclass:
            n_long = sum(1 for y in y_rows if y == 1)
            n_short = sum(1 for y in y_rows if y == 2)
            n_neutral = sum(1 for y in y_rows if y == 0)
            if n_long < 3 or n_short < 3 or n_neutral < 3:
                logger.debug(
                    "%s %s: skipping train — class imbalance (%d long / %d short / %d neutral)",
                    self.__class__.__name__, symbol, n_long, n_short, n_neutral,
                )
                return
        else:
            n_pos = sum(y_rows)
            n_neg = len(y_rows) - n_pos
            if n_pos < 3 or n_neg < 3:
                logger.debug(
                    "%s %s: skipping train — class imbalance (%d pos / %d neg)",
                    self.__class__.__name__, symbol, n_pos, n_neg,
                )
                return

        X = np.array(X_rows, dtype=float)
        y = np.array(y_rows, dtype=int)

        model_type = str(self.config.get("model_type", "gradient_boosting"))
        n_est = int(self.config.get("n_estimators", 100))
        depth = int(self.config.get("max_depth", 3))
        lr = float(self.config.get("learning_rate", 0.1))

        if model_type == "xgboost":
            try:
                from xgboost import XGBClassifier
                model = XGBClassifier(
                    n_estimators=n_est, max_depth=depth, learning_rate=lr,
                    subsample=0.8, use_label_encoder=False,
                    eval_metric="logloss", random_state=42, verbosity=0,
                )
            except ImportError:
                logger.warning("xgboost not installed, falling back to GradientBoosting")
                model_type = "gradient_boosting"
        elif model_type == "lightgbm":
            try:
                from lightgbm import LGBMClassifier
                model = LGBMClassifier(
                    n_estimators=n_est, max_depth=depth, learning_rate=lr,
                    subsample=0.8, random_state=42, verbosity=-1,
                )
            except ImportError:
                logger.warning("lightgbm not installed, falling back to GradientBoosting")
                model_type = "gradient_boosting"

        if model_type == "gradient_boosting":
            from sklearn.ensemble import GradientBoostingClassifier
            model = GradientBoostingClassifier(
                n_estimators=n_est, max_depth=depth, learning_rate=lr,
                subsample=0.8, min_samples_leaf=5, random_state=42,
            )
        model.fit(X, y)
        self._model[symbol] = model
        self._model_trained[symbol] = True

        # Update feature importance EMA (mask refresh happens at next retrain)
        if hasattr(model, "feature_importances_"):
            raw_imp = list(model.feature_importances_)
            active_indices = [i for i, m in enumerate(self._active_mask[symbol]) if m]
            full_imp = [0.0] * n_features
            for feat_idx, imp in zip(active_indices, raw_imp):
                full_imp[feat_idx] = imp

            alpha = 0.3
            prev_ema = self._feat_imp_ema.get(symbol, [1.0 / n_features] * n_features)
            self._feat_imp_ema[symbol] = [
                alpha * new + (1 - alpha) * old
                for new, old in zip(full_imp, prev_ema)
            ]

            updated_ema = self._feat_imp_ema[symbol]
            total_upd = sum(updated_ema) or 1.0
            norm_upd = [v / total_upd for v in updated_ema]
            feat_names = self._get_feature_names()
            active_names = [
                f"{feat_names[i]}={norm_upd[i]:.3f}"
                for i in range(n_features)
                if self._active_mask[symbol][i]
            ]
            dropped_names = [
                feat_names[i] for i in range(n_features)
                if not self._active_mask[symbol][i]
            ]
            logger.info(
                "%s %s feature importances — active (%d): %s | dropped (%d): %s",
                self.__class__.__name__, symbol, sum(self._active_mask[symbol]),
                ", ".join(active_names),
                len(dropped_names), ", ".join(dropped_names) or "none",
            )

        if use_multiclass:
            logger.info(
                "%s: trained on %d samples for %s "
                "(long=%.0f%% short=%.0f%% neutral=%.0f%%, %d estimators, depth %d)",
                self.__class__.__name__, len(y), symbol,
                100 * n_long / len(y), 100 * n_short / len(y), 100 * n_neutral / len(y),
                model.n_estimators, model.max_depth,
            )
        else:
            logger.info(
                "%s: trained on %d samples for %s (%.0f%% positive labels, %d estimators, depth %d)",
                self.__class__.__name__, len(y), symbol,
                100 * n_pos / len(y), model.n_estimators, model.max_depth,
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
        features = self._compute_features(symbol, idx)
        if features is None:
            return None
        import warnings
        X = np.array(features, dtype=float).reshape(1, -1)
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
        features = self._compute_features(symbol, idx)
        if features is None:
            return None
        import warnings
        X = np.array(features, dtype=float).reshape(1, -1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            proba = model.predict_proba(X)[0]
        return {int(cls): float(p) for cls, p in zip(model.classes_, proba)}

    # ── Feature engineering ───────────────────────────────────────────────

    def _compute_features(self, symbol: str, idx: int) -> list[float] | None:
        """Return the active (masked) feature vector for bar at ``idx``.
        Training and prediction both call this so the mask is always consistent."""
        full = self._compute_all_features(symbol, idx)
        if full is None:
            return None
        mask = self._active_mask.get(symbol)
        n = self._get_n_features()
        if mask is None or len(mask) != n:
            return full
        return [f for f, m in zip(full, mask) if m]

    def _compute_all_features(self, symbol: str, idx: int) -> list[float] | None:
        """Compute the full feature vector for bar at ``idx``.

        Combines the 14 base features with any extra features from
        ``_compute_extra_features``.  All inputs are look-backward only.
        """
        history = self._bar_history[symbol]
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
        # Uses n+1 closes to produce exactly n simple returns.
        def _realised_vol(cl: list[float], n: int) -> float:
            if len(cl) < n + 1:
                return 0.0
            window = cl[-(n + 1):]
            rets = [window[i] / window[i - 1] - 1 for i in range(1, n + 1) if window[i - 1] != 0]
            if not rets:
                return 0.0
            mean_r = sum(rets) / len(rets)
            return (sum((r - mean_r) ** 2 for r in rets) / len(rets)) ** 0.5

        vol_short = _realised_vol(closes, 10)
        vol_long = _realised_vol(closes, 30)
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
        return []

    # ── Indicator helpers ─────────────────────────────────────────────────

    @staticmethod
    def _rsi(closes: list[float], period: int) -> float:
        """Wilder's RSI.
        Requires at least 2*period bars: first period bars seed the initial
        simple-average gain/loss; subsequent bars apply Wilder's smoothing
        (prev_avg * (period-1) + current) / period.
        Returns 50.0 when insufficient history.
        """
        if len(closes) < 2 * period + 1:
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
        MACD line = EMA(12) − EMA(26).
        Signal line = EMA(9) of the last 9 MACD line values.
        Requires at least 26 + 8 = 34 bars.
        """
        if len(closes) < 34:
            return 0.0
        # Build the last 9 MACD line values, each computed over a 26-bar window
        # ending at bars [-9], [-8], ..., [-1] (most recent last).
        macd_series: list[float] = []
        for i in range(-9, 0):
            # window: 26 bars ending at position i
            end = len(closes) + i + 1  # exclusive
            start = end - 26
            if start < 0:
                macd_series.append(0.0)
                continue
            w = closes[start:end]
            fast = self._ema(w, 12)
            slow = self._ema(w, 26)
            macd_series.append(fast - slow)
        signal_line = self._ema(macd_series, 9)
        macd_line = macd_series[-1]
        return macd_line - signal_line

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
        if len(closes) < period + 1:
            return 0.0
        trs = [
            max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
            for i in range(-period, 0)
        ]
        return sum(trs) / period
