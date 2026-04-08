"""
HybridStrategy — swing-oriented signal stacking over ML, breakout, and sentiment.

This strategy reuses the MLSignal swing lifecycle for:
  - feature engineering and model training
  - concept drift / edge decay protections
  - TP/SL/time/reversal exits
  - Kelly sizing and regime filters

The only change is entry selection: new positions are opened only when a
weighted composite score built from three components crosses a threshold:

  1. ML directional edge      = prob_long - prob_short      [-1, +1]
  2. Breakout confirmation    = -1 / 0 / +1                [-1, +1]
  3. News sentiment bias      = sentiment EMA               [-1, +1]

By default the strategy is intentionally ML-dominant. Breakout and sentiment
must confirm weaker ML edges rather than overpower them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from core.models.enums import OrderSide, OrderType
from core.models.events import BarEvent, SignalEvent

from .ml_signal_swing import MLSignalSwing


@dataclass(frozen=True)
class _HybridDecision:
    composite_score: float
    ml_component: float
    breakout_component: float
    sentiment_component: float
    ml_weight: float
    breakout_weight: float
    sentiment_weight: float
    long_threshold: float
    short_threshold: float
    channel_high: float | None = None
    channel_low: float | None = None
    atr: float | None = None
    breakout_state: str = "unavailable"


class HybridStrategy(MLSignalSwing):
    """
    Hybrid signal-stacking strategy for daily / swing trading.

    Safe assumptions:
      - Entries still require the ML model to clear the configured
        confidence_threshold in the trade direction.
      - Kelly sizing continues to use the raw ML directional probability,
        not the composite score, because the composite is not calibrated
        as a true probability.
      - Breakout confirmation reuses the current bar history instead of
        composing a second live BreakoutStrategy instance.
    """

    STRATEGY_TYPE = "hybrid"
    DISPLAY_NAME = "Hybrid Signal Stack"

    @staticmethod
    def _coerce_unit_interval(value: Any, default: float) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(parsed):
            return default
        return min(max(parsed, 0.0), 1.0)

    @staticmethod
    def _coerce_signed_unit(value: Any, default: float = 0.0) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(parsed):
            return default
        return min(max(parsed, -1.0), 1.0)

    @staticmethod
    def _coerce_non_negative(value: Any, default: float) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(parsed):
            return default
        return max(parsed, 0.0)

    @staticmethod
    def _coerce_positive_int(value: Any, default: int, minimum: int = 1) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return max(default, minimum)
        return max(parsed, minimum)

    def _hybrid_weights(self) -> tuple[float, float, float]:
        defaults = (0.6, 0.3, 0.1)
        weights_cfg = self.config.get("hybrid_weights")

        if isinstance(weights_cfg, dict):
            ml_weight = self._coerce_non_negative(weights_cfg.get("ml", defaults[0]), defaults[0])
            breakout_weight = self._coerce_non_negative(
                weights_cfg.get("breakout", defaults[1]),
                defaults[1],
            )
            sentiment_weight = self._coerce_non_negative(
                weights_cfg.get("sentiment", weights_cfg.get("news", defaults[2])),
                defaults[2],
            )
        else:
            ml_weight = self._coerce_non_negative(
                self.config.get("hybrid_ml_weight", defaults[0]),
                defaults[0],
            )
            breakout_weight = self._coerce_non_negative(
                self.config.get("hybrid_breakout_weight", defaults[1]),
                defaults[1],
            )
            sentiment_weight = self._coerce_non_negative(
                self.config.get("hybrid_sentiment_weight", defaults[2]),
                defaults[2],
            )

        total = ml_weight + breakout_weight + sentiment_weight
        if total <= 1e-12:
            return defaults
        return (
            ml_weight / total,
            breakout_weight / total,
            sentiment_weight / total,
        )

    def _hybrid_thresholds(self) -> tuple[float, float]:
        default_threshold = self._coerce_unit_interval(
            self.config.get("hybrid_entry_threshold", 0.30),
            0.30,
        )
        long_threshold = self._coerce_unit_interval(
            self.config.get("hybrid_long_threshold", default_threshold),
            default_threshold,
        )
        short_threshold = self._coerce_unit_interval(
            self.config.get("hybrid_short_threshold", default_threshold),
            default_threshold,
        )
        return long_threshold, short_threshold

    def _breakout_component(self, symbol: str) -> tuple[float, float | None, float | None, float | None, str]:
        history = list(self._bar_history.get(symbol, []))
        breakout_period = self._coerce_positive_int(
            self.config.get(
                "hybrid_breakout_period",
                self.config.get("breakout_period", 20),
            ),
            20,
            minimum=2,
        )
        atr_period = self._coerce_positive_int(
            self.config.get(
                "hybrid_breakout_atr_period",
                self.config.get("atr_period", 14),
            ),
            14,
            minimum=2,
        )
        min_required = max(breakout_period + 1, atr_period + 1)
        if len(history) < min_required:
            return 0.0, None, None, None, "insufficient_history"

        highs = [row[1] for row in history]
        lows = [row[2] for row in history]
        closes = [row[3] for row in history]
        latest_high = highs[-1]
        latest_low = lows[-1]
        latest_close = closes[-1]

        channel_high = max(highs[-(breakout_period + 1):-1])
        channel_low = min(lows[-(breakout_period + 1):-1])
        atr = self._atr(highs, lows, closes, atr_period)
        if atr <= 0:
            return 0.0, channel_high, channel_low, None, "atr_unavailable"

        min_atr_pct = self._coerce_non_negative(self.config.get("min_atr_pct", 0.0), 0.0)
        if latest_close > 0 and min_atr_pct > 0 and (atr / latest_close) < (min_atr_pct / 100):
            return 0.0, channel_high, channel_low, atr, "min_atr_filtered"

        require_close = bool(
            self.config.get(
                "hybrid_require_close_above",
                self.config.get("require_close_above", True),
            )
        )
        long_trigger = latest_close if require_close else latest_high
        short_trigger = latest_close if require_close else latest_low

        if long_trigger > channel_high:
            return 1.0, channel_high, channel_low, atr, "long_breakout"
        if short_trigger < channel_low:
            return -1.0, channel_high, channel_low, atr, "short_breakout"
        return 0.0, channel_high, channel_low, atr, "inside_channel"

    def _compute_hybrid_decision(
        self,
        symbol: str,
        *,
        prob_long: float,
        prob_short: float,
    ) -> _HybridDecision:
        ml_weight, breakout_weight, sentiment_weight = self._hybrid_weights()
        long_threshold, short_threshold = self._hybrid_thresholds()
        breakout_component, channel_high, channel_low, atr, breakout_state = self._breakout_component(symbol)
        sentiment_component = self._coerce_signed_unit(self._get_news_filter_score(symbol), 0.0)
        ml_component = self._coerce_signed_unit(prob_long - prob_short, 0.0)
        composite = (
            ml_weight * ml_component
            + breakout_weight * breakout_component
            + sentiment_weight * sentiment_component
        )
        composite = self._coerce_signed_unit(composite, 0.0)
        return _HybridDecision(
            composite_score=composite,
            ml_component=ml_component,
            breakout_component=breakout_component,
            sentiment_component=sentiment_component,
            ml_weight=ml_weight,
            breakout_weight=breakout_weight,
            sentiment_weight=sentiment_weight,
            long_threshold=long_threshold,
            short_threshold=short_threshold,
            channel_high=channel_high,
            channel_low=channel_low,
            atr=atr,
            breakout_state=breakout_state,
        )

    @staticmethod
    def _kelly_context(size_pct: float, kelly_result: Any | None) -> dict[str, Any]:
        context = {
            "kelly_size_pct": round(size_pct * 100, 4),
        }
        if kelly_result is None:
            return context
        context.update({
            "kelly_full_pct": round(kelly_result.full_kelly_pct * 100, 4),
            "kelly_applied_pct": round(kelly_result.applied_kelly_pct * 100, 4),
            "kelly_base_cap_pct": round(kelly_result.base_cap_pct * 100, 4),
            "kelly_risk_cap_pct": round(kelly_result.risk_cap_pct * 100, 4),
            "kelly_risk_budget_pct": round(kelly_result.risk_budget_pct * 100, 4),
            "kelly_odds": round(kelly_result.odds, 6),
            "kelly_capped_by": list(kelly_result.capped_by),
        })
        return context

    def _hybrid_entry_context(
        self,
        *,
        symbol: str,
        side: OrderSide,
        prob_long: float,
        prob_short: float,
        size_pct: float,
        decision: _HybridDecision,
        current_regime: str | None,
        kelly_result: Any | None,
        prediction_context: dict[str, Any],
    ) -> dict[str, Any]:
        threshold = decision.long_threshold if side == OrderSide.BUY else decision.short_threshold
        entry_signal_quality = max(
            0.0,
            min(
                1.0,
                (decision.composite_score - threshold) / max(1.0 - threshold, 1e-9),
            ),
        )
        context = {
            "prob_up": round(prob_long, 3),
            "prob_down": round(prob_short, 3),
            "entry_reason": "hybrid_long" if side == OrderSide.BUY else "hybrid_short",
            "entry_signal_quality": round(entry_signal_quality, 4),
            "hybrid_composite_score": round(decision.composite_score, 4),
            "hybrid_ml_component": round(decision.ml_component, 4),
            "hybrid_breakout_component": round(decision.breakout_component, 4),
            "hybrid_sentiment_component": round(decision.sentiment_component, 4),
            "hybrid_ml_weight": round(decision.ml_weight, 4),
            "hybrid_breakout_weight": round(decision.breakout_weight, 4),
            "hybrid_sentiment_weight": round(decision.sentiment_weight, 4),
            "hybrid_long_threshold": round(decision.long_threshold, 4),
            "hybrid_short_threshold": round(decision.short_threshold, 4),
            "hybrid_breakout_state": decision.breakout_state,
        }
        context.update(prediction_context)
        if current_regime is not None:
            context["current_regime"] = current_regime
        if decision.channel_high is not None:
            context["channel_high"] = round(decision.channel_high, 4)
        if decision.channel_low is not None:
            context["channel_low"] = round(decision.channel_low, 4)
        if decision.atr is not None:
            context["atr"] = round(decision.atr, 4)
        context.update(self._kelly_context(size_pct, kelly_result))
        context.update(self._prediction_shap_context(symbol, side))
        return context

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
            if self._retrain_futures.get(sym) is None:
                if not self._model_trained[sym]:
                    self._apply_training_candidate(sym, self._train_model(sym))
                    self._bars_since_retrain[sym] = 0
                else:
                    self._stable_prediction_mask[sym] = list(self._active_mask.get(sym, []))
                    self._retrain_futures[sym] = self._retrain_executor.submit(
                        self._train_model,
                        sym,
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

        if drift_blocks_entries or edge_decay_blocks_entries:
            return signals
        if prediction.ensemble_enabled and not prediction.agreement_ok:
            return signals

        base_size_pct = float(self.config.get("position_size_pct", 5.0)) / 100
        use_kelly = bool(self.config.get("use_kelly", False))
        use_regime = bool(self.config.get("regime_filter", False))
        allow_short = bool(self.config.get("allow_short", False))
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
        decision = self._compute_hybrid_decision(
            sym,
            prob_long=prob_long,
            prob_short=prob_short,
        )

        if prob_long >= confidence_threshold and decision.composite_score >= decision.long_threshold:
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
                signals.append(self._make_entry_signal(
                    symbol=sym,
                    quantity=qty,
                    timestamp=event.timestamp,
                    side=OrderSide.BUY,
                    context=self._hybrid_entry_context(
                        symbol=sym,
                        side=OrderSide.BUY,
                        prob_long=prob_long,
                        prob_short=prob_short,
                        size_pct=size_pct,
                        decision=decision,
                        current_regime=current_regime,
                        kelly_result=kelly_result,
                        prediction_context=prediction.context,
                    ),
                ))
        elif allow_short and prob_short >= confidence_threshold and decision.composite_score <= -decision.short_threshold:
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
                signals.append(self._make_entry_signal(
                    symbol=sym,
                    quantity=qty,
                    timestamp=event.timestamp,
                    side=OrderSide.SELL,
                    context=self._hybrid_entry_context(
                        symbol=sym,
                        side=OrderSide.SELL,
                        prob_long=prob_long,
                        prob_short=prob_short,
                        size_pct=size_pct,
                        decision=decision,
                        current_regime=current_regime,
                        kelly_result=kelly_result,
                        prediction_context=prediction.context,
                    ),
                ))

        return self._filter_entry_signals(signals, event.timestamp)
