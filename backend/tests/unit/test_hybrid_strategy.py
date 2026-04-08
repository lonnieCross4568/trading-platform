"""
Unit tests for HybridStrategy.

Covers:
  - loader registration
  - long entries require the hybrid composite threshold
  - negative sentiment can veto an otherwise marginal long setup
  - short entries use the negative composite path
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import patch
from unittest.mock import MagicMock

from services.strategy.loader import get_strategy_class
from services.strategy.types.hybrid import HybridStrategy
from core.models.entities import UnifiedCandle
from core.models.enums import DataProvider, OrderSide
from core.models.events import BarEvent


SYMBOL = "SPY"


def _config(**overrides) -> dict:
    defaults = {
        "strategy_id": str(uuid.uuid4()),
        "training_window": 60,
        "lookahead_bars": 3,
        "confidence_threshold": 0.55,
        "retrain_every": 20,
        "take_profit_pct": 2.0,
        "stop_loss_pct": 1.0,
        "position_size_pct": 10.0,
        "breakout_period": 5,
        "atr_period": 3,
        "hybrid_entry_threshold": 0.30,
        "hybrid_ml_weight": 0.6,
        "hybrid_breakout_weight": 0.3,
        "hybrid_sentiment_weight": 0.1,
        "allow_short": False,
        "use_multiclass": False,
    }
    defaults.update(overrides)
    return defaults


def _make_strategy(**overrides) -> HybridStrategy:
    strategy = HybridStrategy(config=_config(**overrides))
    strategy.initialize(symbols=[SYMBOL], initial_capital=Decimal("10000"), is_backtest=True)
    return strategy


def _bar(close: float, *, dt: datetime | None = None) -> BarEvent:
    timestamp = dt or datetime(2024, 1, 2, tzinfo=timezone.utc)
    candle = UnifiedCandle(
        symbol=SYMBOL,
        interval="1Day",
        timestamp=timestamp,
        open=close * 0.999,
        high=close * 1.001,
        low=close * 0.999,
        close=close,
        volume=1_000_000.0,
        vwap=close,
        trade_count=100,
        provider=DataProvider.ALPACA,
    )
    return BarEvent(timestamp=timestamp, candle=candle)


def _prime_history(strategy: HybridStrategy, *, tail: list[float]) -> None:
    varied_prefix = [100.0 + (idx % 7) * 0.15 for idx in range(58)]
    for close in varied_prefix + tail:
        strategy._bar_history[SYMBOL].append((
            close * 0.999,
            close * 1.001,
            close * 0.999,
            close,
            1_000_000.0,
        ))
    strategy._model_trained[SYMBOL] = True
    strategy._bars_since_retrain[SYMBOL] = 0


class TestHybridLoader:
    def test_hybrid_registered(self):
        cls = get_strategy_class("hybrid")
        assert cls is HybridStrategy


class TestHybridEntries:
    def test_long_entry_requires_composite_confirmation(self):
        strategy = _make_strategy()
        _prime_history(strategy, tail=[100.0] * 5)

        with patch.object(strategy, "_predict_prob_up", return_value=0.70):
            signals = strategy.on_bar(_bar(100.0))

        assert not any(signal.side == OrderSide.BUY for signal in signals)

    def test_long_entry_emits_hybrid_context_when_breakout_aligns(self):
        strategy = _make_strategy()
        _prime_history(strategy, tail=[100.0] * 5)
        strategy._sentiment[SYMBOL] = 0.25

        with patch.object(strategy, "_predict_prob_up", return_value=0.75):
            signals = strategy.on_bar(_bar(103.0))

        buys = [signal for signal in signals if signal.side == OrderSide.BUY]
        assert len(buys) == 1
        context = buys[0].signal_context
        assert context["entry_reason"] == "hybrid_long"
        assert context["hybrid_composite_score"] > context["hybrid_long_threshold"]
        assert context["hybrid_breakout_state"] == "long_breakout"
        assert context["hybrid_breakout_component"] == 1.0

    def test_negative_sentiment_vetoes_marginal_long_setup(self):
        strategy = _make_strategy(
            hybrid_ml_weight=0.5,
            hybrid_breakout_weight=0.2,
            hybrid_sentiment_weight=0.3,
            hybrid_entry_threshold=0.30,
        )
        _prime_history(strategy, tail=[100.0] * 5)
        strategy._sentiment[SYMBOL] = -1.0

        with patch.object(strategy, "_predict_prob_up", return_value=0.60):
            signals = strategy.on_bar(_bar(103.0))

        assert not any(signal.side == OrderSide.BUY for signal in signals)

    def test_short_entry_uses_negative_composite_path(self):
        strategy = _make_strategy(allow_short=True)
        _prime_history(strategy, tail=[100.0] * 5)
        strategy._sentiment[SYMBOL] = -0.20

        with patch.object(strategy, "_predict_prob_up", return_value=0.20):
            signals = strategy.on_bar(_bar(97.0))

        sells = [signal for signal in signals if signal.side == OrderSide.SELL]
        assert len(sells) == 1
        context = sells[0].signal_context
        assert context["entry_reason"] == "hybrid_short"
        assert context["hybrid_composite_score"] < -context["hybrid_short_threshold"]
        assert context["hybrid_breakout_state"] == "short_breakout"
        assert context["hybrid_breakout_component"] == -1.0

    def test_ensemble_disagreement_blocks_otherwise_valid_hybrid_long(self):
        strategy = _make_strategy(model_type="ensemble")
        _prime_history(strategy, tail=[100.0] * 5)
        strategy._sentiment[SYMBOL] = 0.25

        model = MagicMock()
        model.classes_ = [0, 1]
        model.primary_weight = 0.6
        model.secondary_weight = 0.4
        model.require_agreement = True
        model.predict_proba.return_value = [[0.34, 0.66]]
        model.component_predict_proba.return_value = {
            "gradient_boosting": [[0.30, 0.70]],
            "lightgbm": [[0.60, 0.40]],
        }
        strategy._model[SYMBOL] = model
        strategy._model_trained[SYMBOL] = True

        signals = strategy.on_bar(_bar(103.0))

        assert not any(signal.side == OrderSide.BUY for signal in signals)
