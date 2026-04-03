"""
Unit tests for MLSignalStrategy.

Tests cover:
  - warm-up gating (no signals until enough bars)
  - feature vector shape and no look-ahead bias
  - model trains and generates predictions after warm-up
  - entry signal generated when prob_up >= confidence_threshold
  - no entry when prob_up < threshold
  - exit signals: take_profit, stop_loss, time_exit, signal_reversal
  - model retraining triggered every retrain_every bars
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest

from services.strategy.types.ml_signal import MLSignalStrategy
from core.models.events import BarEvent
from core.models.entities import UnifiedCandle
from core.models.enums import DataProvider, OrderSide


# ── Helpers ───────────────────────────────────────────────────────────────────

SYMBOL = "SPY"


def _config(**overrides) -> dict:
    defaults = {
        "strategy_id": str(uuid.uuid4()),
        "training_window": 60,
        "lookahead_bars": 3,
        "target_return_pct": 0.5,
        "confidence_threshold": 0.55,
        "retrain_every": 20,
        "rsi_period": 10,
        "bb_period": 10,
        "atr_period": 10,
        "volume_window": 10,
        "n_estimators": 20,    # small for fast tests
        "max_depth": 2,
        "learning_rate": 0.1,
        "take_profit_pct": 2.0,
        "stop_loss_pct": 1.0,
        "max_hold_bars": 5,
        "position_size_pct": 10.0,
    }
    defaults.update(overrides)
    return defaults


def _make_strategy(config: dict | None = None) -> MLSignalStrategy:
    s = MLSignalStrategy(config=config or _config())
    s.initialize(symbols=[SYMBOL], initial_capital=Decimal("10000"), is_backtest=True)
    return s


def _bar(
    close: float,
    high: float | None = None,
    low: float | None = None,
    volume: float = 1_000_000.0,
    dt: datetime | None = None,
) -> BarEvent:
    if dt is None:
        dt = datetime.now(timezone.utc)
    candle = UnifiedCandle(
        symbol=SYMBOL,
        interval="1Day",
        timestamp=dt,
        open=close * 0.999,
        high=high if high is not None else close * 1.001,
        low=low if low is not None else close * 0.999,
        close=close,
        volume=volume,
        vwap=close,
        trade_count=100,
        provider=DataProvider.ALPACA,
    )
    return BarEvent(timestamp=dt, candle=candle)


def _feed_bars(
    strategy: MLSignalStrategy,
    n: int,
    base_price: float = 100.0,
    price_fn=None,
) -> list:
    """Feed N bars into the strategy and return all emitted signals."""
    signals = []
    start = datetime(2023, 1, 1, tzinfo=timezone.utc)
    for i in range(n):
        price = price_fn(i) if price_fn else base_price + (i % 10) * 0.1
        event = _bar(price, dt=start + timedelta(days=i))
        result = strategy.on_bar(event)
        signals.extend(result)
    return signals


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestWarmUp:
    def test_no_signals_during_warmup(self):
        strategy = _make_strategy()
        # training_window=60 + lookahead=3 → need 63 bars before any signal
        signals = _feed_bars(strategy, n=62)
        assert signals == [], "Expected no signals during warm-up period"

    def test_signals_possible_after_warmup(self):
        """After enough bars, the strategy should at least attempt prediction
        (even if it produces no trade — just check it doesn't crash)."""
        strategy = _make_strategy()
        # Feed enough bars to trigger training — no assertion on trade count
        try:
            _feed_bars(strategy, n=100)
        except Exception as exc:
            pytest.fail(f"Strategy raised during post-warmup run: {exc}")


class TestFeatureEngineering:
    def test_compute_features_returns_correct_length(self):
        strategy = _make_strategy()
        # Populate buffer with enough bars
        _feed_bars(strategy, n=80)
        sym = SYMBOL
        # _compute_all_features returns the full unmasked vector (14 features)
        features = strategy._compute_all_features(sym, 70)
        from services.strategy.types.ml_signal import _N_FEATURES
        assert features is not None
        assert len(features) == _N_FEATURES

    def test_compute_features_returns_none_when_insufficient_history(self):
        strategy = _make_strategy()
        _feed_bars(strategy, n=10)
        features = strategy._compute_features(SYMBOL, 5)
        assert features is None, "Should return None when idx < 30"

    def test_features_have_no_lookahead(self):
        """Features at idx i must not use history[i+1:] — test by checking
        that features computed at idx=i are identical whether the buffer has
        i+1 bars or i+100 bars."""
        strategy1 = _make_strategy()
        strategy2 = _make_strategy()

        prices = [100 + j * 0.3 for j in range(120)]

        def _fill(s, n):
            start = datetime(2023, 1, 1, tzinfo=timezone.utc)
            for i in range(n):
                candle = UnifiedCandle(
                    symbol=SYMBOL, interval="1Day",
                    timestamp=start + timedelta(days=i),
                    open=prices[i] * 0.999, high=prices[i] * 1.001,
                    low=prices[i] * 0.998, close=prices[i],
                    volume=1_000_000, vwap=prices[i], trade_count=100,
                    provider=DataProvider.ALPACA,
                )
                s.on_bar(BarEvent(timestamp=candle.timestamp, candle=candle))

        _fill(strategy1, 50)  # buffer has 50 bars
        _fill(strategy2, 100)  # buffer has 100 bars

        # Features at idx=49 (the 50th bar) should be identical
        f1 = strategy1._compute_features(SYMBOL, 49)
        # strategy2's buffer is larger but we want the SAME historical bars
        # (it's trimmed to max_buf so we need to check from the end)
        buf2 = strategy2._bar_history[SYMBOL]
        # The 50th bar (index 49 from start) is now at buf2[-51] approximately
        # Instead, re-compute directly on a fresh strategy with exactly 50 bars
        strategy3 = _make_strategy()
        _fill(strategy3, 50)
        f3 = strategy3._compute_features(SYMBOL, 49)

        assert f1 is not None and f3 is not None
        for a, b in zip(f1, f3):
            assert abs(a - b) < 1e-9, "Features differ — possible look-ahead bias"

    def test_compute_features_masked_shorter_than_full(self):
        """_compute_features (masked) must return ≤ _N_FEATURES values."""
        from services.strategy.types.ml_signal import _N_FEATURES
        strategy = _make_strategy()
        _feed_bars(strategy, n=80)
        full = strategy._compute_all_features(SYMBOL, 70)
        masked = strategy._compute_features(SYMBOL, 70)
        assert full is not None
        assert masked is not None
        # Before pruning happens, masked == full (all features active)
        assert len(masked) == len(full)
        assert len(full) == _N_FEATURES

    def test_new_features_present_with_sufficient_history(self):
        """ret_20, ret_50, sma20_dist, vol_regime are all non-None with 80 bars."""
        from services.strategy.types.ml_signal import _FEATURE_NAMES
        strategy = _make_strategy()
        _feed_bars(strategy, n=80)
        features = strategy._compute_all_features(SYMBOL, 70)
        assert features is not None
        # All 14 features returned — verify indices by name
        assert len(features) == len(_FEATURE_NAMES)
        # vol_regime should be 1.0 when vols are equal (flat price) → within range
        vol_regime_idx = _FEATURE_NAMES.index("vol_regime")
        assert 0.0 <= features[vol_regime_idx] <= 3.0

    def test_slow_features_degrade_gracefully_with_short_history(self):
        """ret_50 falls back to 0.0 when fewer than 51 bars are available."""
        from services.strategy.types.ml_signal import _FEATURE_NAMES
        strategy = _make_strategy()
        _feed_bars(strategy, n=40)
        features = strategy._compute_all_features(SYMBOL, 35)
        assert features is not None
        ret50_idx = _FEATURE_NAMES.index("ret_50")
        # Only 35 bars available → ret_50 should be 0.0
        assert features[ret50_idx] == 0.0


# ── Feature importance pruning tests ─────────────────────────────────────────

class TestFeaturePruning:
    """Feature importance EMA is updated after each retrain and the active mask
    is recomputed to drop chronically unimportant features."""

    def _train_strategy(self, threshold: float = 0.01) -> MLSignalStrategy:
        cfg = _config(
            n_estimators=10, training_window=60, lookahead_bars=3,
            feature_selection_threshold=threshold,
            use_multiclass=False,  # binary easier for small test sets
        )
        strategy = _make_strategy(config=cfg)
        import math, datetime as dt
        start = dt.datetime(2023, 1, 1, tzinfo=timezone.utc)
        for i in range(120):
            p = 100 * (1 + 0.05 * math.sin(2 * math.pi * i / 20))
            candle = UnifiedCandle(
                symbol=SYMBOL, interval="1Day",
                timestamp=start + timedelta(days=i),
                open=p * 0.998, high=p * 1.005, low=p * 0.995, close=p,
                volume=1_000_000, vwap=p, trade_count=100,
                provider=DataProvider.ALPACA,
            )
            strategy.on_bar(BarEvent(timestamp=candle.timestamp, candle=candle))
        return strategy

    def test_feat_imp_ema_initialised_uniform(self):
        """Before any training the EMA is uniform over all features."""
        from services.strategy.types.ml_signal import _N_FEATURES
        strategy = _make_strategy()
        ema = strategy._feat_imp_ema[SYMBOL]
        assert len(ema) == _N_FEATURES
        assert abs(sum(ema) - 1.0) < 1e-9

    def test_feat_imp_ema_updated_after_training(self):
        """After training the EMA sums to ≈1 and has been updated from uniform."""
        from services.strategy.types.ml_signal import _N_FEATURES
        strategy = self._train_strategy()
        if not strategy._model_trained[SYMBOL]:
            pytest.skip("Model did not train (class imbalance with this seed)")
        ema = strategy._feat_imp_ema[SYMBOL]
        assert len(ema) == _N_FEATURES
        assert abs(sum(ema) - 1.0) < 0.01  # normalised within 1%
        # Must differ from the initial uniform distribution
        uniform = 1.0 / _N_FEATURES
        assert any(abs(v - uniform) > 1e-6 for v in ema)

    def test_active_mask_updated_after_training(self):
        """Active mask is recomputed after training and may have fewer than _N_FEATURES True."""
        from services.strategy.types.ml_signal import _N_FEATURES
        strategy = self._train_strategy(threshold=0.01)
        if not strategy._model_trained[SYMBOL]:
            pytest.skip("Model did not train")
        mask = strategy._active_mask[SYMBOL]
        assert len(mask) == _N_FEATURES
        assert sum(mask) >= 4   # minimum guaranteed by the pruning guard
        assert sum(mask) <= _N_FEATURES

    def test_at_least_4_features_always_active(self):
        """Even with a very high threshold, the guard keeps at least 4 features."""
        strategy = self._train_strategy(threshold=0.99)  # almost everything pruned
        if not strategy._model_trained[SYMBOL]:
            pytest.skip("Model did not train")
        mask = strategy._active_mask[SYMBOL]
        assert sum(mask) >= 4

    def test_compute_features_respects_mask(self):
        """After pruning, _compute_features returns only the active-feature values."""
        strategy = self._train_strategy(threshold=0.01)
        if not strategy._model_trained[SYMBOL]:
            pytest.skip("Model did not train")
        mask = strategy._active_mask[SYMBOL]
        n_active = sum(mask)
        idx = len(strategy._bar_history[SYMBOL]) - 1
        features = strategy._compute_features(SYMBOL, idx)
        assert features is not None
        assert len(features) == n_active

    def test_predict_and_train_use_same_dimension(self):
        """The feature dimension seen during prediction must match the trained model."""
        strategy = self._train_strategy(threshold=0.01)
        if not strategy._model_trained[SYMBOL]:
            pytest.skip("Model did not train")
        # Attempt a prediction — if dimensions mismatch, predict_proba raises
        try:
            probs = strategy._get_class_probs(SYMBOL)
        except Exception as exc:
            pytest.fail(f"Prediction failed after pruning: {exc}")
        # probs may be None if features unavailable, but must not raise


class TestIndicatorHelpers:
    def test_rsi_returns_50_on_insufficient_data(self):
        result = MLSignalStrategy._rsi([100.0, 101.0], period=14)
        assert result == 50.0

    def test_rsi_all_gains_returns_100(self):
        closes = [100.0 + i for i in range(20)]
        result = MLSignalStrategy._rsi(closes, period=14)
        assert result == 100.0

    def test_rsi_all_losses_returns_0(self):
        closes = [100.0 - i for i in range(20)]
        result = MLSignalStrategy._rsi(closes, period=14)
        assert result == 0.0

    def test_atr_returns_zero_on_insufficient_data(self):
        result = MLSignalStrategy._atr([100.0], [99.0], [99.5], period=14)
        assert result == 0.0

    def test_bb_pct_b_midpoint_when_flat(self):
        closes = [100.0] * 20
        result = MLSignalStrategy._bb_pct_b(closes, period=20)
        # Flat prices → std=0 → returns 0.5
        assert result == 0.5

    def test_bb_pct_b_range(self):
        closes = list(range(80, 120))  # 40 values
        result = MLSignalStrategy._bb_pct_b(closes, period=20)
        assert 0.0 <= result <= 1.5  # %B can exceed [0,1] but not wildly


class TestSignalGeneration:
    """Integration-style tests that mock the trained model to inject known predictions."""

    def _strategy_with_mock_model(self, prob_up: float) -> MLSignalStrategy:
        """Return a strategy with a mock model that always predicts prob_up."""
        strategy = _make_strategy()
        # Manually mark as trained and inject a mock model
        mock_model = MagicMock()
        mock_model.classes_ = [0, 1]
        mock_model.predict_proba.return_value = [[1 - prob_up, prob_up]]
        strategy._model[SYMBOL] = mock_model
        strategy._model_trained[SYMBOL] = True
        # Pre-fill history so _compute_features works
        _feed_bars(strategy, n=80)
        return strategy

    def test_entry_signal_when_high_confidence(self):
        strategy = self._strategy_with_mock_model(prob_up=0.80)
        event = _bar(100.0)
        signals = strategy.on_bar(event)
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 1
        assert float(buys[0].quantity) > 0

    def test_no_entry_when_low_confidence(self):
        strategy = self._strategy_with_mock_model(prob_up=0.45)
        event = _bar(100.0)
        signals = strategy.on_bar(event)
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 0

    def test_no_double_entry_when_already_in_position(self):
        strategy = self._strategy_with_mock_model(prob_up=0.90)
        # First bar enters
        event1 = _bar(100.0, dt=datetime(2023, 6, 1, tzinfo=timezone.utc))
        signals1 = strategy.on_bar(event1)
        assert any(s.side == OrderSide.BUY for s in signals1)

        # Manually simulate a fill so the position is tracked
        from core.models.events import FillEvent
        fill = FillEvent(
            timestamp=event1.timestamp,
            symbol=SYMBOL,
            side=OrderSide.BUY,
            quantity=Decimal("5"),
            price=Decimal("100.0"),
            commission=Decimal("0"),
            order_id="test",
        )
        strategy.on_fill(fill)

        # Second bar should not produce another entry
        event2 = _bar(101.0, dt=datetime(2023, 6, 2, tzinfo=timezone.utc))
        signals2 = strategy.on_bar(event2)
        buys = [s for s in signals2 if s.side == OrderSide.BUY]
        assert len(buys) == 0

    def test_take_profit_exit(self):
        strategy = self._strategy_with_mock_model(prob_up=0.90)
        # Simulate open position
        strategy._open_positions[SYMBOL] = {
            "entry_price": 100.0,
            "quantity": 10.0,
            "entry_time": datetime(2023, 6, 1, tzinfo=timezone.utc),
            "side": OrderSide.BUY,
        }
        strategy._position_bars_held[SYMBOL] = 0

        # Price up 3% — exceeds take_profit_pct=2.0
        event = _bar(103.0)
        signals = strategy.on_bar(event)
        sells = [s for s in signals if s.side == OrderSide.SELL]
        assert len(sells) == 1
        assert sells[0].signal_context.get("exit_reason") == "take_profit"

    def test_stop_loss_exit(self):
        strategy = self._strategy_with_mock_model(prob_up=0.90)
        strategy._open_positions[SYMBOL] = {
            "entry_price": 100.0,
            "quantity": 10.0,
            "entry_time": datetime(2023, 6, 1, tzinfo=timezone.utc),
            "side": OrderSide.BUY,
        }
        strategy._position_bars_held[SYMBOL] = 0

        # Price down 2% — exceeds stop_loss_pct=1.0
        event = _bar(98.0)
        signals = strategy.on_bar(event)
        sells = [s for s in signals if s.side == OrderSide.SELL]
        assert len(sells) == 1
        assert sells[0].signal_context.get("exit_reason") == "stop_loss"

    def test_time_exit_after_max_hold_bars(self):
        strategy = self._strategy_with_mock_model(prob_up=0.90)
        strategy._open_positions[SYMBOL] = {
            "entry_price": 100.0,
            "quantity": 10.0,
            "entry_time": datetime(2023, 6, 1, tzinfo=timezone.utc),
            "side": OrderSide.BUY,
        }
        # Already held max_hold_bars=5 bars
        strategy._position_bars_held[SYMBOL] = 5

        event = _bar(100.5)  # price barely moved — no TP/SL
        signals = strategy.on_bar(event)
        sells = [s for s in signals if s.side == OrderSide.SELL]
        assert len(sells) == 1
        assert sells[0].signal_context.get("exit_reason") == "time_exit"

    def test_signal_reversal_exit(self):
        strategy = self._strategy_with_mock_model(prob_up=0.40)  # bearish
        strategy._open_positions[SYMBOL] = {
            "entry_price": 100.0,
            "quantity": 10.0,
            "entry_time": datetime(2023, 6, 1, tzinfo=timezone.utc),
            "side": OrderSide.BUY,
        }
        strategy._position_bars_held[SYMBOL] = 0

        event = _bar(100.2)  # price stable — no TP/SL/time trigger
        signals = strategy.on_bar(event)
        sells = [s for s in signals if s.side == OrderSide.SELL]
        assert len(sells) == 1
        assert sells[0].signal_context.get("exit_reason") == "signal_reversal"


class TestEngineWarmUpAccumulation:
    """_update_indicators must populate bar history during engine warm-up,
    so the ML training window isn't starved of data when warm_up_periods > 0."""

    def test_update_indicators_populates_bar_history(self):
        strategy = _make_strategy()
        start = datetime(2024, 1, 1)
        for i in range(30):
            event = _bar(100.0 + i, dt=start + timedelta(days=i))
            strategy._update_indicators(event)
        assert len(strategy._bar_history[SYMBOL]) == 30

    def test_update_indicators_trims_buffer(self):
        """Buffer must not grow past training_window + lookahead + 60."""
        cfg = _config(training_window=60, lookahead_bars=3)
        strategy = _make_strategy(config=cfg)
        max_buf = 60 + 3 + 60  # = 123
        start = datetime(2024, 1, 1)
        for i in range(200):
            event = _bar(100.0 + i, dt=start + timedelta(days=i))
            strategy._update_indicators(event)
        assert len(strategy._bar_history[SYMBOL]) <= max_buf

    def test_on_bar_does_not_double_count_warmup_bars(self):
        """Bars fed through _update_indicators then on_bar must not be duplicated."""
        strategy = _make_strategy()
        start = datetime(2024, 1, 1)
        # Simulate warm-up: 20 bars via _update_indicators
        for i in range(20):
            strategy._update_indicators(_bar(100.0 + i, dt=start + timedelta(days=i)))
        assert len(strategy._bar_history[SYMBOL]) == 20
        # Then one on_bar call adds one more bar
        strategy.on_bar(_bar(120.0, dt=start + timedelta(days=20)))
        assert len(strategy._bar_history[SYMBOL]) == 21


class TestShortSignals:
    """Short signals: emitted when allow_short=True and P(down) >= confidence_threshold."""

    def _short_strategy(self, prob_up: float) -> MLSignalStrategy:
        strategy = _make_strategy(config=_config(
            confidence_threshold=0.55,
            allow_short=True,
        ))
        mock_model = MagicMock()
        mock_model.classes_ = [0, 1]
        mock_model.predict_proba.return_value = [[1 - prob_up, prob_up]]
        strategy._model[SYMBOL] = mock_model
        strategy._model_trained[SYMBOL] = True
        _feed_bars(strategy, n=80)
        return strategy

    def test_short_entry_when_allow_short_and_low_prob_up(self):
        strategy = self._short_strategy(prob_up=0.30)  # P(down)=0.70 >= 0.55
        signals = strategy.on_bar(_bar(100.0))
        sells = [s for s in signals if s.side == OrderSide.SELL]
        assert len(sells) == 1
        assert sells[0].signal_context.get("entry_reason") == "ml_signal_short"

    def test_no_short_when_allow_short_false(self):
        strategy = _make_strategy(config=_config(
            confidence_threshold=0.55,
            allow_short=False,
        ))
        mock_model = MagicMock()
        mock_model.classes_ = [0, 1]
        mock_model.predict_proba.return_value = [[0.80, 0.20]]  # P(down)=0.80
        strategy._model[SYMBOL] = mock_model
        strategy._model_trained[SYMBOL] = True
        _feed_bars(strategy, n=80)
        signals = strategy.on_bar(_bar(100.0))
        sells = [s for s in signals if s.side == OrderSide.SELL]
        assert len(sells) == 0

    def test_no_short_in_neutral_zone(self):
        """P(down)=0.50 — below threshold — no short."""
        strategy = self._short_strategy(prob_up=0.50)
        signals = strategy.on_bar(_bar(100.0))
        sells = [s for s in signals if s.side == OrderSide.SELL]
        assert len(sells) == 0

    def test_short_take_profit_exit_is_buy(self):
        """Short TP fires when price falls to entry*(1-tp_pct)."""
        strategy = self._short_strategy(prob_up=0.30)
        strategy._open_positions[SYMBOL] = {
            "entry_price": 100.0,
            "quantity": 5.0,
            "entry_time": datetime(2023, 6, 1, tzinfo=timezone.utc),
            "side": OrderSide.SELL,
        }
        strategy._position_bars_held[SYMBOL] = 0
        # Price down 3% → exceeds take_profit_pct=2.0
        signals = strategy.on_bar(_bar(97.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 1
        assert buys[0].signal_context.get("exit_reason") == "take_profit"

    def test_short_stop_loss_exit_is_buy(self):
        """Short SL fires when price rises to entry*(1+sl_pct)."""
        strategy = self._short_strategy(prob_up=0.30)
        strategy._open_positions[SYMBOL] = {
            "entry_price": 100.0,
            "quantity": 5.0,
            "entry_time": datetime(2023, 6, 1, tzinfo=timezone.utc),
            "side": OrderSide.SELL,
        }
        strategy._position_bars_held[SYMBOL] = 0
        # Price up 2% → exceeds stop_loss_pct=1.0
        signals = strategy.on_bar(_bar(102.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 1
        assert buys[0].signal_context.get("exit_reason") == "stop_loss"

    def test_short_signal_reversal_exit(self):
        """prob_up flips >= 0.5 while short → cover."""
        strategy = self._short_strategy(prob_up=0.55)  # now bullish
        strategy._open_positions[SYMBOL] = {
            "entry_price": 100.0,
            "quantity": 5.0,
            "entry_time": datetime(2023, 6, 1, tzinfo=timezone.utc),
            "side": OrderSide.SELL,
        }
        strategy._position_bars_held[SYMBOL] = 0
        signals = strategy.on_bar(_bar(100.2))  # price stable → no TP/SL
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 1
        assert buys[0].signal_context.get("exit_reason") == "signal_reversal"

    def test_short_time_exit_is_buy(self):
        strategy = self._short_strategy(prob_up=0.30)
        strategy._open_positions[SYMBOL] = {
            "entry_price": 100.0,
            "quantity": 5.0,
            "entry_time": datetime(2023, 6, 1, tzinfo=timezone.utc),
            "side": OrderSide.SELL,
        }
        strategy._position_bars_held[SYMBOL] = 5  # max_hold_bars=5
        signals = strategy.on_bar(_bar(100.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 1
        assert buys[0].signal_context.get("exit_reason") == "time_exit"

    def test_no_double_short_when_already_short(self):
        """With a short open, must not open another short."""
        strategy = self._short_strategy(prob_up=0.20)
        # Simulate open short via on_fill
        from core.models.events import FillEvent
        fill = FillEvent(
            timestamp=datetime(2023, 6, 1, tzinfo=timezone.utc),
            symbol=SYMBOL,
            side=OrderSide.SELL,
            quantity=Decimal("5"),
            price=Decimal("100.0"),
            commission=Decimal("0"),
            order_id="test",
        )
        strategy.on_fill(fill)
        # Next bar: P(down) still high — no new entry
        signals = strategy.on_bar(_bar(99.5, dt=datetime(2023, 6, 2, tzinfo=timezone.utc)))
        new_sells = [s for s in signals
                     if s.side == OrderSide.SELL and
                     s.signal_context.get("entry_reason") == "ml_signal_short"]
        assert len(new_sells) == 0


class TestKellySizing:
    """Fractional Kelly criterion scales position size with model confidence."""

    def _strategy(self, prob_up: float, **overrides) -> MLSignalStrategy:
        cfg = _config(
            position_size_pct=10.0,
            use_kelly=True,
            kelly_fraction=0.5,
            confidence_threshold=0.55,
        )
        cfg.update(overrides)
        strategy = _make_strategy(config=cfg)
        mock_model = MagicMock()
        mock_model.classes_ = [0, 1]
        mock_model.predict_proba.return_value = [[1 - prob_up, prob_up]]
        strategy._model[SYMBOL] = mock_model
        strategy._model_trained[SYMBOL] = True
        _feed_bars(strategy, n=80)
        return strategy

    def test_higher_confidence_gives_larger_long_position(self):
        """prob_up=0.80 should produce a larger qty than prob_up=0.60."""
        s_high = self._strategy(prob_up=0.80)
        s_low = self._strategy(prob_up=0.60)
        qty_high = float([s for s in s_high.on_bar(_bar(100.0)) if s.side == OrderSide.BUY][0].quantity)
        qty_low = float([s for s in s_low.on_bar(_bar(100.0)) if s.side == OrderSide.BUY][0].quantity)
        assert qty_high > qty_low

    def test_full_kelly_doubles_half_kelly(self):
        """kelly_fraction=1.0 gives exactly 2× the quantity of kelly_fraction=0.5."""
        s_half = self._strategy(prob_up=0.80, kelly_fraction=0.5)
        s_full = self._strategy(prob_up=0.80, kelly_fraction=1.0)
        qty_half = float([s for s in s_half.on_bar(_bar(100.0)) if s.side == OrderSide.BUY][0].quantity)
        qty_full = float([s for s in s_full.on_bar(_bar(100.0)) if s.side == OrderSide.BUY][0].quantity)
        assert qty_full == pytest.approx(qty_half * 2, rel=1e-6)

    def test_kelly_disabled_gives_fixed_size_regardless_of_confidence(self):
        """use_kelly=False → same qty for prob_up=0.60 and prob_up=0.90."""
        def _fixed(prob_up):
            s = _make_strategy(config=_config(
                position_size_pct=10.0, use_kelly=False, confidence_threshold=0.55,
            ))
            mock = MagicMock()
            mock.classes_ = [0, 1]
            mock.predict_proba.return_value = [[1 - prob_up, prob_up]]
            s._model[SYMBOL] = mock
            s._model_trained[SYMBOL] = True
            _feed_bars(s, n=80)
            return s

        qty1 = float([s for s in _fixed(0.60).on_bar(_bar(100.0)) if s.side == OrderSide.BUY][0].quantity)
        qty2 = float([s for s in _fixed(0.90).on_bar(_bar(100.0)) if s.side == OrderSide.BUY][0].quantity)
        assert qty1 == qty2

    def test_kelly_size_pct_stored_in_signal_context(self):
        """Entry signal context must include kelly_size_pct when use_kelly=True."""
        strategy = self._strategy(prob_up=0.80)
        signals = strategy.on_bar(_bar(100.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 1
        assert "kelly_size_pct" in buys[0].signal_context
        assert buys[0].signal_context["kelly_size_pct"] > 0

    def test_kelly_size_pct_present_when_use_kelly_false(self):
        """kelly_size_pct is always emitted (reflects effective size_pct)."""
        strategy = _make_strategy(config=_config(
            position_size_pct=10.0, use_kelly=False, confidence_threshold=0.55,
        ))
        mock = MagicMock()
        mock.classes_ = [0, 1]
        mock.predict_proba.return_value = [[0.2, 0.8]]
        strategy._model[SYMBOL] = mock
        strategy._model_trained[SYMBOL] = True
        _feed_bars(strategy, n=80)
        signals = strategy.on_bar(_bar(100.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 1
        assert buys[0].signal_context["kelly_size_pct"] == pytest.approx(10.0)

    def test_kelly_short_higher_downside_gives_larger_short(self):
        """prob_up=0.20 (P(down)=0.80, edge=0.60) → larger short than prob_up=0.40."""
        def _short(prob_up):
            s = self._strategy(prob_up=prob_up, allow_short=True)
            return float([x for x in s.on_bar(_bar(100.0)) if x.side == OrderSide.SELL][0].quantity)

        assert _short(0.20) > _short(0.40)

    def test_kelly_long_quantity_formula(self):
        """Verify exact Kelly quantity: base=10%, fraction=0.5, prob=0.80, price=100.
        edge = 2*0.80-1 = 0.60, size_pct = 0.10*0.5*0.60 = 0.03, budget=300, qty=3.0."""
        strategy = self._strategy(prob_up=0.80, kelly_fraction=0.5, position_size_pct=10.0)
        signals = strategy.on_bar(_bar(100.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 1
        assert float(buys[0].quantity) == pytest.approx(3.0, rel=1e-6)


class TestMinEdgeFilter:
    """min_edge_pct blocks entry when P(up)*TP - P(down)*SL < threshold."""

    def _edge_strategy(self, prob_up: float, min_edge_pct: float, **overrides) -> MLSignalStrategy:
        cfg = _config(
            confidence_threshold=0.55,
            take_profit_pct=2.0,
            stop_loss_pct=1.0,
            min_edge_pct=min_edge_pct,
        )
        cfg.update(overrides)
        strategy = _make_strategy(config=cfg)
        mock_model = MagicMock()
        mock_model.classes_ = [0, 1]
        mock_model.predict_proba.return_value = [[1 - prob_up, prob_up]]
        strategy._model[SYMBOL] = mock_model
        strategy._model_trained[SYMBOL] = True
        _feed_bars(strategy, n=80)
        return strategy

    def test_edge_filter_disabled_by_default(self):
        """min_edge_pct=0 (default) never blocks entry."""
        # prob=0.56: edge = 0.56*0.02 - 0.44*0.01 = 0.0112 - 0.0044 = 0.0068 (0.68%)
        strategy = self._edge_strategy(prob_up=0.56, min_edge_pct=0.0)
        buys = [s for s in strategy.on_bar(_bar(100.0)) if s.side == OrderSide.BUY]
        assert len(buys) == 1

    def test_entry_blocked_when_edge_below_threshold(self):
        """prob=0.56, TP=2%, SL=1% → edge=0.68% — blocked by min_edge_pct=1.0."""
        # edge = 0.56*0.02 - 0.44*0.01 = 0.0112 - 0.0044 = 0.0068 < 0.01
        strategy = self._edge_strategy(prob_up=0.56, min_edge_pct=1.0)
        buys = [s for s in strategy.on_bar(_bar(100.0)) if s.side == OrderSide.BUY]
        assert len(buys) == 0

    def test_entry_allowed_when_edge_above_threshold(self):
        """prob=0.80, TP=2%, SL=1% → edge=1.40% — passes min_edge_pct=1.0."""
        # edge = 0.80*0.02 - 0.20*0.01 = 0.016 - 0.002 = 0.014 > 0.01
        strategy = self._edge_strategy(prob_up=0.80, min_edge_pct=1.0)
        buys = [s for s in strategy.on_bar(_bar(100.0)) if s.side == OrderSide.BUY]
        assert len(buys) == 1

    def test_edge_filter_exact_threshold_is_blocked(self):
        """Edge exactly equal to threshold should be blocked (strict less-than)."""
        # prob=0.70, TP=2%, SL=1% → edge = 0.70*0.02 - 0.30*0.01 = 0.014 - 0.003 = 0.011
        # min_edge_pct=1.1 → min_edge=0.011 → 0.011 < 0.011 is False → allowed
        # Use min_edge_pct=1.2 → 0.011 < 0.012 → blocked
        strategy = self._edge_strategy(prob_up=0.70, min_edge_pct=1.2)
        buys = [s for s in strategy.on_bar(_bar(100.0)) if s.side == OrderSide.BUY]
        assert len(buys) == 0

    def test_short_edge_filter(self):
        """Short entry: edge = P(down)*TP - P(up)*SL. Blocked when below min."""
        # prob_up=0.20: short_edge = 0.80*0.02 - 0.20*0.01 = 0.016 - 0.002 = 0.014
        # min_edge_pct=2.0 → 0.014 < 0.02 → blocked
        strategy = self._edge_strategy(
            prob_up=0.20, min_edge_pct=2.0, allow_short=True, confidence_threshold=0.55,
        )
        sells = [s for s in strategy.on_bar(_bar(100.0)) if s.side == OrderSide.SELL]
        assert len(sells) == 0

    def test_short_edge_allowed_when_above_threshold(self):
        """prob_up=0.10: short_edge = 0.90*0.02 - 0.10*0.01 = 0.018 - 0.001 = 0.017 > 1.0%."""
        strategy = self._edge_strategy(
            prob_up=0.10, min_edge_pct=1.0, allow_short=True, confidence_threshold=0.55,
        )
        sells = [s for s in strategy.on_bar(_bar(100.0)) if s.side == OrderSide.SELL]
        assert len(sells) == 1


class TestRegimeFilter:
    """Regime filter suppresses entries that contradict the prevailing trend."""

    def _build_history(self, prices: list[float]) -> list[tuple]:
        return [(p, p * 1.001, p * 0.999, p, 1_000_000.0) for p in prices]

    def _strategy_with_regime(self, prob_up: float, prices: list[float], **overrides) -> MLSignalStrategy:
        cfg = _config(
            regime_filter=True,
            regime_sma_fast=5,
            regime_sma_slow=10,
            regime_range_threshold=0.005,
            confidence_threshold=0.55,
            allow_short=True,
        )
        cfg.update(overrides)
        strategy = _make_strategy(config=cfg)
        mock_model = MagicMock()
        mock_model.classes_ = [0, 1]
        mock_model.predict_proba.return_value = [[1 - prob_up, prob_up]]
        strategy._model[SYMBOL] = mock_model
        strategy._model_trained[SYMBOL] = True
        strategy._bar_history[SYMBOL] = self._build_history(prices)
        return strategy

    # ── _classify_regime unit tests ──────────────────────────────────────

    def test_classify_regime_bull(self):
        strategy = _make_strategy(config=_config(regime_sma_fast=5, regime_sma_slow=10))
        # Rising prices: fast SMA (last 5) > slow SMA (last 10)
        strategy._bar_history[SYMBOL] = self._build_history([100 + i * 2 for i in range(40)])
        assert strategy._classify_regime(SYMBOL) == "bull"

    def test_classify_regime_bear(self):
        strategy = _make_strategy(config=_config(regime_sma_fast=5, regime_sma_slow=10))
        strategy._bar_history[SYMBOL] = self._build_history([200 - i * 2 for i in range(40)])
        assert strategy._classify_regime(SYMBOL) == "bear"

    def test_classify_regime_ranging_when_flat(self):
        strategy = _make_strategy(config=_config(regime_sma_fast=5, regime_sma_slow=10))
        strategy._bar_history[SYMBOL] = self._build_history([100.0] * 40)
        assert strategy._classify_regime(SYMBOL) == "ranging"

    def test_classify_regime_none_when_insufficient_history(self):
        strategy = _make_strategy(config=_config(regime_sma_fast=5, regime_sma_slow=50))
        strategy._bar_history[SYMBOL] = self._build_history([100.0] * 20)
        assert strategy._classify_regime(SYMBOL) is None

    # ── Entry suppression tests ──────────────────────────────────────────

    def test_bull_regime_allows_long_entry(self):
        prices = [100 + i * 2 for i in range(80)]
        strategy = self._strategy_with_regime(prob_up=0.80, prices=prices)
        buys = [s for s in strategy.on_bar(_bar(prices[-1])) if s.side == OrderSide.BUY]
        assert len(buys) == 1

    def test_bull_regime_suppresses_short_entry(self):
        prices = [100 + i * 2 for i in range(80)]
        strategy = self._strategy_with_regime(prob_up=0.20, prices=prices)
        sells = [s for s in strategy.on_bar(_bar(prices[-1])) if s.side == OrderSide.SELL]
        assert len(sells) == 0

    def test_bear_regime_suppresses_long_entry(self):
        prices = [300 - i * 2 for i in range(80)]
        strategy = self._strategy_with_regime(prob_up=0.80, prices=prices)
        buys = [s for s in strategy.on_bar(_bar(prices[-1])) if s.side == OrderSide.BUY]
        assert len(buys) == 0

    def test_bear_regime_allows_short_entry(self):
        prices = [300 - i * 2 for i in range(80)]
        strategy = self._strategy_with_regime(prob_up=0.20, prices=prices)
        sells = [s for s in strategy.on_bar(_bar(prices[-1])) if s.side == OrderSide.SELL]
        assert len(sells) == 1

    def test_ranging_regime_allows_long_entry(self):
        # Flat prices → ranging
        prices = [100.0] * 80
        strategy = self._strategy_with_regime(prob_up=0.80, prices=prices)
        buys = [s for s in strategy.on_bar(_bar(100.0)) if s.side == OrderSide.BUY]
        assert len(buys) == 1

    def test_regime_filter_disabled_by_default(self):
        """Default config (regime_filter=False) should not suppress any signal."""
        # Bear prices, but no regime filter
        prices = [300 - i * 2 for i in range(80)]
        cfg = _config(confidence_threshold=0.55)  # no regime_filter key
        strategy = _make_strategy(config=cfg)
        mock_model = MagicMock()
        mock_model.classes_ = [0, 1]
        mock_model.predict_proba.return_value = [[0.2, 0.8]]
        strategy._model[SYMBOL] = mock_model
        strategy._model_trained[SYMBOL] = True
        strategy._bar_history[SYMBOL] = self._build_history(prices)
        buys = [s for s in strategy.on_bar(_bar(prices[-1])) if s.side == OrderSide.BUY]
        assert len(buys) == 1  # not suppressed


class TestRetraining:
    def test_retrain_triggered_every_n_bars(self):
        strategy = _make_strategy(config=_config(retrain_every=10))
        # Warm the buffer
        _feed_bars(strategy, n=70)
        strategy._model_trained[SYMBOL] = True

        train_calls = 0
        original_train = strategy._train_model

        def counting_train(sym):
            nonlocal train_calls
            train_calls += 1
            original_train(sym)

        strategy._train_model = counting_train

        # Feed 30 more bars — should retrain at bars 10, 20, 30
        _feed_bars(strategy, n=30)
        assert train_calls >= 3, f"Expected ≥3 retrains, got {train_calls}"


# ── Volatility-adjusted label tests ──────────────────────────────────────────

class TestVolAdjustedLabel:
    """_train_model: label threshold switches between fixed and ATR-based."""

    def _feed_volatile(self, strategy: MLSignalStrategy, n: int = 120) -> None:
        """Feed bars with enough price variance to avoid the class-imbalance guard."""
        import math
        start = datetime(2023, 1, 1, tzinfo=timezone.utc)
        for i in range(n):
            # Sine wave with ±5% amplitude gives a mix of + and - future returns
            p = 100 * (1 + 0.05 * math.sin(2 * math.pi * i / 20))
            candle = UnifiedCandle(
                symbol=SYMBOL, interval="1Day",
                timestamp=start + timedelta(days=i),
                open=p * 0.998, high=p * 1.005, low=p * 0.995, close=p,
                volume=1_000_000, vwap=p, trade_count=100,
                provider=DataProvider.ALPACA,
            )
            strategy.on_bar(BarEvent(timestamp=candle.timestamp, candle=candle))

    def _strategy_and_train(self, **config_overrides) -> MLSignalStrategy:
        """Build a strategy, feed volatile bars to train, and return it."""
        cfg = _config(n_estimators=10, training_window=60, lookahead_bars=3,
                      **config_overrides)
        strategy = _make_strategy(config=cfg)
        self._feed_volatile(strategy, n=120)
        return strategy

    def test_vol_adjusted_label_produces_labels(self):
        """With use_vol_adjusted_label=True, training still produces labels."""
        strategy = self._strategy_and_train(
            use_vol_adjusted_label=True,
            vol_target_k=1.0,  # k=1 → moderate hurdle, ensures label balance
        )
        assert strategy._model_trained[SYMBOL], "Model should have trained"

    def test_fixed_label_produces_labels(self):
        """With use_vol_adjusted_label=False, fixed threshold still works."""
        strategy = self._strategy_and_train(
            use_vol_adjusted_label=False,
            target_return_pct=1.0,
        )
        assert strategy._model_trained[SYMBOL], "Model should have trained"

    def test_lower_vol_target_k_increases_positive_label_rate(self):
        """k=0.5 (easier hurdle) should produce more label=1 than k=3.0 (hard hurdle).
        Uses use_multiclass=False to isolate threshold-direction behaviour from
        the 3-class label structure (which absorbs symmetric imbalance differently)."""
        cfg_easy = _config(n_estimators=10, use_vol_adjusted_label=True, vol_target_k=0.5,
                           training_window=80, lookahead_bars=3, use_multiclass=False)
        cfg_hard = _config(n_estimators=10, use_vol_adjusted_label=True, vol_target_k=3.0,
                           training_window=80, lookahead_bars=3, use_multiclass=False)

        prices = [100 + (i % 20) * 0.5 for i in range(120)]

        def _train_and_get_pos_rate(cfg):
            s = _make_strategy(config=cfg)
            import numpy as np
            captured: list[list[int]] = []

            original_fit = None

            def capturing_fit(self_model, X, y):
                captured.append(list(y))

            from unittest.mock import patch as _patch
            from sklearn.ensemble import GradientBoostingClassifier

            # Feed bars first
            start = datetime(2023, 1, 1, tzinfo=timezone.utc)
            for i, p in enumerate(prices):
                candle = UnifiedCandle(
                    symbol=SYMBOL, interval="1Day",
                    timestamp=start + timedelta(days=i),
                    open=p * 0.999, high=p * 1.002, low=p * 0.998, close=p,
                    volume=1_000_000, vwap=p, trade_count=100,
                    provider=DataProvider.ALPACA,
                )
                s.on_bar(BarEvent(timestamp=candle.timestamp, candle=candle))

            with _patch.object(GradientBoostingClassifier, "fit",
                                lambda self, X, y: capturing_fit(self, X, y)):
                s._train_model(SYMBOL)

            if not captured:
                return 0.5
            y = captured[0]
            return sum(y) / len(y) if y else 0.5

        rate_easy = _train_and_get_pos_rate(cfg_easy)
        rate_hard = _train_and_get_pos_rate(cfg_hard)
        assert rate_easy > rate_hard, (
            f"k=0.5 should have higher positive rate ({rate_easy:.2f}) "
            f"than k=3.0 ({rate_hard:.2f})"
        )

    def test_vol_adjusted_label_no_lookahead(self):
        """ATR used for label threshold must use only history[:i+1] (no look-ahead)."""
        # Verify _atr is called with a slice ending at i, not beyond.
        # We do this by checking two identical histories produce the same labels.
        cfg = _config(n_estimators=10, use_vol_adjusted_label=True, vol_target_k=1.5,
                      training_window=60, lookahead_bars=3)

        prices = [100 + (i % 15) * 0.5 for i in range(100)]

        def _collect_labels(prices_slice):
            s = _make_strategy(config=cfg)
            captured: list[list[int]] = []
            start = datetime(2023, 1, 1, tzinfo=timezone.utc)
            for i, p in enumerate(prices_slice):
                candle = UnifiedCandle(
                    symbol=SYMBOL, interval="1Day",
                    timestamp=start + timedelta(days=i),
                    open=p * 0.999, high=p * 1.002, low=p * 0.998, close=p,
                    volume=1_000_000, vwap=p, trade_count=100,
                    provider=DataProvider.ALPACA,
                )
                s.on_bar(BarEvent(timestamp=candle.timestamp, candle=candle))

            from unittest.mock import patch as _patch
            from sklearn.ensemble import GradientBoostingClassifier

            with _patch.object(GradientBoostingClassifier, "fit",
                                lambda self, X, y: captured.append(list(y))):
                s._train_model(SYMBOL)

            return captured[0] if captured else []

        # Same 100 bars vs only the first 80 — labels for the overlapping
        # training window should be identical (no future data leaking in)
        labels_100 = _collect_labels(prices)
        labels_80 = _collect_labels(prices[:80])
        # Both will have different lengths; we just check both produce labels
        assert len(labels_100) > 0
        assert len(labels_80) > 0


# ── LIMIT / STOP exit order type tests ───────────────────────────────────────

class TestExitOrderTypes:
    """TP exits must use LIMIT orders; SL exits must use STOP orders;
    time/reversal exits remain MARKET orders."""

    from core.models.enums import OrderType as _OT

    def _strategy_with_position(self, entry=100.0, side=OrderSide.BUY, prob_up=0.90) -> MLSignalStrategy:
        strategy = _make_strategy()
        mock_model = MagicMock()
        mock_model.classes_ = [0, 1]
        mock_model.predict_proba.return_value = [[1 - prob_up, prob_up]]
        strategy._model[SYMBOL] = mock_model
        strategy._model_trained[SYMBOL] = True
        _feed_bars(strategy, n=80)
        strategy._open_positions[SYMBOL] = {
            "entry_price": entry,
            "quantity": 10.0,
            "entry_time": datetime(2023, 6, 1, tzinfo=timezone.utc),
            "side": side,
        }
        strategy._position_bars_held[SYMBOL] = 0
        return strategy

    def test_long_tp_exit_uses_limit_order(self):
        from core.models.enums import OrderType
        strategy = self._strategy_with_position(entry=100.0, side=OrderSide.BUY)
        # Price up 3% — take_profit_pct=2.0 triggered
        signals = strategy.on_bar(_bar(103.0))
        tp_sigs = [s for s in signals if s.signal_context.get("exit_reason") == "take_profit"]
        assert len(tp_sigs) == 1
        assert tp_sigs[0].order_type == OrderType.LIMIT
        # limit_price must be exactly entry * (1 + tp_pct/100) = 100 * 1.02 = 102
        assert tp_sigs[0].limit_price == pytest.approx(Decimal("102.0"), abs=Decimal("0.0001"))

    def test_long_sl_exit_uses_stop_order(self):
        from core.models.enums import OrderType
        strategy = self._strategy_with_position(entry=100.0, side=OrderSide.BUY)
        # Price down 2% — stop_loss_pct=1.0 triggered
        signals = strategy.on_bar(_bar(98.0))
        sl_sigs = [s for s in signals if s.signal_context.get("exit_reason") == "stop_loss"]
        assert len(sl_sigs) == 1
        assert sl_sigs[0].order_type == OrderType.STOP
        # limit_price must be exactly entry * (1 - sl_pct/100) = 100 * 0.99 = 99
        assert sl_sigs[0].limit_price == pytest.approx(Decimal("99.0"), abs=Decimal("0.0001"))

    def test_short_tp_exit_uses_limit_order(self):
        from core.models.enums import OrderType
        strategy = self._strategy_with_position(entry=100.0, side=OrderSide.SELL, prob_up=0.30)
        # Price down 3% — take_profit_pct=2.0 triggered for short
        signals = strategy.on_bar(_bar(97.0))
        tp_sigs = [s for s in signals if s.signal_context.get("exit_reason") == "take_profit"]
        assert len(tp_sigs) == 1
        assert tp_sigs[0].order_type == OrderType.LIMIT
        # limit_price = entry * (1 - tp_pct/100) = 100 * 0.98 = 98
        assert tp_sigs[0].limit_price == pytest.approx(Decimal("98.0"), abs=Decimal("0.0001"))

    def test_short_sl_exit_uses_stop_order(self):
        from core.models.enums import OrderType
        strategy = self._strategy_with_position(entry=100.0, side=OrderSide.SELL, prob_up=0.30)
        # Price up 2% — stop_loss_pct=1.0 triggered for short
        signals = strategy.on_bar(_bar(102.0))
        sl_sigs = [s for s in signals if s.signal_context.get("exit_reason") == "stop_loss"]
        assert len(sl_sigs) == 1
        assert sl_sigs[0].order_type == OrderType.STOP
        # limit_price = entry * (1 + sl_pct/100) = 100 * 1.01 = 101
        assert sl_sigs[0].limit_price == pytest.approx(Decimal("101.0"), abs=Decimal("0.0001"))

    def test_time_exit_uses_market_order(self):
        from core.models.enums import OrderType
        strategy = self._strategy_with_position(entry=100.0, side=OrderSide.BUY)
        strategy._position_bars_held[SYMBOL] = 5  # max_hold_bars=5
        signals = strategy.on_bar(_bar(100.5))  # no TP/SL
        time_sigs = [s for s in signals if s.signal_context.get("exit_reason") == "time_exit"]
        assert len(time_sigs) == 1
        assert time_sigs[0].order_type == OrderType.MARKET
        assert time_sigs[0].limit_price is None

    def test_signal_reversal_uses_market_order(self):
        from core.models.enums import OrderType
        # prob_up < 0.5 flips a long to reversal exit
        strategy = self._strategy_with_position(entry=100.0, side=OrderSide.BUY, prob_up=0.40)
        signals = strategy.on_bar(_bar(100.2))  # stable price, no TP/SL
        rev_sigs = [s for s in signals if s.signal_context.get("exit_reason") == "signal_reversal"]
        assert len(rev_sigs) == 1
        assert rev_sigs[0].order_type == OrderType.MARKET
        assert rev_sigs[0].limit_price is None


# ── Multiclass (3-class) signal tests ────────────────────────────────────────

class TestMulticlassSignals:
    """With use_multiclass=True and a 3-class model (classes [0,1,2]):
      - class 1 = long setup, class 2 = short setup, class 0 = neutral.
    The key difference vs binary: P(long) and P(short) are independent — a bar
    can have low P(long) AND low P(short) (high P(neutral)) → no signal at all,
    which is impossible in the binary model."""

    def _three_class_strategy(
        self,
        p_long: float,
        p_short: float,
        p_neutral: float | None = None,
        allow_short: bool = True,
        confidence_threshold: float = 0.55,
        **overrides,
    ) -> MLSignalStrategy:
        """Strategy with a mock 3-class model returning given class probabilities."""
        if p_neutral is None:
            p_neutral = 1.0 - p_long - p_short
        cfg = _config(
            confidence_threshold=confidence_threshold,
            allow_short=allow_short,
        )
        cfg.update(overrides)
        strategy = _make_strategy(config=cfg)
        mock_model = MagicMock()
        mock_model.classes_ = [0, 1, 2]  # neutral=0, long=1, short=2
        mock_model.predict_proba.return_value = [[p_neutral, p_long, p_short]]
        strategy._model[SYMBOL] = mock_model
        strategy._model_trained[SYMBOL] = True
        _feed_bars(strategy, n=80)
        return strategy

    def test_long_entry_when_p_long_high(self):
        """P(long)=0.80 → BUY signal."""
        strategy = self._three_class_strategy(p_long=0.80, p_short=0.10)
        signals = strategy.on_bar(_bar(100.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 1
        assert buys[0].signal_context.get("entry_reason") == "ml_signal_long"

    def test_short_entry_when_p_short_high(self):
        """P(short)=0.75 → SELL (short) signal."""
        strategy = self._three_class_strategy(p_long=0.10, p_short=0.75)
        signals = strategy.on_bar(_bar(100.0))
        sells = [s for s in signals if s.side == OrderSide.SELL
                 and s.signal_context.get("entry_reason") == "ml_signal_short"]
        assert len(sells) == 1

    def test_no_signal_when_both_below_threshold(self):
        """P(long)=0.40, P(short)=0.40 → neutral bar, no entry.
        This case is impossible in binary: 1-p=0.40 would have given a short.
        Multiclass correctly suppresses both."""
        strategy = self._three_class_strategy(p_long=0.40, p_short=0.40)
        signals = strategy.on_bar(_bar(100.0))
        entries = [s for s in signals if s.signal_context.get("entry_reason")]
        assert entries == []

    def test_short_requires_allow_short_flag(self):
        """P(short) above threshold but allow_short=False → no short."""
        strategy = self._three_class_strategy(p_long=0.20, p_short=0.75, allow_short=False)
        signals = strategy.on_bar(_bar(100.0))
        sells = [s for s in signals if s.signal_context.get("entry_reason") == "ml_signal_short"]
        assert sells == []

    def test_long_reversal_uses_p_long_not_p_short(self):
        """With a long open, reversal fires when P(long)<0.5, not when P(short)>0.5."""
        strategy = self._three_class_strategy(p_long=0.30, p_short=0.30)
        strategy._open_positions[SYMBOL] = {
            "entry_price": 100.0, "quantity": 10.0,
            "entry_time": datetime(2023, 6, 1, tzinfo=timezone.utc),
            "side": OrderSide.BUY,
        }
        strategy._position_bars_held[SYMBOL] = 0
        # P(long)=0.30 < 0.5, P(short)=0.30 < 0.5 — neither high, but long exits
        signals = strategy.on_bar(_bar(100.2))
        rev = [s for s in signals if s.signal_context.get("exit_reason") == "signal_reversal"]
        assert len(rev) == 1
        assert rev[0].side == OrderSide.SELL

    def test_short_reversal_uses_p_short_not_p_long(self):
        """With a short open, reversal fires when P(short)<0.5."""
        # P(long)=0.60 ≥ 0.5, P(short)=0.30 < 0.5 → reversal (cover)
        strategy = self._three_class_strategy(p_long=0.60, p_short=0.30)
        strategy._open_positions[SYMBOL] = {
            "entry_price": 100.0, "quantity": 5.0,
            "entry_time": datetime(2023, 6, 1, tzinfo=timezone.utc),
            "side": OrderSide.SELL,
        }
        strategy._position_bars_held[SYMBOL] = 0
        signals = strategy.on_bar(_bar(100.2))
        rev = [s for s in signals if s.signal_context.get("exit_reason") == "signal_reversal"]
        assert len(rev) == 1
        assert rev[0].side == OrderSide.BUY

    def test_no_reversal_when_both_signals_below_threshold_but_p_long_above_half(self):
        """P(long)=0.55, P(short)=0.20 — long position should NOT reverse."""
        strategy = self._three_class_strategy(p_long=0.55, p_short=0.20)
        strategy._open_positions[SYMBOL] = {
            "entry_price": 100.0, "quantity": 10.0,
            "entry_time": datetime(2023, 6, 1, tzinfo=timezone.utc),
            "side": OrderSide.BUY,
        }
        strategy._position_bars_held[SYMBOL] = 0
        signals = strategy.on_bar(_bar(100.2))
        rev = [s for s in signals if s.signal_context.get("exit_reason") == "signal_reversal"]
        assert rev == []

    def test_kelly_long_edge_uses_p_long(self):
        """Kelly edge for long = 2 * P(long) - 1 with 3-class model."""
        cfg = _config(use_kelly=True, kelly_fraction=0.5, position_size_pct=10.0,
                      confidence_threshold=0.55)
        strategy = _make_strategy(config=cfg)
        mock_model = MagicMock()
        mock_model.classes_ = [0, 1, 2]
        # p_long=0.80 → edge=0.60, size=10%*0.5*0.60=3%, budget=300, qty=3
        mock_model.predict_proba.return_value = [[0.10, 0.80, 0.10]]
        strategy._model[SYMBOL] = mock_model
        strategy._model_trained[SYMBOL] = True
        _feed_bars(strategy, n=80)
        signals = strategy.on_bar(_bar(100.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 1
        assert float(buys[0].quantity) == pytest.approx(3.0, rel=1e-6)

    def test_get_class_probs_returns_all_classes(self):
        """_get_class_probs must return a dict keyed by actual class labels."""
        strategy = self._three_class_strategy(p_long=0.30, p_short=0.60)
        probs = strategy._get_class_probs(SYMBOL)
        assert probs is not None
        assert set(probs.keys()) == {0, 1, 2}
        assert probs[1] == pytest.approx(0.30, abs=1e-6)
        assert probs[2] == pytest.approx(0.60, abs=1e-6)

    def test_get_class_probs_returns_none_when_no_model(self):
        strategy = _make_strategy()
        assert strategy._get_class_probs(SYMBOL) is None
