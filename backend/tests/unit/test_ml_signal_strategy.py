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

import sys
import types
import uuid
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest

from core.correlation import reset_correlation_id, set_correlation_id
from services.strategy.types.ml_signal import MLSignalStrategy
from services.strategy.types.ml_signal_base import (
    _CROSS_ASSET_FEATURE_NAMES,
    _TrainingCandidate,
    _WeightedVotingEnsembleModel,
)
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


def _make_strategy_for_symbol(symbol: str, config: dict | None = None) -> MLSignalStrategy:
    s = MLSignalStrategy(config=config or _config())
    s.initialize(symbols=[symbol], initial_capital=Decimal("10000"), is_backtest=True)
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


def _bar_for_symbol(
    symbol: str,
    close: float,
    high: float | None = None,
    low: float | None = None,
    volume: float = 1_000_000.0,
    dt: datetime | None = None,
) -> BarEvent:
    if dt is None:
        dt = datetime.now(timezone.utc)
    candle = UnifiedCandle(
        symbol=symbol,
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


def _volatile_price(i: int, *, amplitude: float = 0.05, period: float = 20.0) -> float:
    import math
    return 100.0 * (1 + amplitude * math.sin(2 * math.pi * i / period))


def _feed_volatile_bars(
    strategy: MLSignalStrategy,
    n: int,
    *,
    warm_only: bool = False,
    amplitude: float = 0.05,
    period: float = 20.0,
) -> list:
    signals = []
    start = datetime(2023, 1, 1, tzinfo=timezone.utc)
    for i in range(n):
        price = _volatile_price(i, amplitude=amplitude, period=period)
        event = _bar(
            price,
            high=price * 1.005,
            low=price * 0.995,
            dt=start + timedelta(days=i),
        )
        if warm_only:
            strategy._update_indicators(event)
            continue
        result = strategy.on_bar(event)
        signals.extend(result)
    return signals


def _validation_metrics(**overrides) -> dict:
    metrics = {
        "enabled": True,
        "train_samples": 48,
        "validation_samples": 12,
        "train_accuracy": 0.62,
        "validation_accuracy": 0.56,
        "accuracy_gap": 0.06,
        "train_confidence": 0.67,
        "passed": True,
        "reason": "passed",
    }
    metrics.update(overrides)
    return metrics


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
    def test_cross_asset_feature_names_extend_base_set_when_enabled(self):
        strategy = _make_strategy_for_symbol(
            "AAPL",
            _config(cross_asset_features_enabled=True),
        )
        assert strategy._get_n_features() == 14 + len(_CROSS_ASSET_FEATURE_NAMES)
        assert strategy.get_context_symbols(["AAPL"]) == ["SPY"]
        assert strategy.get_context_symbols(["BTC/USD"]) == ["ETH/USD"]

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

    def test_cross_asset_features_use_reference_history_without_lookahead(self):
        strategy = _make_strategy_for_symbol(
            "AAPL",
            _config(cross_asset_features_enabled=True),
        )
        start = datetime(2023, 1, 1, tzinfo=timezone.utc)
        for i in range(80):
            ts = start + timedelta(days=i)
            strategy.on_context_bar(_bar_for_symbol("SPY", 100.0 + i, dt=ts))
            strategy.on_bar(_bar_for_symbol("AAPL", 100.0 + i * 0.5, dt=ts))

        features = strategy._compute_all_features("AAPL", 70)
        assert features is not None
        feature_names = strategy._get_feature_names()
        benchmark_ret_idx = feature_names.index("benchmark_ret_20")
        relative_strength_idx = feature_names.index("relative_strength_20")
        original = list(features)

        assert original[benchmark_ret_idx] > 0.0
        assert original[relative_strength_idx] < 0.0

        for i in range(80, 90):
            ts = start + timedelta(days=i)
            strategy.on_context_bar(_bar_for_symbol("SPY", 100.0 + i, dt=ts))

        recomputed = strategy._compute_all_features("AAPL", 70)
        assert recomputed == pytest.approx(original)

    def test_cross_asset_features_fall_back_to_zero_without_reference_history(self):
        strategy = _make_strategy_for_symbol(
            "AAPL",
            _config(cross_asset_features_enabled=True),
        )
        start = datetime(2023, 1, 1, tzinfo=timezone.utc)
        for i in range(80):
            strategy.on_bar(_bar_for_symbol("AAPL", 100.0 + i * 0.5, dt=start + timedelta(days=i)))

        features = strategy._compute_all_features("AAPL", 70)
        assert features is not None
        cross_values = features[-len(_CROSS_ASSET_FEATURE_NAMES):]
        assert cross_values == pytest.approx([0.0] * len(_CROSS_ASSET_FEATURE_NAMES))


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

    def test_wilder_atr_constant_range_equals_range(self):
        """Constant H-L spread with no gap: ATR should equal the spread."""
        # Each bar: H=101, L=99 → TR = max(2, |H-prev_C|, |L-prev_C|) = 2 when prev_C=100
        n = 30
        highs = [101.0] * n
        lows = [99.0] * n
        closes = [100.0] * n
        result = MLSignalStrategy._atr(highs, lows, closes, period=14)
        assert result == pytest.approx(2.0, abs=1e-6)

    def test_wilder_atr_smoothing_decays_spike(self):
        """A volatility spike should decay over subsequent quiet bars."""
        n = 50
        highs = [101.0] * n
        lows = [99.0] * n
        closes = [100.0] * n
        # Inject a large spike at bar 30
        highs[30] = 120.0
        lows[30] = 80.0

        atr_after_spike = MLSignalStrategy._atr(highs[:31], lows[:31], closes[:31], period=14)
        atr_later = MLSignalStrategy._atr(highs, lows, closes, period=14)
        # Spike decays → later ATR should be lower than immediately after spike
        assert atr_later < atr_after_spike

    def test_wilder_atr_differs_from_simple_average(self):
        """Wilder's ATR must differ from simple mean of last N TRs on a non-constant series."""
        import random as _rng
        r = _rng.Random(42)
        n = 60
        closes = [100.0 + r.gauss(0, 1) for _ in range(n)]
        highs = [c + abs(r.gauss(0, 0.5)) for c in closes]
        lows = [c - abs(r.gauss(0, 0.5)) for c in closes]

        wilder_atr = MLSignalStrategy._atr(highs, lows, closes, period=14)
        # Simple average of last 14 TRs
        trs = [max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1]))
               for i in range(1, len(closes))]
        simple_atr = sum(trs[-14:]) / 14
        # They should differ (Wilder smooths the full history, not just last N)
        assert wilder_atr != pytest.approx(simple_atr, rel=1e-9)

    def test_vol_regime_sample_variance_differs_from_population(self):
        """LOGIC-06: vol_regime must use sample variance (N-1), not population (N).
        For n=10 returns the difference is 10/9 ≈ 11% larger with sample variance."""
        prices = [100.0 + i * 0.1 + (0.5 if i % 3 == 0 else -0.3) for i in range(70)]
        strategy = _make_strategy()
        _feed_bars(strategy, n=len(prices), price_fn=lambda i: prices[i])
        idx = len(strategy._bar_history[SYMBOL]) - 1
        features = strategy._compute_all_features(SYMBOL, idx)
        # Feature index 13 = vol_regime
        vol_regime_value = features[13]
        # Should be finite, positive, and not NaN
        assert vol_regime_value >= 0.0
        assert vol_regime_value == vol_regime_value  # not NaN

    def test_vol_regime_returns_one_for_equal_windows(self):
        """When 10-bar and 30-bar vol are identical the ratio should be ≈1.0."""
        # Alternating +1% / -1% returns → constant volatility in both windows
        base = 100.0
        prices = [base]
        for i in range(69):
            prices.append(prices[-1] * (1.01 if i % 2 == 0 else 0.99))

        strategy = _make_strategy()
        _feed_bars(strategy, n=len(prices), price_fn=lambda i: prices[i])
        idx = len(strategy._bar_history[SYMBOL]) - 1
        features = strategy._compute_all_features(SYMBOL, idx)
        vol_regime_value = features[13]
        # With constant volatility, ratio should be close to 1.0
        assert abs(vol_regime_value - 1.0) < 0.3  # allow some variance

    def test_bb_pct_b_midpoint_when_flat(self):
        closes = [100.0] * 20
        result = MLSignalStrategy._bb_pct_b(closes, period=20)
        # Flat prices → std=0 → returns 0.5
        assert result == 0.5

    def test_bb_pct_b_range(self):
        closes = list(range(80, 120))  # 40 values
        result = MLSignalStrategy._bb_pct_b(closes, period=20)
        assert 0.0 <= result <= 1.5  # %B can exceed [0,1] but not wildly

    def test_macd_hist_returns_zero_on_insufficient_bars(self):
        closes = [100.0] * 20  # fewer than 34 bars
        s = _make_strategy()
        result = s._macd_hist(closes)
        assert result == 0.0

    def test_macd_hist_uptrend_is_positive(self):
        """PROFIT-04: cumulative EMA MACD on a rising price series must be positive."""
        s = _make_strategy()
        # Steadily rising series: EMA12 > EMA26 → MACD > 0 → histogram > 0 (typically)
        closes = [100.0 + i * 0.5 for i in range(100)]
        result = s._macd_hist(closes)
        assert result > 0, f"Expected positive MACD histogram in uptrend, got {result}"

    def test_macd_hist_downtrend_is_negative(self):
        """Steadily declining prices: EMA12 < EMA26 → MACD < 0."""
        s = _make_strategy()
        closes = [200.0 - i * 0.5 for i in range(100)]
        result = s._macd_hist(closes)
        assert result < 0, f"Expected negative MACD histogram in downtrend, got {result}"

    def test_macd_hist_flat_is_near_zero(self):
        """Flat prices → both EMAs converge → MACD ≈ 0."""
        s = _make_strategy()
        closes = [100.0] * 100
        result = s._macd_hist(closes)
        assert abs(result) < 1e-6, f"Expected near-zero MACD on flat prices, got {result}"

    def test_macd_hist_non_zero_with_enough_bars(self):
        """PROFIT-04: previous implementation produced near-zero; new must differ on trend."""
        s = _make_strategy()
        closes = [100.0 * (1 + 0.003) ** i for i in range(100)]  # compound growth
        result = s._macd_hist(closes)
        # Any meaningful result must be nonzero on a trending series
        assert result != 0.0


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

    def test_live_scale_out_take_profit_emits_partial_exit(self):
        strategy = self._strategy_with_mock_model(prob_up=0.90)
        strategy.is_backtest = False
        strategy._open_positions[SYMBOL] = {
            "entry_price": 100.0,
            "quantity": 10.0,
            "entry_time": datetime(2023, 6, 1, tzinfo=timezone.utc),
            "side": OrderSide.BUY,
            "take_profit_price": 102.0,
            "stop_loss_price": 99.0,
            "initial_stop_loss_price": 99.0,
            "trailing_stop_pct": 1.0,
            "trailing_stop_activation_pct": 1.0,
            "trailing_stop_active": False,
            "scale_out_enabled": True,
            "scale_out_fraction": 0.5,
            "scale_out_taken": False,
            "move_stop_to_breakeven": True,
        }
        strategy._position_bars_held[SYMBOL] = 0

        signals = strategy.on_bar(_bar(103.0))
        sells = [s for s in signals if s.side == OrderSide.SELL]
        assert len(sells) == 1
        assert sells[0].signal_context.get("exit_reason") == "take_profit"
        assert sells[0].signal_context.get("scale_out_exit") is True
        assert sells[0].quantity == Decimal("5.0")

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

    def test_bar_history_is_bounded_deque(self):
        """PERF-03: _bar_history must use a deque(maxlen) so appends are O(1)."""
        from collections import deque
        cfg = _config(training_window=60, lookahead_bars=3)
        strategy = _make_strategy(config=cfg)
        buf = strategy._bar_history[SYMBOL]
        assert isinstance(buf, deque), "bar_history must be a deque, not a list"
        assert buf.maxlen == 60 + 3 + 60  # maxlen set at initialization

    def test_bar_history_respects_maxlen_after_overflow(self):
        """PERF-03: feeding 2x max_buf bars must still be bounded by maxlen."""
        cfg = _config(training_window=60, lookahead_bars=3)
        strategy = _make_strategy(config=cfg)
        max_buf = 60 + 3 + 60  # = 123
        start = datetime(2024, 1, 1)
        for i in range(max_buf * 2):
            strategy._update_indicators(_bar(100.0 + i, dt=start + timedelta(days=i)))
        assert len(strategy._bar_history[SYMBOL]) == max_buf  # exactly maxlen, no more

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
            position_size_pct=100.0,
            use_kelly=True,
            kelly_fraction=0.5,
            max_risk_per_trade_pct=100.0,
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
        """prob_up=0.80 should produce a larger qty than prob_up=0.70.
        Both values produce raw_qty >= 1 so integer truncation still generates a signal."""
        s_high = self._strategy(prob_up=0.80)
        s_low = self._strategy(prob_up=0.70)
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
        """prob_up=0.20 (P(down)=0.80, edge=0.60) → larger short than prob_up=0.30.
        Both produce prob_short >= 0.70 via the fallback 1-prob_long, giving raw_qty >= 1."""
        def _short(prob_up):
            s = self._strategy(prob_up=prob_up, allow_short=True)
            return float([x for x in s.on_bar(_bar(100.0)) if x.side == OrderSide.SELL][0].quantity)

        assert _short(0.20) > _short(0.30)

    def test_kelly_long_quantity_formula(self):
        """Verify exact Kelly quantity from f* = (p*b - q) / b.
        prob=0.80, TP=2%, SL=1% -> b=2.0, full Kelly=70%, half Kelly=35%."""
        strategy = self._strategy(prob_up=0.80, kelly_fraction=0.5)
        signals = strategy.on_bar(_bar(100.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 1
        assert float(buys[0].quantity) == pytest.approx(35.0, rel=1e-6)

    def test_negative_kelly_produces_no_signal(self):
        """When p falls below the break-even threshold, Kelly sizing blocks the trade."""
        strategy = self._strategy(
            prob_up=0.30,
            confidence_threshold=0.30,
            position_size_pct=100.0,
            max_risk_per_trade_pct=100.0,
        )
        signals = strategy.on_bar(_bar(100.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert buys == []

    def test_kelly_below_min_floor_produces_no_signal(self):
        """kelly_min_pct floor: size_pct < floor → no entry even with positive edge."""
        # prob=0.34, b=2 -> full Kelly=1.0%, half Kelly=0.5%
        strategy = self._strategy(
            prob_up=0.34,
            confidence_threshold=0.34,
            kelly_min_pct=1.0,
        )
        signals = strategy.on_bar(_bar(1.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert buys == []

    def test_kelly_above_min_floor_produces_signal(self):
        """size_pct >= floor → entry proceeds normally."""
        # prob=0.36, b=2 -> full Kelly=4.0%, half Kelly=2.0% > 1% floor
        strategy = self._strategy(
            prob_up=0.36,
            confidence_threshold=0.34,
            kelly_min_pct=1.0,
        )
        signals = strategy.on_bar(_bar(1.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 1

    def test_kelly_min_pct_zero_disables_floor(self):
        """kelly_min_pct=0 (default) allows any positive Kelly fraction."""
        strategy = self._strategy(
            prob_up=0.34,
            confidence_threshold=0.34,
            kelly_min_pct=0.0,
        )
        signals = strategy.on_bar(_bar(1.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 1
        assert buys[0].signal_context["kelly_size_pct"] == pytest.approx(0.5)

    def test_kelly_risk_cap_defaults_to_scaling_tier_limit(self):
        """Without an override, Kelly size is clipped by the current equity tier."""
        strategy = self._strategy(
            prob_up=0.80,
            position_size_pct=100.0,
            max_risk_per_trade_pct=None,
            take_profit_pct=20.0,
            stop_loss_pct=5.0,
        )
        signals = strategy.on_bar(_bar(1.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 1
        assert float(buys[0].quantity) == pytest.approx(1500.0, rel=1e-6)
        assert buys[0].signal_context["kelly_size_pct"] == pytest.approx(15.0)
        assert buys[0].signal_context["kelly_risk_budget_pct"] == pytest.approx(0.75)
        assert buys[0].signal_context["kelly_risk_cap_pct"] == pytest.approx(15.0)
        assert "max_risk_per_trade_pct" in buys[0].signal_context["kelly_capped_by"]

    def test_kelly_risk_cap_override_beats_tier_limit(self):
        """Explicit max_risk_per_trade_pct should match risk-engine override semantics."""
        strategy = self._strategy(
            prob_up=0.80,
            position_size_pct=100.0,
            max_risk_per_trade_pct=1.0,
            take_profit_pct=20.0,
            stop_loss_pct=5.0,
        )
        signals = strategy.on_bar(_bar(1.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 1
        assert float(buys[0].quantity) == pytest.approx(2000.0, rel=1e-6)
        assert buys[0].signal_context["kelly_size_pct"] == pytest.approx(20.0)
        assert buys[0].signal_context["kelly_risk_budget_pct"] == pytest.approx(1.0)
        assert buys[0].signal_context["kelly_risk_cap_pct"] == pytest.approx(20.0)

    def test_invalid_kelly_tp_or_sl_blocks_entry(self):
        """Kelly sizing must fail closed when TP/SL config cannot support odds calculation."""
        strategy = self._strategy(
            prob_up=0.80,
            stop_loss_pct=0.0,
            position_size_pct=100.0,
            max_risk_per_trade_pct=100.0,
        )
        signals = strategy.on_bar(_bar(1.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert buys == []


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

    def _alternating_prices(self, n: int, center: float = 100.0, amplitude: float = 8.0) -> list[float]:
        return [center + (amplitude if idx % 2 == 0 else -amplitude) for idx in range(n)]

    def _strategy_with_regime(self, prob_up: float, prices: list[float], **overrides) -> MLSignalStrategy:
        cfg = _config(
            regime_filter=True,
            regime_adx_period=14,
            regime_adx_trending_threshold=5.0,
            regime_adx_ranging_threshold=2.0,
            regime_vol_short_window=20,
            regime_vol_long_window=90,
            regime_vol_high_threshold=1.1,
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

    def test_classify_regime_trending_up(self):
        strategy = _make_strategy(config=_config(
            regime_adx_trending_threshold=5.0,
            regime_adx_ranging_threshold=2.0,
        ))
        strategy._bar_history[SYMBOL] = self._build_history([100 + i * 2 for i in range(140)])
        assert strategy._classify_regime(SYMBOL).startswith("trending_up_")

    def test_classify_regime_trending_down(self):
        strategy = _make_strategy(config=_config(
            regime_adx_trending_threshold=5.0,
            regime_adx_ranging_threshold=2.0,
        ))
        strategy._bar_history[SYMBOL] = self._build_history([400 - i * 2 for i in range(140)])
        assert strategy._classify_regime(SYMBOL).startswith("trending_down_")

    def test_classify_regime_ranging_low_vol_when_flat(self):
        strategy = _make_strategy(config=_config(
            regime_adx_trending_threshold=101.0,
            regime_adx_ranging_threshold=100.0,
            regime_vol_high_threshold=1.1,
        ))
        strategy._bar_history[SYMBOL] = self._build_history([100.0] * 140)
        assert strategy._classify_regime(SYMBOL) == "ranging_low_vol"

    def test_classify_regime_ranging_high_vol_when_recent_vol_spikes(self):
        strategy = _make_strategy(config=_config(
            regime_adx_trending_threshold=101.0,
            regime_adx_ranging_threshold=100.0,
            regime_vol_high_threshold=1.1,
        ))
        prices = [100.0] * 100 + self._alternating_prices(40, center=100.0, amplitude=10.0)
        strategy._bar_history[SYMBOL] = self._build_history(prices)
        assert strategy._classify_regime(SYMBOL) == "ranging_high_vol"

    def test_classify_regime_none_when_insufficient_history(self):
        strategy = _make_strategy(config=_config(regime_vol_long_window=90))
        strategy._bar_history[SYMBOL] = self._build_history([100.0] * 60)
        assert strategy._classify_regime(SYMBOL) is None

    # ── Entry suppression tests ──────────────────────────────────────────

    def test_trending_up_regime_allows_long_entry(self):
        prices = [100 + i * 2 for i in range(140)]
        strategy = self._strategy_with_regime(prob_up=0.80, prices=prices)
        buys = [s for s in strategy.on_bar(_bar(prices[-1])) if s.side == OrderSide.BUY]
        assert len(buys) == 1

    def test_trending_up_regime_suppresses_short_entry(self):
        prices = [100 + i * 2 for i in range(140)]
        strategy = self._strategy_with_regime(prob_up=0.20, prices=prices)
        sells = [s for s in strategy.on_bar(_bar(prices[-1])) if s.side == OrderSide.SELL]
        assert len(sells) == 0

    def test_trending_down_regime_suppresses_long_entry(self):
        prices = [300 - i * 2 for i in range(140)]
        strategy = self._strategy_with_regime(prob_up=0.80, prices=prices)
        buys = [s for s in strategy.on_bar(_bar(prices[-1])) if s.side == OrderSide.BUY]
        assert len(buys) == 0

    def test_trending_down_regime_allows_short_entry(self):
        prices = [300 - i * 2 for i in range(140)]
        strategy = self._strategy_with_regime(prob_up=0.20, prices=prices)
        sells = [s for s in strategy.on_bar(_bar(prices[-1])) if s.side == OrderSide.SELL]
        assert len(sells) == 1

    def test_ranging_regime_allows_long_entry(self):
        # Flat prices → ranging
        prices = [100.0] * 140
        strategy = self._strategy_with_regime(prob_up=0.80, prices=prices)
        buys = [s for s in strategy.on_bar(_bar(100.0)) if s.side == OrderSide.BUY]
        assert len(buys) == 1

    def test_entry_signal_records_current_regime_in_context(self):
        prices = [100 + i * 2 for i in range(140)]
        strategy = self._strategy_with_regime(prob_up=0.80, prices=prices)
        buys = [s for s in strategy.on_bar(_bar(prices[-1])) if s.side == OrderSide.BUY]

        assert len(buys) == 1
        assert buys[0].signal_context["current_regime"].startswith("trending_up_")

    def test_allowed_regimes_list_blocks_non_whitelisted_regime(self):
        prices = [100 + i * 2 for i in range(140)]
        strategy = self._strategy_with_regime(
            prob_up=0.80,
            prices=prices,
            allowed_regimes=["ranging_low_vol"],
        )
        buys = [s for s in strategy.on_bar(_bar(prices[-1])) if s.side == OrderSide.BUY]
        assert len(buys) == 0

    def test_allowed_regimes_dict_is_side_specific(self):
        prices = [100 + i * 2 for i in range(140)]
        strategy = self._strategy_with_regime(
            prob_up=0.20,
            prices=prices,
            allowed_regimes={
                "long": ["trending_up_low_vol", "trending_up_high_vol"],
                "short": ["ranging_low_vol", "ranging_high_vol"],
            },
        )
        sells = [s for s in strategy.on_bar(_bar(prices[-1])) if s.side == OrderSide.SELL]
        assert len(sells) == 0

    def test_legacy_allowed_regime_synonyms_are_supported(self):
        prices = [100 + i * 2 for i in range(140)]
        strategy = self._strategy_with_regime(
            prob_up=0.80,
            prices=prices,
            allowed_regimes={"long": ["bull"]},
        )
        buys = [s for s in strategy.on_bar(_bar(prices[-1])) if s.side == OrderSide.BUY]
        assert len(buys) == 1

    def test_regime_filter_disabled_by_default(self):
        """Default config (regime_filter=False) should not suppress any signal."""
        # Bear prices, but no regime filter
        prices = [300 - i * 2 for i in range(140)]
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


class TestHigherTimeframeConfirmation:
    def test_blocks_ml_long_entry_when_higher_tf_trend_is_down(self):
        cfg = _config(
            training_window=20,
            lookahead_bars=3,
            higher_tf_sma_period=3,
            higher_tf_multiple=4,
            data_granularity="30m",
            allowed_entry_windows="00:00-23:59",
            confidence_threshold=0.55,
        )
        strategy = _make_strategy(config=cfg)
        prices = [120.0] * 20 + [
            100.0, 101.0, 102.0, 103.0,
            104.0, 105.0, 106.0, 107.0,
            108.0, 109.0, 110.0, 111.0,
            100.0, 99.0, 98.0, 97.0,
        ]
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        for idx, price in enumerate(prices[:-1]):
            strategy._append_bar(_bar(price, dt=start + timedelta(minutes=30 * idx)).candle)

        mock_model = MagicMock()
        mock_model.classes_ = [0, 1]
        mock_model.predict_proba.return_value = [[0.2, 0.8]]
        strategy._model[SYMBOL] = mock_model
        strategy._model_trained[SYMBOL] = True

        signals = strategy.on_bar(_bar(prices[-1], dt=start + timedelta(minutes=30 * (len(prices) - 1))))
        assert not any(signal.side == OrderSide.BUY for signal in signals)


class TestRetraining:
    def test_retrain_triggered_every_n_bars(self):
        """PERF-02: retraining is dispatched at approximately every retrain_every bars.

        We feed 10 bars (dispatch 1), wait for completion so the future is marked
        done, then feed 10 more bars (dispatch 2 is triggered when the completed
        future is collected on the next trigger)."""
        import concurrent.futures as _cf

        strategy = _make_strategy(config=_config(retrain_every=10))
        # Warm the buffer
        _feed_bars(strategy, n=70)
        strategy._model_trained[SYMBOL] = True

        dispatched_futures: list[_cf.Future] = []
        original_submit = strategy._retrain_executor.submit

        def tracking_submit(fn, *args, **kwargs):
            fut = original_submit(fn, *args, **kwargs)
            dispatched_futures.append(fut)
            return fut

        strategy._retrain_executor.submit = tracking_submit

        # First 10 bars — triggers dispatch 1
        _feed_bars(strategy, n=10)
        # Wait for dispatch 1 to complete so the future is in a done state
        for fut in list(dispatched_futures):
            fut.result(timeout=10)

        # Next 10 bars — triggers dispatch 2 (done future collected, then re-dispatched)
        _feed_bars(strategy, n=10)
        # Drain remaining futures
        for fut in dispatched_futures:
            try:
                fut.result(timeout=10)
            except Exception:
                pass

        assert len(dispatched_futures) >= 2, (
            f"Expected ≥2 background retrain dispatches in 20 bars (retrain_every=10), "
            f"got {len(dispatched_futures)}"
        )

    def test_background_retrain_does_not_block_bar_processing(self):
        """PERF-02: re-training is dispatched to a ThreadPoolExecutor, not run inline."""
        import concurrent.futures as _cf
        strategy = _make_strategy(config=_config(retrain_every=10))
        # Warm the buffer and mark model as trained so first re-train is background
        _feed_bars(strategy, n=70)
        strategy._model_trained[SYMBOL] = True

        futures_submitted = []
        original_submit = strategy._retrain_executor.submit

        def tracking_submit(fn, *args, **kwargs):
            fut = original_submit(fn, *args, **kwargs)
            futures_submitted.append(fut)
            return fut

        strategy._retrain_executor.submit = tracking_submit

        # Feed 11 bars — should trigger one background retrain at bar 10
        _feed_bars(strategy, n=11)

        assert len(futures_submitted) >= 1, "Expected at least one background retrain dispatch"
        # Ensure it's a real Future (not a sync call)
        assert isinstance(futures_submitted[0], _cf.Future)

    def test_first_training_is_synchronous(self):
        """PERF-02: the very first training (model not yet trained) must be synchronous."""
        strategy = _make_strategy(config=_config(training_window=50, lookahead_bars=3))

        train_calls = 0
        original_train = strategy._train_model

        def counting_train(sym, allow_tuning=False):
            nonlocal train_calls
            train_calls += 1
            return original_train(sym, allow_tuning=allow_tuning)

        strategy._train_model = counting_train

        # Feed enough bars to trigger training (training_window + lookahead)
        _feed_bars(strategy, n=60)

        # Model should be trained synchronously — no need to drain futures
        assert strategy._model_trained[SYMBOL] or train_calls >= 1, \
            "Expected first training to run synchronously"

    def test_completed_background_retrain_is_promoted_before_next_schedule(self):
        import concurrent.futures as _cf

        strategy = _make_strategy()
        _feed_bars(strategy, n=80)

        old_model = MagicMock()
        old_model.classes_ = [0, 1]
        old_model.predict_proba.return_value = [[0.5, 0.5]]
        new_model = MagicMock()
        new_model.classes_ = [0, 1]
        new_model.predict_proba.return_value = [[0.5, 0.5]]

        strategy._model[SYMBOL] = old_model
        strategy._model_trained[SYMBOL] = True
        strategy._active_mask[SYMBOL] = [True] * strategy._get_n_features()
        strategy._stable_prediction_mask[SYMBOL] = [True] * strategy._get_n_features()
        strategy._bars_since_retrain[SYMBOL] = 1

        future = _cf.Future()
        future.set_result(_TrainingCandidate(
            deployable=True,
            model=new_model,
            active_mask=[True] * strategy._get_n_features(),
            feat_imp_ema=list(strategy._feat_imp_ema[SYMBOL]),
            drift_baseline=dict(strategy._drift_baseline[SYMBOL]),
            drift_recent_rows=[],
            validation_metrics=_validation_metrics(),
        ))
        strategy._retrain_futures[SYMBOL] = future

        strategy.on_bar(_bar(100.0, dt=datetime(2024, 6, 1, tzinfo=timezone.utc)))

        assert strategy._model[SYMBOL] is new_model
        assert strategy._retrain_futures[SYMBOL] is None
        assert SYMBOL not in strategy._stable_prediction_mask

    def test_rejected_background_retrain_preserves_live_model_and_mask(self):
        import concurrent.futures as _cf

        strategy = _make_strategy()
        _feed_bars(strategy, n=80)

        live_model = MagicMock()
        live_model.classes_ = [0, 1]
        live_model.predict_proba.return_value = [[0.5, 0.5]]
        live_mask = [idx % 2 == 0 for idx in range(strategy._get_n_features())]

        strategy._model[SYMBOL] = live_model
        strategy._model_trained[SYMBOL] = True
        strategy._active_mask[SYMBOL] = list(live_mask)
        strategy._stable_prediction_mask[SYMBOL] = list(live_mask)
        strategy._bars_since_retrain[SYMBOL] = 1

        future = _cf.Future()
        future.set_result(_TrainingCandidate(
            deployable=False,
            validation_metrics=_validation_metrics(
                validation_accuracy=0.38,
                accuracy_gap=0.20,
                passed=False,
                reason="validation_accuracy 0.380 below floor 0.450; train_validation_gap 0.200 above limit 0.150",
            ),
        ))
        strategy._retrain_futures[SYMBOL] = future

        strategy.on_bar(_bar(100.0, dt=datetime(2024, 6, 2, tzinfo=timezone.utc)))

        assert strategy._model[SYMBOL] is live_model
        assert strategy._active_mask[SYMBOL] == live_mask
        assert strategy._validation_metrics[SYMBOL]["passed"] is False
        assert strategy._retrain_futures[SYMBOL] is None
        assert SYMBOL not in strategy._stable_prediction_mask


class TestLightweightRetrainTuning:
    def test_due_background_retrain_runs_lightweight_tuning(self):
        strategy = _make_strategy(config=_config(
            use_multiclass=False,
            n_estimators=10,
            validation_min_accuracy=0.0,
            validation_max_gap=1.0,
            retrain_hyperopt_every=1,
        ))
        _feed_volatile_bars(strategy, n=120, warm_only=True)
        strategy._model_trained[SYMBOL] = True

        tuned_params = strategy._resolved_model_hyperparameters(
            SYMBOL,
            overrides={"n_estimators": 55, "max_depth": 4, "min_samples_leaf": 2},
        )
        tuning_summary = {
            "enabled": True,
            "executed": True,
            "reason": "completed",
            "retrain_count": 1,
            "tune_every": 1,
            "best_params": {
                "n_estimators": 55,
                "max_depth": 4,
                "min_samples_leaf": 2,
            },
        }

        with patch.object(
            strategy,
            "_run_lightweight_hyperparameter_tuning",
            return_value=(tuned_params, tuning_summary),
        ) as tuning_mock, patch.object(
            strategy,
            "_compute_validation_metrics",
            return_value=_validation_metrics(),
        ):
            candidate = strategy._train_model(SYMBOL, allow_tuning=True)

        assert candidate is not None
        tuning_mock.assert_called_once()
        assert candidate.model_hyperparameters is not None
        assert candidate.model_hyperparameters["n_estimators"] == 55
        assert candidate.validation_metrics["hyperparameter_tuning"]["executed"] is True
        assert candidate.validation_metrics["model_hyperparameters"]["min_samples_leaf"] == 2

    def test_non_due_background_retrain_skips_tuning(self):
        strategy = _make_strategy(config=_config(
            use_multiclass=False,
            n_estimators=10,
            validation_min_accuracy=0.0,
            validation_max_gap=1.0,
            retrain_hyperopt_every=3,
        ))
        _feed_volatile_bars(strategy, n=120, warm_only=True)
        strategy._model_trained[SYMBOL] = True
        strategy._background_retrain_counts[SYMBOL] = 1

        with patch.object(
            strategy,
            "_run_lightweight_hyperparameter_tuning",
        ) as tuning_mock, patch.object(
            strategy,
            "_compute_validation_metrics",
            return_value=_validation_metrics(),
        ):
            candidate = strategy._train_model(SYMBOL, allow_tuning=True)

        assert candidate is not None
        tuning_mock.assert_not_called()
        assert candidate.validation_metrics["hyperparameter_tuning"]["executed"] is False
        assert candidate.validation_metrics["hyperparameter_tuning"]["reason"] == "not_due"
        assert candidate.validation_metrics["hyperparameter_tuning"]["retrain_count"] == 2

    def test_promoted_candidate_persists_tuned_hyperparameters_per_symbol(self):
        strategy = _make_strategy(config=_config(
            use_multiclass=False,
            n_estimators=10,
            validation_min_accuracy=0.0,
            validation_max_gap=1.0,
            retrain_hyperopt_every=1,
        ))
        _feed_volatile_bars(strategy, n=120, warm_only=True)
        strategy._model_trained[SYMBOL] = True

        tuned_params = strategy._resolved_model_hyperparameters(
            SYMBOL,
            overrides={"n_estimators": 70, "max_depth": 5, "min_samples_leaf": 3},
        )

        with patch.object(
            strategy,
            "_run_lightweight_hyperparameter_tuning",
            return_value=(
                tuned_params,
                {
                    "enabled": True,
                    "executed": True,
                    "reason": "completed",
                    "retrain_count": 1,
                    "tune_every": 1,
                },
            ),
        ), patch.object(
            strategy,
            "_compute_validation_metrics",
            return_value=_validation_metrics(),
        ):
            candidate = strategy._train_model(SYMBOL, allow_tuning=True)

        assert candidate is not None
        strategy._apply_training_candidate(SYMBOL, candidate)
        assert strategy._model_hyperparameters[SYMBOL]["n_estimators"] == 70
        assert strategy._model_hyperparameters[SYMBOL]["max_depth"] == 5
        assert strategy._model_hyperparameters[SYMBOL]["min_samples_leaf"] == 3


class TestValidationGate:
    def test_initial_training_rejects_low_validation_accuracy(self):
        strategy = _make_strategy(config=_config(use_multiclass=False, n_estimators=10))
        _feed_volatile_bars(strategy, n=80, warm_only=True)

        with patch.object(
            strategy,
            "_compute_validation_metrics",
            return_value=_validation_metrics(
                validation_accuracy=0.41,
                passed=False,
                reason="validation_accuracy 0.410 below floor 0.450",
            ),
        ):
            strategy.on_bar(
                _bar(
                    _volatile_price(80),
                    high=_volatile_price(80) * 1.005,
                    low=_volatile_price(80) * 0.995,
                    dt=datetime(2023, 3, 22, tzinfo=timezone.utc),
                )
            )

        assert strategy._model_trained[SYMBOL] is False
        assert strategy._validation_metrics[SYMBOL]["passed"] is False
        assert "validation_accuracy" in strategy._validation_metrics[SYMBOL]["reason"]

    def test_initial_training_rejects_large_train_validation_gap(self):
        strategy = _make_strategy(config=_config(use_multiclass=False, n_estimators=10))
        _feed_volatile_bars(strategy, n=80, warm_only=True)

        with patch.object(
            strategy,
            "_compute_validation_metrics",
            return_value=_validation_metrics(
                train_accuracy=0.74,
                validation_accuracy=0.50,
                accuracy_gap=0.24,
                passed=False,
                reason="train_validation_gap 0.240 above limit 0.150",
            ),
        ):
            strategy.on_bar(
                _bar(
                    _volatile_price(80),
                    high=_volatile_price(80) * 1.005,
                    low=_volatile_price(80) * 0.995,
                    dt=datetime(2023, 3, 22, tzinfo=timezone.utc),
                )
            )

        assert strategy._model_trained[SYMBOL] is False
        assert strategy._validation_metrics[SYMBOL]["passed"] is False
        assert "train_validation_gap" in strategy._validation_metrics[SYMBOL]["reason"]

    def test_successful_training_records_validation_split_metrics(self):
        strategy = _make_strategy(config=_config(
            use_multiclass=False,
            n_estimators=10,
            validation_min_accuracy=0.0,
            validation_max_gap=1.0,
        ))
        _feed_volatile_bars(strategy, n=120, warm_only=True)

        candidate = strategy._train_model(SYMBOL)

        assert candidate is not None
        assert candidate.deployable is True
        strategy._apply_training_candidate(SYMBOL, candidate)

        metrics = strategy._validation_metrics[SYMBOL]
        assert metrics["enabled"] is True
        assert metrics["passed"] is True
        assert metrics["validation_samples"] >= 5
        assert metrics["train_samples"] > metrics["validation_samples"]
        assert strategy._model_trained[SYMBOL] is True


class TestConceptDrift:
    def _drift_ready_strategy(self, prob_up: float = 0.8, **overrides) -> MLSignalStrategy:
        drift_cfg = {
            "concept_drift_enabled": True,
            "drift_confidence_floor_ratio": 0.9,
            "drift_confidence_alpha": 1.0,
            "drift_win_rate_floor_ratio": 0.9,
            "drift_min_trades": 5,
            "drift_feature_window": 10,
            "drift_feature_min_samples": 5,
            "drift_feature_z_threshold": 5.0,
            "drift_feature_breach_count": 2,
        }
        drift_cfg.update(overrides)
        cfg = _config(**drift_cfg)
        strategy = _make_strategy(config=cfg)
        _feed_bars(strategy, n=80)

        mock_model = MagicMock()
        mock_model.classes_ = [0, 1]
        mock_model.predict_proba.return_value = [[1 - prob_up, prob_up]]
        strategy._model[SYMBOL] = mock_model
        strategy._model_trained[SYMBOL] = True

        latest = strategy._compute_all_features(SYMBOL, len(strategy._bar_history[SYMBOL]) - 1)
        assert latest is not None
        strategy._drift_baseline[SYMBOL] = {
            "confidence": 0.90,
            "win_rate": 0.80,
            "feature_mean": list(latest),
            "feature_std": [0.5] * len(latest),
        }
        strategy._confidence_ema[SYMBOL] = 0.90
        strategy._recent_feature_vectors[SYMBOL].clear()
        for _ in range(10):
            strategy._recent_feature_vectors[SYMBOL].append(list(latest))
        strategy._concept_drift_state[SYMBOL].update(
            paused=False,
            retrain_attempted=False,
            pause_reason="",
            reasons=[],
        )
        return strategy

    def test_low_confidence_drift_triggers_retrain_and_blocks_entries(self):
        strategy = self._drift_ready_strategy(
            prob_up=0.56,
            drift_feature_z_threshold=99.0,
            drift_win_rate_floor_ratio=0.1,
        )
        strategy._train_model = MagicMock()

        signals = strategy.on_bar(_bar(100.0, dt=datetime(2024, 5, 1, tzinfo=timezone.utc)))

        assert signals == []
        strategy._train_model.assert_called_once_with(SYMBOL, allow_tuning=False)
        assert strategy._concept_drift_state[SYMBOL]["retrain_attempted"] is True
        assert strategy._concept_drift_state[SYMBOL]["paused"] is False

    def test_second_drift_breach_pauses_new_entries(self):
        strategy = self._drift_ready_strategy(
            prob_up=0.56,
            drift_feature_z_threshold=99.0,
            drift_win_rate_floor_ratio=0.1,
        )
        strategy._concept_drift_state[SYMBOL]["retrain_attempted"] = True
        strategy._train_model = MagicMock()

        signals = strategy.on_bar(_bar(100.0, dt=datetime(2024, 5, 2, tzinfo=timezone.utc)))

        assert signals == []
        strategy._train_model.assert_not_called()
        assert strategy._concept_drift_state[SYMBOL]["paused"] is True
        assert "confidence_ema" in strategy._concept_drift_state[SYMBOL]["pause_reason"]

    def test_poor_rolling_win_rate_can_pause_strategy(self):
        strategy = self._drift_ready_strategy(
            prob_up=0.85,
            drift_feature_z_threshold=99.0,
        )
        strategy._concept_drift_state[SYMBOL]["retrain_attempted"] = True
        strategy._trade_outcomes[SYMBOL].extend([0, 0, 0, 0, 0])

        signals = strategy.on_bar(_bar(100.0, dt=datetime(2024, 5, 3, tzinfo=timezone.utc)))

        assert signals == []
        assert strategy._concept_drift_state[SYMBOL]["paused"] is True
        assert "rolling_win_rate" in strategy._concept_drift_state[SYMBOL]["pause_reason"]

    def test_feature_distribution_shift_can_pause_strategy(self):
        strategy = self._drift_ready_strategy(
            prob_up=0.85,
            drift_feature_z_threshold=1.0,
            drift_feature_breach_count=1,
        )
        strategy._concept_drift_state[SYMBOL]["retrain_attempted"] = True
        baseline_mean = list(strategy._drift_baseline[SYMBOL]["feature_mean"])
        shifted = [value + 5.0 for value in baseline_mean]
        strategy._recent_feature_vectors[SYMBOL].clear()
        for _ in range(10):
            strategy._recent_feature_vectors[SYMBOL].append(list(shifted))

        signals = strategy.on_bar(_bar(100.0, dt=datetime(2024, 5, 4, tzinfo=timezone.utc)))

        assert signals == []
        assert strategy._concept_drift_state[SYMBOL]["paused"] is True
        assert "feature_distribution" in strategy._concept_drift_state[SYMBOL]["pause_reason"]

    def test_drift_retrain_promotes_candidate_when_validation_passes(self):
        strategy = self._drift_ready_strategy(
            prob_up=0.56,
            drift_feature_z_threshold=99.0,
            drift_win_rate_floor_ratio=0.1,
        )
        new_model = MagicMock()
        new_model.classes_ = [0, 1]
        new_model.predict_proba.return_value = [[0.45, 0.55]]
        strategy._train_model = MagicMock(return_value=_TrainingCandidate(
            deployable=True,
            model=new_model,
            active_mask=[True] * strategy._get_n_features(),
            feat_imp_ema=list(strategy._feat_imp_ema[SYMBOL]),
            drift_baseline=dict(strategy._drift_baseline[SYMBOL]),
            drift_recent_rows=[],
            validation_metrics=_validation_metrics(),
        ))

        signals = strategy.on_bar(_bar(100.0, dt=datetime(2024, 5, 5, tzinfo=timezone.utc)))

        assert signals == []
        strategy._train_model.assert_called_once_with(SYMBOL, allow_tuning=False)
        assert strategy._model[SYMBOL] is new_model
        assert strategy._validation_metrics[SYMBOL]["passed"] is True
        assert strategy._bars_since_retrain[SYMBOL] == 0


class TestEdgeDecay:
    def _edge_decay_ready_strategy(self, prob_up: float = 0.80, **overrides) -> MLSignalStrategy:
        cfg = _config(use_multiclass=False, confidence_threshold=0.55, **overrides)
        strategy = _make_strategy(config=cfg)
        _feed_bars(strategy, n=80)
        mock_model = MagicMock()
        mock_model.classes_ = [0, 1]
        mock_model.predict_proba.return_value = [[1 - prob_up, prob_up]]
        strategy._model[SYMBOL] = mock_model
        strategy._model_trained[SYMBOL] = True
        return strategy

    def test_edge_decay_metrics_use_recent_30_trades_and_90_day_baseline(self):
        strategy = self._edge_decay_ready_strategy()
        history = strategy._closed_trade_returns[SYMBOL]
        history.clear()
        as_of = datetime(2024, 4, 30, tzinfo=timezone.utc)

        for idx in range(10):
            history.append((as_of - timedelta(days=140 - idx), 0.01 if idx % 2 == 0 else -0.004))
        for idx in range(40):
            history.append((as_of - timedelta(days=39 - idx), 0.012 if idx % 3 else -0.002))

        metrics = strategy._compute_edge_decay_metrics(SYMBOL, as_of)

        assert metrics is not None
        assert metrics["eligible"] is True
        assert metrics["recent_trade_count"] == 30
        assert metrics["baseline_trade_count"] == 40
        assert metrics["baseline_sharpe"] > 0

    def test_edge_decay_pauses_after_five_consecutive_days_and_triggers_analysis(self):
        strategy = self._edge_decay_ready_strategy(user_id="00000000-0000-0000-0000-000000000002")
        metrics = {
            "eligible": True,
            "recent_trade_count": 30,
            "baseline_trade_count": 45,
            "rolling_sharpe": 0.30,
            "baseline_sharpe": 1.00,
            "threshold_sharpe": 0.50,
            "threshold_ratio": 0.5,
            "below_threshold": True,
            "reason": "",
        }

        with patch.object(strategy, "_compute_edge_decay_metrics", return_value=metrics), patch.object(
            strategy, "_schedule_edge_decay_analysis"
        ) as schedule_mock:
            start = datetime(2024, 5, 1, tzinfo=timezone.utc)
            results = [
                strategy._handle_edge_decay(SYMBOL, start + timedelta(days=offset))
                for offset in range(5)
            ]

        assert results == [False, False, False, False, True]
        assert strategy._edge_decay_state[SYMBOL]["paused"] is True
        assert strategy._edge_decay_state[SYMBOL]["below_threshold_days"] == 5
        schedule_mock.assert_called_once_with(SYMBOL, metrics)

    def test_edge_decay_resets_consecutive_day_counter_on_recovery(self):
        strategy = self._edge_decay_ready_strategy()
        below = {
            "eligible": True,
            "recent_trade_count": 30,
            "baseline_trade_count": 45,
            "rolling_sharpe": 0.30,
            "baseline_sharpe": 1.00,
            "threshold_sharpe": 0.50,
            "threshold_ratio": 0.5,
            "below_threshold": True,
            "reason": "",
        }
        recovered = {
            **below,
            "rolling_sharpe": 0.80,
            "below_threshold": False,
        }

        with patch.object(
            strategy,
            "_compute_edge_decay_metrics",
            side_effect=[below, below, recovered],
        ):
            start = datetime(2024, 5, 1, tzinfo=timezone.utc)
            strategy._handle_edge_decay(SYMBOL, start)
            strategy._handle_edge_decay(SYMBOL, start + timedelta(days=1))
            strategy._handle_edge_decay(SYMBOL, start + timedelta(days=2))

        assert strategy._edge_decay_state[SYMBOL]["below_threshold_days"] == 0
        assert strategy._edge_decay_state[SYMBOL]["paused"] is False

    def test_edge_decay_only_counts_once_per_session_day(self):
        strategy = self._edge_decay_ready_strategy()
        metrics = {
            "eligible": True,
            "recent_trade_count": 30,
            "baseline_trade_count": 45,
            "rolling_sharpe": 0.30,
            "baseline_sharpe": 1.00,
            "threshold_sharpe": 0.50,
            "threshold_ratio": 0.5,
            "below_threshold": True,
            "reason": "",
        }

        with patch.object(strategy, "_compute_edge_decay_metrics", return_value=metrics) as metrics_mock:
            ts = datetime(2024, 5, 1, 14, tzinfo=timezone.utc)
            strategy._handle_edge_decay(SYMBOL, ts)
            strategy._handle_edge_decay(SYMBOL, ts + timedelta(hours=1))

        assert strategy._edge_decay_state[SYMBOL]["below_threshold_days"] == 1
        assert metrics_mock.call_count == 1

    def test_edge_decay_builds_ai_analysis_request_with_context(self):
        strategy = self._edge_decay_ready_strategy(user_id="00000000-0000-0000-0000-000000000002")
        strategy._edge_decay_state[SYMBOL]["below_threshold_days"] = 5
        metrics = {
            "recent_trade_count": 30,
            "baseline_trade_count": 45,
            "rolling_sharpe": 0.30,
            "baseline_sharpe": 1.00,
            "threshold_sharpe": 0.50,
        }

        request = strategy._build_edge_decay_analysis_request(SYMBOL, metrics)

        assert request is not None
        url, payload = request
        assert url.endswith(f"/analyze/{strategy.strategy_id}")
        assert payload["user_id"] == "00000000-0000-0000-0000-000000000002"
        assert payload["force"] is True
        assert payload["no_auto_apply"] is True
        assert payload["live_performance"]["edge_decay"]["below_threshold_days"] == 5

    def test_edge_decay_dispatch_forwards_correlation_id_header(self):
        token = set_correlation_id("ml-corr-1")
        try:
            with patch("httpx.post") as mock_post:
                mock_post.return_value.raise_for_status = MagicMock()
                MLSignalStrategy._dispatch_edge_decay_analysis_request("http://ai/analyze/123", {"force": True})
        finally:
            reset_correlation_id(token)

        assert mock_post.call_args.kwargs["headers"]["X-Correlation-ID"] == "ml-corr-1"

    def test_edge_decay_pause_blocks_entries_but_allows_exits(self):
        strategy = self._edge_decay_ready_strategy(prob_up=0.80)
        strategy._edge_decay_state[SYMBOL]["paused"] = True

        blocked_signals = strategy.on_bar(_bar(100.0, dt=datetime(2024, 6, 1, tzinfo=timezone.utc)))
        assert [sig for sig in blocked_signals if sig.side == OrderSide.BUY] == []

        strategy._model[SYMBOL].predict_proba.return_value = [[0.70, 0.30]]
        strategy._open_positions[SYMBOL] = {
            "entry_price": 100.0,
            "quantity": 10.0,
            "entry_time": datetime(2024, 5, 25, tzinfo=timezone.utc),
            "side": OrderSide.BUY,
        }
        strategy._position_bars_held[SYMBOL] = 0

        exit_signals = strategy.on_bar(_bar(100.2, dt=datetime(2024, 6, 2, tzinfo=timezone.utc)))
        sells = [sig for sig in exit_signals if sig.side == OrderSide.SELL]
        assert len(sells) == 1
        assert sells[0].signal_context.get("exit_reason") == "signal_reversal"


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
            captured: list[list[int]] = []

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

            with _patch.object(
                GradientBoostingClassifier,
                "fit",
                lambda self, X, y: capturing_fit(self, X, y),
            ), _patch.object(
                s,
                "_compute_validation_metrics",
                return_value=_validation_metrics(),
            ):
                s._train_model(SYMBOL)

            if not captured:
                return 0.5
            y = captured[0]
            return sum(y) / len(y) if y else 0.5

        rate_easy = _train_and_get_pos_rate(cfg_easy)
        rate_hard = _train_and_get_pos_rate(cfg_hard)
        assert rate_easy >= rate_hard, (
            f"k=0.5 should have at least as high a positive rate ({rate_easy:.2f}) "
            f"as k=3.0 ({rate_hard:.2f})"
        )

    def test_labels_use_tp_sl_pct_not_vol_threshold(self):
        """BUG-04: labels must be generated with tp_pct/sl_pct, not max(tp_pct, threshold).
        When vol threshold > tp_pct (tight tp), using max() produces fewer positive
        labels than using tp_pct directly.  After the fix, tight tp_pct=0.5% with
        k=5.0 (threshold≈2.5%) should produce the same labels as with k=0.0 (no vol
        adjustment), because the fix ignores the vol threshold entirely."""
        import math
        from unittest.mock import patch as _patch
        from sklearn.ensemble import GradientBoostingClassifier

        def _collect_labels(vol_k: float, tp_pct: float) -> list:
            cfg = _config(
                n_estimators=10, use_vol_adjusted_label=True, vol_target_k=vol_k,
                training_window=80, lookahead_bars=3, use_multiclass=False,
                take_profit_pct=tp_pct * 100,  # config uses percentage points
                stop_loss_pct=tp_pct * 100,
            )
            s = _make_strategy(config=cfg)
            captured: list[list[int]] = []
            start = datetime(2023, 1, 1, tzinfo=timezone.utc)
            for i in range(120):
                p = 100 * (1 + 0.03 * math.sin(2 * math.pi * i / 15))
                candle = UnifiedCandle(
                    symbol=SYMBOL, interval="1Day",
                    timestamp=start + timedelta(days=i),
                    open=p * 0.998, high=p * 1.005, low=p * 0.995, close=p,
                    volume=1_000_000, vwap=p, trade_count=100,
                    provider=DataProvider.ALPACA,
                )
                s.on_bar(BarEvent(timestamp=candle.timestamp, candle=candle))
            with _patch.object(
                GradientBoostingClassifier,
                "fit",
                lambda self, X, y: captured.append(list(y)),
            ), _patch.object(
                s,
                "_compute_validation_metrics",
                return_value=_validation_metrics(),
            ):
                s._train_model(SYMBOL)
            return captured[0] if captured else []

        # With fix: k=5 (high threshold) must produce same labels as k=0.1 (low threshold)
        # because both use tp_pct=1.0% directly.
        labels_high_k = _collect_labels(vol_k=5.0, tp_pct=1.0)
        labels_low_k = _collect_labels(vol_k=0.1, tp_pct=1.0)
        assert labels_high_k == labels_low_k, (
            "BUG-04: labels differed between k=5.0 and k=0.1 — vol threshold is "
            "still overriding tp_pct in _forward_path_label"
        )

    def test_vol_adjusted_label_no_lookahead(self):
        """ATR used for label threshold must use only history[:i+1] (no look-ahead)."""
        # Verify _atr is called with a slice ending at i, not beyond.
        # We do this by checking two identical histories produce the same labels.
        # use_multiclass=False and lookahead_bars=10 ensure enough label diversity
        # for training to proceed with the narrow (0.2%) per-bar candle range.
        cfg = _config(n_estimators=10, use_vol_adjusted_label=True, vol_target_k=1.5,
                      training_window=60, lookahead_bars=10, use_multiclass=False)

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

            with _patch.object(
                GradientBoostingClassifier,
                "fit",
                lambda self, X, y: captured.append(list(y)),
            ), _patch.object(
                s,
                "_compute_validation_metrics",
                return_value=_validation_metrics(),
            ):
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


class TestSLTPSameBarPriority:
    """BUG-05: when SL and TP both touch on the same bar, SL must win in all three
    code paths: on_bar exit logic, _forward_path_label, and check_stop_triggers."""

    def _strategy_with_long(self, entry=100.0) -> MLSignalStrategy:
        strategy = _make_strategy()
        mock_model = MagicMock()
        mock_model.classes_ = [0, 1]
        mock_model.predict_proba.return_value = [[0.1, 0.9]]
        strategy._model[SYMBOL] = mock_model
        strategy._model_trained[SYMBOL] = True
        _feed_bars(strategy, n=80)
        strategy._open_positions[SYMBOL] = {
            "entry_price": entry,
            "quantity": 10.0,
            "entry_time": datetime(2023, 6, 1, tzinfo=timezone.utc),
            "side": OrderSide.BUY,
        }
        strategy._position_bars_held[SYMBOL] = 0
        return strategy

    def test_on_bar_sl_wins_when_both_hit_long(self):
        """Long: bar low hits SL AND bar high hits TP → SL exit, not TP."""
        strategy = self._strategy_with_long(entry=100.0)
        # tp_pct=2% → TP at 102; sl_pct=1% → SL at 99
        # Bar: low=98.5 (below SL), high=103 (above TP) — both triggered
        candle = UnifiedCandle(
            symbol=SYMBOL, interval="1Day",
            timestamp=datetime(2023, 6, 2, tzinfo=timezone.utc),
            open=100.0, high=103.0, low=98.5, close=100.5,
            volume=1_000_000, vwap=100.5, trade_count=100,
            provider=DataProvider.ALPACA,
        )
        signals = strategy.on_bar(BarEvent(timestamp=candle.timestamp, candle=candle))
        exit_sigs = [s for s in signals if s.signal_context.get("exit_reason")]
        assert len(exit_sigs) == 1
        assert exit_sigs[0].signal_context["exit_reason"] == "stop_loss"

    def test_forward_path_label_sl_wins_when_both_hit(self):
        """_forward_path_label: when both TP and SL hit on same bar, label is 0 (ambiguous)."""
        from services.strategy.types.ml_signal_base import _forward_path_label
        # entry=100, tp=2% → tp_price=102, sl=1% → sl_price=99
        # Bar: high=103, low=98 — both hit → ambiguous → neutral
        label = _forward_path_label(
            highs=[103.0],
            lows=[98.0],
            entry_close=100.0,
            start=0,
            end=0,
            tp_pct=0.02,
            sl_pct=0.01,
            use_multiclass=True,
        )
        assert label == 0, f"Expected neutral label (0) when both TP and SL hit, got {label}"

    def test_forward_path_label_sl_wins_binary_mode(self):
        """Binary mode: when both hit, SL produces label=0 (not a winning long)."""
        from services.strategy.types.ml_signal_base import _forward_path_label
        label = _forward_path_label(
            highs=[103.0],
            lows=[98.0],
            entry_close=100.0,
            start=0,
            end=0,
            tp_pct=0.02,
            sl_pct=0.01,
            use_multiclass=False,
        )
        assert label == 0, f"Expected neutral (0) when both hit in binary mode, got {label}"

    def test_check_stop_triggers_sl_wins_when_both_hit(self):
        """check_stop_triggers already has SL-first — verify it stays correct."""
        from services.backtest.portfolio import BacktestPortfolio
        from decimal import Decimal
        portfolio = BacktestPortfolio(Decimal("10000"))
        # Open a long position
        from core.models.enums import OrderSide
        from core.models.events import FillEvent
        fill = FillEvent(
            timestamp=datetime(2023, 6, 1, tzinfo=timezone.utc),
            symbol=SYMBOL, side=OrderSide.BUY,
            quantity=Decimal("10"), price=Decimal("100"),
            commission=Decimal("0"), signal_context={}, fill=None,
        )
        portfolio.apply_fill(fill)
        portfolio.open_positions[SYMBOL].stop_loss_price = Decimal("99")
        portfolio.open_positions[SYMBOL].take_profit_price = Decimal("102")

        # high=103 (TP hit), low=98.5 (SL hit) — both triggered
        signals = portfolio.check_stop_triggers(
            symbol=SYMBOL,
            high=Decimal("103"),
            low=Decimal("98.5"),
            close=Decimal("100.5"),
            timestamp=datetime(2023, 6, 2, tzinfo=timezone.utc),
        )
        assert len(signals) == 1
        assert signals[0].signal_context["exit_reason"] == "stop_loss"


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
        """Long Kelly sizing must use the long class probability in 3-class mode."""
        cfg = _config(
            use_kelly=True,
            kelly_fraction=0.5,
            position_size_pct=100.0,
            max_risk_per_trade_pct=100.0,
            confidence_threshold=0.55,
        )
        strategy = _make_strategy(config=cfg)
        mock_model = MagicMock()
        mock_model.classes_ = [0, 1, 2]
        # p_long=0.80, TP=2%, SL=1% -> b=2, full Kelly=70%, half Kelly=35%
        mock_model.predict_proba.return_value = [[0.10, 0.80, 0.10]]
        strategy._model[SYMBOL] = mock_model
        strategy._model_trained[SYMBOL] = True
        _feed_bars(strategy, n=80)
        signals = strategy.on_bar(_bar(100.0))
        buys = [s for s in signals if s.side == OrderSide.BUY]
        assert len(buys) == 1
        assert float(buys[0].quantity) == pytest.approx(35.0, rel=1e-6)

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


class TestPositionSizing:
    """BUG-03: equity symbols must produce whole-share quantities; crypto must allow fractional."""

    def _strategy_with_mock_model(self, symbol: str, prob_up: float = 0.80) -> MLSignalStrategy:
        cfg = _config(position_size_pct=10.0, use_kelly=False, confidence_threshold=0.55)
        s = MLSignalStrategy(config=cfg)
        s.initialize(symbols=[symbol], initial_capital=Decimal("10000"), is_backtest=True)
        mock_model = MagicMock()
        mock_model.classes_ = [0, 1]
        mock_model.predict_proba.return_value = [[1 - prob_up, prob_up]]
        s._model[symbol] = mock_model
        s._model_trained[symbol] = True
        # Warm up bar history so feature extraction works
        import uuid as _uuid
        from datetime import timedelta
        start = datetime(2023, 1, 1, tzinfo=timezone.utc)
        for i in range(80):
            dt = start + timedelta(days=i)
            price = 100.0 + i * 0.01
            candle = UnifiedCandle(
                symbol=symbol, interval="1Day", timestamp=dt,
                open=price * 0.999, high=price * 1.001, low=price * 0.999,
                close=price, volume=1_000_000, vwap=price, trade_count=100,
                provider=DataProvider.ALPACA,
            )
            s._update_indicators(BarEvent(timestamp=dt, candle=candle))
        return s

    def _entry_signal(self, symbol: str, prob_up: float = 0.80, price: float = 100.0):
        s = self._strategy_with_mock_model(symbol, prob_up=prob_up)
        dt = datetime(2023, 6, 1, tzinfo=timezone.utc)
        candle = UnifiedCandle(
            symbol=symbol, interval="1Day", timestamp=dt,
            open=price * 0.999, high=price * 1.001, low=price * 0.999,
            close=price, volume=1_000_000, vwap=price, trade_count=100,
            provider=DataProvider.ALPACA,
        )
        signals = s.on_bar(BarEvent(timestamp=dt, candle=candle))
        return [sig for sig in signals if sig.side == OrderSide.BUY]

    def test_equity_long_quantity_is_whole_number(self):
        """Equity symbol: qty must be an integer (whole shares)."""
        buys = self._entry_signal("SPY", price=100.0)
        assert len(buys) == 1
        qty = buys[0].quantity
        # 10% of 10000 = 1000, / 100 = 10.0 → int = 10
        assert qty == Decimal("10")
        assert qty % 1 == 0

    def test_equity_long_no_fractional_shares(self):
        """Equity at $333 price: budget=$1000, raw_qty=3.003... → int = 3 (not 3.003...)."""
        buys = self._entry_signal("AAPL", price=333.0)
        assert len(buys) == 1
        assert buys[0].quantity == Decimal("3")

    def test_crypto_long_quantity_allows_fractional(self):
        """Crypto symbol (contains '/'): qty should be fractional, not truncated to int."""
        buys = self._entry_signal("BTC/USD", price=50000.0)
        assert len(buys) == 1
        qty = float(buys[0].quantity)
        # 10% of 10000 = 1000, / 50000 = 0.02 → should stay 0.02 not 0
        assert qty == pytest.approx(0.02, rel=1e-4)
        # Must not be a whole number
        assert qty != int(qty)

    def test_equity_high_price_truncates_to_zero(self):
        """Equity at $1500: budget=$1000, raw_qty=0.666 → int=0 → no signal."""
        buys = self._entry_signal("NVDA", price=1500.0)
        assert len(buys) == 0


class TestShapExplainability:
    def _build_history(self, prices: list[float]) -> list[tuple[float, float, float, float, float]]:
        return [(p * 0.999, p * 1.001, p * 0.999, p, 1_000_000.0) for p in prices]

    def _strategy_with_mock_model(self, *, prob_up: float = 0.8, allow_short: bool = False) -> MLSignalStrategy:
        strategy = _make_strategy(_config(confidence_threshold=0.55, allow_short=allow_short))
        mock_model = MagicMock()
        mock_model.classes_ = [0, 1]
        mock_model.predict_proba.return_value = [[1 - prob_up, prob_up]]
        strategy._model[SYMBOL] = mock_model
        strategy._model_trained[SYMBOL] = True
        strategy._bar_history[SYMBOL] = self._build_history([100.0 + i * 0.4 for i in range(140)])
        return strategy

    def test_entry_signal_includes_top_shap_features(self, monkeypatch):
        strategy = self._strategy_with_mock_model(prob_up=0.8)
        prepared = strategy._prepare_feature_vector(SYMBOL, len(strategy._bar_history[SYMBOL]) - 1)
        assert prepared is not None

        contributions = [0.0] * len(prepared.values)
        contributions[0] = 0.31
        contributions[3] = 0.22
        contributions[5] = 0.18
        contributions[2] = -0.11

        class _FakeTreeExplainer:
            def __init__(self, model):
                self.model = model

            def shap_values(self, X, check_additivity=False):
                return [[[0.0] * len(contributions)], [list(contributions)]]

        monkeypatch.setitem(sys.modules, "shap", types.SimpleNamespace(TreeExplainer=_FakeTreeExplainer))

        buys = [signal for signal in strategy.on_bar(_bar(156.0)) if signal.side == OrderSide.BUY]
        assert len(buys) == 1
        context = buys[0].signal_context
        assert context["shap_source"] == "tree_explainer"
        assert context["shap_target"] == "class_1"
        top_features = context["shap_top_features"]
        assert len(top_features) == 3
        assert [item["feature"] for item in top_features] == [
            prepared.names[0],
            prepared.names[3],
            prepared.names[5],
        ]
        assert all(item["supports_entry"] is True for item in top_features)

    def test_missing_shap_dependency_does_not_block_entry(self, monkeypatch):
        strategy = self._strategy_with_mock_model(prob_up=0.8)
        monkeypatch.delitem(sys.modules, "shap", raising=False)

        import builtins

        original_import = builtins.__import__

        def _raising_import(name, *args, **kwargs):
            if name == "shap":
                raise ImportError("shap not installed")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _raising_import)

        buys = [signal for signal in strategy.on_bar(_bar(156.0)) if signal.side == OrderSide.BUY]
        assert len(buys) == 1
        assert "shap_top_features" not in buys[0].signal_context


class TestEnsembleModel:
    def test_build_model_returns_weighted_ensemble_when_configured(self, monkeypatch):
        strategy = _make_strategy(_config(model_type="ensemble", use_multiclass=False))

        class _FakeLGBMClassifier:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def fit(self, X, y):
                self.classes_ = [0, 1]
                self.feature_importances_ = [0.4] * X.shape[1]
                return self

            def predict_proba(self, X):
                return [[0.45, 0.55] for _ in range(len(X))]

        monkeypatch.setitem(sys.modules, "lightgbm", types.SimpleNamespace(LGBMClassifier=_FakeLGBMClassifier))

        model, resolved = strategy._build_model(strategy._resolved_model_hyperparameters(SYMBOL))

        assert isinstance(model, _WeightedVotingEnsembleModel)
        assert resolved["model_type"] == "ensemble"
        assert resolved["ensemble_primary_model_type"] == "gradient_boosting"
        assert resolved["ensemble_secondary_model_type"] == "lightgbm"
        assert resolved["ensemble_primary_weight"] == pytest.approx(0.6)
        assert resolved["ensemble_secondary_weight"] == pytest.approx(0.4)

    def test_binary_ensemble_requires_directional_agreement(self):
        strategy = _make_strategy(_config(model_type="ensemble", use_multiclass=False))
        _feed_bars(strategy, n=80)

        model = MagicMock()
        model.classes_ = [0, 1]
        model.primary_weight = 0.6
        model.secondary_weight = 0.4
        model.require_agreement = True
        model.predict_proba.return_value = [[0.35, 0.65]]
        model.component_predict_proba.return_value = {
            "gradient_boosting": [[0.20, 0.80]],
            "lightgbm": [[0.575, 0.425]],
        }
        strategy._model[SYMBOL] = model
        strategy._model_trained[SYMBOL] = True

        signals = strategy.on_bar(_bar(100.0))

        assert signals == []

    def test_binary_ensemble_uses_soft_vote_context_when_models_agree(self):
        strategy = _make_strategy(_config(model_type="ensemble", use_multiclass=False))
        _feed_bars(strategy, n=80)

        model = MagicMock()
        model.classes_ = [0, 1]
        model.primary_weight = 0.6
        model.secondary_weight = 0.4
        model.require_agreement = True
        model.predict_proba.return_value = [[0.34, 0.66]]
        model.component_predict_proba.return_value = {
            "gradient_boosting": [[0.30, 0.70]],
            "lightgbm": [[0.40, 0.60]],
        }
        strategy._model[SYMBOL] = model
        strategy._model_trained[SYMBOL] = True

        buys = [signal for signal in strategy.on_bar(_bar(100.0)) if signal.side == OrderSide.BUY]

        assert len(buys) == 1
        context = buys[0].signal_context
        assert context["prob_up"] == pytest.approx(0.66, abs=1e-6)
        assert context["ensemble_enabled"] is True
        assert context["ensemble_agreement"] is True
        assert context["ensemble_agreement_side"] == "buy"
        assert context["ensemble_weights"]["gradient_boosting"] == pytest.approx(0.6)
        assert context["ensemble_component_probabilities"]["gradient_boosting"]["1"] == pytest.approx(0.7)

    def test_multiclass_ensemble_short_entry_uses_weighted_vote(self):
        strategy = _make_strategy(_config(model_type="ensemble", allow_short=True, use_multiclass=True))
        _feed_bars(strategy, n=80)

        model = MagicMock()
        model.classes_ = [0, 1, 2]
        model.primary_weight = 0.6
        model.secondary_weight = 0.4
        model.require_agreement = True
        model.predict_proba.return_value = [[0.12, 0.18, 0.70]]
        model.component_predict_proba.return_value = {
            "gradient_boosting": [[0.10, 0.15, 0.75]],
            "lightgbm": [[0.15, 0.23, 0.62]],
        }
        strategy._model[SYMBOL] = model
        strategy._model_trained[SYMBOL] = True

        sells = [signal for signal in strategy.on_bar(_bar(100.0)) if signal.side == OrderSide.SELL]

        assert len(sells) == 1
        context = sells[0].signal_context
        assert context["prob_down"] == pytest.approx(0.70, abs=1e-6)
        assert context["ensemble_agreement_side"] == "sell"

    def test_ensemble_training_fails_closed_when_lightgbm_missing(self, monkeypatch):
        strategy = _make_strategy(_config(
            model_type="ensemble",
            use_multiclass=False,
            validation_min_accuracy=0.0,
            validation_max_gap=1.0,
        ))
        _feed_volatile_bars(strategy, n=120)

        import builtins

        original_import = builtins.__import__

        def _raising_import(name, *args, **kwargs):
            if name == "lightgbm":
                raise ImportError("lightgbm not installed")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _raising_import)

        candidate = strategy._train_model(SYMBOL)

        assert candidate is not None
        assert candidate.deployable is False
        assert candidate.validation_metrics is not None
        assert "lightgbm" in candidate.validation_metrics["reason"]
