"""Tests for built-in technical indicators — SMA, EMA, RSI, ATR."""
from __future__ import annotations

import pytest

from services.strategy.base import ATR, EMA, RSI, SMA


class TestSMA:
    def test_not_ready_before_period(self):
        sma = SMA(period=3)
        sma.update(10.0)
        sma.update(20.0)
        assert not sma.ready
        assert sma.value is None

    def test_ready_at_period(self):
        sma = SMA(period=3)
        for v in [10.0, 20.0, 30.0]:
            sma.update(v)
        assert sma.ready
        assert sma.value == pytest.approx(20.0)

    def test_rolling_window_drops_old_values(self):
        sma = SMA(period=3)
        for v in [10.0, 20.0, 30.0, 40.0]:
            sma.update(v)
        # Window is [20, 30, 40]
        assert sma.value == pytest.approx(30.0)

    def test_single_value_period(self):
        sma = SMA(period=1)
        sma.update(42.0)
        assert sma.ready
        assert sma.value == pytest.approx(42.0)


class TestEMA:
    def test_not_ready_before_period(self):
        ema = EMA(period=5)
        for _ in range(4):
            ema.update(10.0)
        assert not ema.ready
        assert ema.value is None

    def test_ready_at_period(self):
        ema = EMA(period=3)
        for v in [10.0, 20.0, 30.0]:
            ema.update(v)
        assert ema.ready
        assert ema.value is not None

    def test_ema_converges_to_constant_series(self):
        ema = EMA(period=3)
        for _ in range(50):
            ema.update(100.0)
        # EMA of a constant series converges to that constant
        assert ema.value == pytest.approx(100.0, abs=0.001)

    def test_ema_first_value_seeds(self):
        ema = EMA(period=3)
        ema.update(100.0)
        # Before period is reached _ema is seeded with first value
        assert ema._ema == pytest.approx(100.0)

    def test_k_factor(self):
        ema = EMA(period=9)
        expected_k = 2 / (9 + 1)
        assert ema._k == pytest.approx(expected_k)


class TestRSI:
    def test_not_ready_before_period(self):
        rsi = RSI(period=14)
        for i in range(13):
            rsi.update(float(100 + i))
        assert not rsi.ready
        assert rsi.value is None

    def test_ready_at_period(self):
        rsi = RSI(period=14)
        for i in range(14):
            rsi.update(float(100 + i))
        assert rsi.ready

    def test_all_gains_returns_100(self):
        rsi = RSI(period=3)
        for v in [10.0, 20.0, 30.0, 40.0]:
            rsi.update(v)
        assert rsi.value == pytest.approx(100.0)

    def test_all_losses_returns_0(self):
        rsi = RSI(period=3)
        for v in [40.0, 30.0, 20.0, 10.0]:
            rsi.update(v)
        assert rsi.value == pytest.approx(0.0)

    def test_mixed_gives_50_ish(self):
        rsi = RSI(period=2)
        # Alternating equal up/down movements → RSI ≈ 50
        prices = [100.0, 101.0, 100.0, 101.0, 100.0]
        for p in prices:
            rsi.update(p)
        assert rsi.ready
        assert 40.0 < rsi.value < 60.0

    def test_first_update_no_prev_close(self):
        rsi = RSI(period=3)
        rsi.update(100.0)  # first update — no prev_close, no change recorded
        assert rsi._count == 0

    def test_smoothing_after_period(self):
        rsi = RSI(period=2)
        # Feed 3 updates to get past period, then one more to trigger smoothing path
        for v in [100.0, 105.0, 103.0, 108.0]:
            rsi.update(v)
        assert rsi.ready
        assert rsi.value is not None


class TestATR:
    def test_not_ready_before_period(self):
        atr = ATR(period=3)
        atr.update(high=101.0, low=99.0, close=100.0)
        atr.update(high=102.0, low=100.0, close=101.0)
        assert not atr.ready
        assert atr.value is None

    def test_ready_at_period(self):
        atr = ATR(period=3)
        for i in range(3):
            atr.update(high=101.0 + i, low=99.0 + i, close=100.0 + i)
        assert atr.ready
        assert atr.value is not None
        assert atr.value > 0

    def test_first_update_no_prev_close(self):
        atr = ATR(period=2)
        # First update: true range = high - low (no prev close)
        atr.update(high=105.0, low=95.0, close=100.0)
        assert len(atr._trs) == 1
        assert atr._trs[0] == pytest.approx(10.0)

    def test_tr_uses_prev_close(self):
        atr = ATR(period=3)
        # Gap up: prev close=100, next bar low=102, high=110
        # TR = max(110-102, abs(110-100), abs(102-100)) = max(8, 10, 2) = 10
        atr.update(high=100.0, low=98.0, close=100.0)
        atr.update(high=110.0, low=102.0, close=105.0)
        assert atr._trs[-1] == pytest.approx(10.0)

    def test_smoothing_after_period(self):
        atr = ATR(period=2)
        for i in range(4):
            atr.update(high=101.0 + i, low=99.0 + i, close=100.0 + i)
        assert atr.ready
        assert atr.value > 0
