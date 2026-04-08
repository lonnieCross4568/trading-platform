from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from core.models.entities import UnifiedCandle
from core.models.enums import DataProvider, OrderSide
from core.models.events import BarEvent, FillEvent
from services.strategy.loader import get_strategy_class
from services.strategy.types.pairs_trading import PairsTradingStrategy


LEFT = "AAPL"
RIGHT = "MSFT"
SYMBOLS = [LEFT, RIGHT]


def _cfg(**overrides) -> dict:
    config = {
        "strategy_id": "pairs_test",
        "pair_definitions": [{"left": LEFT, "right": RIGHT}],
        "lookback_bars": 20,
        "entry_zscore": 2.0,
        "exit_zscore": 0.75,
        "stop_zscore": 4.0,
        "min_correlation": 0.2,
        "min_return_correlation": 0.0,
        "max_half_life_bars": 20,
        "min_zero_crossings": 2,
        "max_hold_bars": 8,
        "position_size_pct": 10.0,
        "min_hedge_ratio": 0.25,
        "max_hedge_ratio": 3.0,
        "allow_long_spread": True,
        "allow_short_spread": True,
        "max_pair_positions": 1,
        "risk": {
            "maxOpenPositions": 2,
        },
        "universe": {
            "maxConcurrentSymbols": 2,
        },
    }
    config.update(overrides)
    return config


def _make_strategy(**overrides) -> PairsTradingStrategy:
    strategy = PairsTradingStrategy(config=_cfg(**overrides))
    strategy.initialize(
        symbols=SYMBOLS,
        initial_capital=Decimal("10000"),
        is_backtest=True,
    )
    return strategy


def _bar(symbol: str, close: float, ts: datetime) -> BarEvent:
    candle = UnifiedCandle(
        symbol=symbol,
        interval="1d",
        timestamp=ts,
        open=Decimal(str(close)),
        high=Decimal(str(close * 1.01)),
        low=Decimal(str(close * 0.99)),
        close=Decimal(str(close)),
        volume=Decimal("1000000"),
        provider=DataProvider.ALPACA,
    )
    return BarEvent(timestamp=ts, candle=candle)


def _feed_snapshot(
    strategy: PairsTradingStrategy,
    *,
    left_close: float,
    right_close: float,
    ts: datetime,
):
    assert strategy.on_bar(_bar(LEFT, left_close, ts)) == []
    return strategy.on_bar(_bar(RIGHT, right_close, ts))


def _fill(strategy: PairsTradingStrategy, signal, *, price: float, ts: datetime) -> None:
    strategy.on_fill(
        FillEvent(
            timestamp=ts,
            symbol=signal.symbol,
            side=signal.side,
            quantity=signal.quantity,
            price=Decimal(str(price)),
            commission=Decimal("0"),
            signal_context=signal.signal_context,
        )
    )


def _prime_history(strategy: PairsTradingStrategy, *, start: datetime, lookback: int = 20) -> datetime:
    noise_pattern = [-0.2, 0.15, -0.1, 0.05]
    current_ts = start
    for idx in range(lookback):
        right_close = 100.0 + idx * 0.4
        left_close = right_close + 10.0 + noise_pattern[idx % len(noise_pattern)]
        assert _feed_snapshot(
            strategy,
            left_close=left_close,
            right_close=right_close,
            ts=current_ts,
        ) == []
        current_ts += timedelta(days=1)
    return current_ts


class TestPairsTradingStrategy:
    def test_loader_registers_pairs_trading_strategy(self):
        assert get_strategy_class("pairs_trading") is PairsTradingStrategy

    def test_requires_aligned_pair_history_before_signaling(self):
        strategy = _make_strategy(lookback_bars=5)
        start = datetime(2024, 1, 2, tzinfo=timezone.utc)

        for idx in range(5):
            signals = _feed_snapshot(
                strategy,
                left_close=110.0 + idx,
                right_close=100.0 + idx,
                ts=start + timedelta(days=idx),
            )
            assert signals == []

    def test_enters_short_spread_when_zscore_is_high(self):
        strategy = _make_strategy()
        next_ts = _prime_history(strategy, start=datetime(2024, 1, 2, tzinfo=timezone.utc))

        signals = _feed_snapshot(
            strategy,
            left_close=124.8,
            right_close=110.0,
            ts=next_ts,
        )

        assert len(signals) == 2
        left_signal = next(signal for signal in signals if signal.symbol == LEFT)
        right_signal = next(signal for signal in signals if signal.symbol == RIGHT)
        assert left_signal.side == OrderSide.SELL
        assert right_signal.side == OrderSide.BUY
        assert left_signal.signal_context["pair_id"] == f"{LEFT}__{RIGHT}"
        assert left_signal.signal_context["pair_direction"] == "short_spread"
        assert abs(float(left_signal.signal_context["pair_spread_zscore"])) >= 2.0
        assert "pair_return_correlation" in left_signal.signal_context
        assert "pair_spread_half_life_bars" in left_signal.signal_context
        assert "pair_spread_zero_crossings" in left_signal.signal_context
        assert "position_protection" not in left_signal.signal_context

    def test_exits_both_legs_when_spread_reverts(self):
        strategy = _make_strategy()
        next_ts = _prime_history(strategy, start=datetime(2024, 1, 2, tzinfo=timezone.utc))
        entry_signals = _feed_snapshot(
            strategy,
            left_close=124.8,
            right_close=110.0,
            ts=next_ts,
        )

        _fill(strategy, next(signal for signal in entry_signals if signal.symbol == LEFT), price=124.8, ts=next_ts)
        _fill(strategy, next(signal for signal in entry_signals if signal.symbol == RIGHT), price=110.0, ts=next_ts)

        exit_signals = _feed_snapshot(
            strategy,
            left_close=119.6,
            right_close=108.4,
            ts=next_ts + timedelta(days=1),
        )

        assert len(exit_signals) == 2
        left_exit = next(signal for signal in exit_signals if signal.symbol == LEFT)
        right_exit = next(signal for signal in exit_signals if signal.symbol == RIGHT)
        assert left_exit.side == OrderSide.BUY
        assert right_exit.side == OrderSide.SELL
        assert left_exit.signal_context["exit_reason"] == "spread_reversion"
        assert right_exit.signal_context["pair_action"] == "exit"

    def test_flattens_partial_pair_if_only_one_leg_fills(self):
        strategy = _make_strategy()
        next_ts = _prime_history(strategy, start=datetime(2024, 1, 2, tzinfo=timezone.utc))
        entry_signals = _feed_snapshot(
            strategy,
            left_close=124.8,
            right_close=110.0,
            ts=next_ts,
        )

        left_entry = next(signal for signal in entry_signals if signal.symbol == LEFT)
        _fill(strategy, left_entry, price=124.8, ts=next_ts)

        cleanup_signals = _feed_snapshot(
            strategy,
            left_close=123.5,
            right_close=109.5,
            ts=next_ts + timedelta(days=1),
        )

        assert len(cleanup_signals) == 1
        cleanup = cleanup_signals[0]
        assert cleanup.symbol == LEFT
        assert cleanup.side == OrderSide.BUY
        assert cleanup.signal_context["exit_reason"] == "pair_entry_incomplete"

    def test_builds_pair_from_two_symbol_universe_when_pair_definitions_missing(self):
        strategy = PairsTradingStrategy(config={
            "strategy_id": "pairs_fallback",
            "lookback_bars": 20,
            "entry_zscore": 2.0,
        })
        strategy.initialize(
            symbols=SYMBOLS,
            initial_capital=Decimal("10000"),
            is_backtest=True,
        )

        assert len(strategy._pairs) == 1
        assert strategy._pairs[0].left == LEFT
        assert strategy._pairs[0].right == RIGHT

    def test_symbol_limits_map_to_pair_capacity(self):
        strategy = _make_strategy(
            max_pair_positions=None,
            risk={"maxOpenPositions": 4},
            universe={"maxConcurrentSymbols": 6},
        )

        assert strategy._resolved_max_pair_positions() == 2

    def test_rejects_trending_spread_regime_even_when_zscore_is_large(self):
        strategy = _make_strategy(
            lookback_bars=12,
            entry_zscore=1.5,
            min_return_correlation=0.0,
            min_zero_crossings=2,
            max_half_life_bars=50,
        )
        start = datetime(2024, 1, 2, tzinfo=timezone.utc)

        current_ts = start
        for idx in range(12):
            right_close = 100.0 + idx * 0.3
            left_close = right_close + 5.0 + idx * 0.7
            assert _feed_snapshot(
                strategy,
                left_close=left_close,
                right_close=right_close,
                ts=current_ts,
            ) == []
            current_ts += timedelta(days=1)

        signals = _feed_snapshot(
            strategy,
            left_close=118.5,
            right_close=103.8,
            ts=current_ts,
        )

        assert signals == []
