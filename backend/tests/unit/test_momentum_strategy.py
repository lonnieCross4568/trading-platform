from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

from core.models.entities import UnifiedCandle
from core.models.enums import DataProvider, OrderSide
from core.models.events import BarEvent, FillEvent
from services.strategy.loader import get_strategy_class
from services.strategy.types.momentum import MomentumStrategy


SYMBOLS = ["AAPL", "MSFT", "NVDA", "AMZN"]


def _cfg(**overrides) -> dict:
    config = {
        "strategy_id": "momentum_test",
        "lookback_months": 3,
        "skip_recent_months": 1,
        "top_quantile": 0.25,
        "min_universe_size": 4,
        "risk": {
            "maxOpenPositions": 1,
            "maxPositionPercentOfAccount": 25.0,
            "sizingMethod": "equal_weight",
        },
        "universe": {
            "maxConcurrentSymbols": 1,
        },
    }
    config.update(overrides)
    return config


def _make_strategy(**overrides) -> MomentumStrategy:
    strategy = MomentumStrategy(config=_cfg(**overrides))
    strategy.initialize(
        symbols=SYMBOLS,
        initial_capital=Decimal("10000"),
        is_backtest=True,
    )
    return strategy


def _month_timestamp(month_offset: int, *, day: int = 2) -> datetime:
    total_months = 2023 * 12 + month_offset
    year = total_months // 12
    month = total_months % 12 + 1
    return datetime(year, month, day, 15, 0, tzinfo=timezone.utc)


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


def _feed_snapshot(strategy: MomentumStrategy, prices: dict[str, float], ts: datetime):
    signals = []
    for symbol in SYMBOLS:
        signals = strategy.on_bar(_bar(symbol, prices[symbol], ts))
    return signals


def _fill(strategy: MomentumStrategy, symbol: str, side: OrderSide, qty: Decimal, price: float, ts: datetime) -> None:
    strategy.on_fill(
        FillEvent(
            timestamp=ts,
            symbol=symbol,
            side=side,
            quantity=qty,
            price=Decimal(str(price)),
            commission=Decimal("0"),
            signal_context={},
        )
    )


class TestMomentumStrategy:
    def test_loader_registers_momentum_strategy(self):
        assert get_strategy_class("momentum") is MomentumStrategy

    def test_requires_complete_snapshot_and_enough_history(self):
        strategy = _make_strategy()
        prices_by_month = [
            {"AAPL": 100, "MSFT": 100, "NVDA": 100, "AMZN": 100},
            {"AAPL": 110, "MSFT": 102, "NVDA": 101, "AMZN": 99},
            {"AAPL": 120, "MSFT": 104, "NVDA": 102, "AMZN": 98},
            {"AAPL": 130, "MSFT": 106, "NVDA": 103, "AMZN": 97},
            {"AAPL": 130, "MSFT": 150, "NVDA": 103, "AMZN": 97},
            {"AAPL": 130, "MSFT": 170, "NVDA": 103, "AMZN": 97},
        ]

        for month_offset, prices in enumerate(prices_by_month[:5]):
            assert _feed_snapshot(strategy, prices, _month_timestamp(month_offset)) == []

        rebalance_ts = _month_timestamp(5)
        assert strategy.on_bar(_bar("AAPL", 130, rebalance_ts)) == []
        assert strategy.on_bar(_bar("MSFT", 170, rebalance_ts)) == []
        assert strategy.on_bar(_bar("NVDA", 103, rebalance_ts)) == []

        signals = strategy.on_bar(_bar("AMZN", 97, rebalance_ts))
        assert len(signals) == 1
        assert signals[0].symbol == "AAPL"
        assert signals[0].side == OrderSide.BUY
        assert signals[0].signal_context["entry_reason"] == "momentum_top_quantile"
        assert signals[0].signal_context["momentum_rank"] == 1
        assert signals[0].signal_context["momentum_universe_size"] == 4

    def test_rebalance_defers_replacement_entries_until_after_exits(self):
        strategy = _make_strategy()
        monthly_prices = [
            {"AAPL": 100, "MSFT": 100, "NVDA": 100, "AMZN": 100},
            {"AAPL": 110, "MSFT": 102, "NVDA": 101, "AMZN": 99},
            {"AAPL": 120, "MSFT": 104, "NVDA": 102, "AMZN": 98},
            {"AAPL": 130, "MSFT": 106, "NVDA": 103, "AMZN": 97},
            {"AAPL": 130, "MSFT": 150, "NVDA": 103, "AMZN": 97},
            {"AAPL": 130, "MSFT": 170, "NVDA": 103, "AMZN": 97},
            {"AAPL": 130, "MSFT": 190, "NVDA": 103, "AMZN": 97},
        ]

        for month_offset, prices in enumerate(monthly_prices[:5]):
            assert _feed_snapshot(strategy, prices, _month_timestamp(month_offset)) == []

        entry_ts = _month_timestamp(5)
        entry_signals = _feed_snapshot(strategy, monthly_prices[5], entry_ts)
        assert len(entry_signals) == 1
        entry_signal = entry_signals[0]
        assert entry_signal.symbol == "AAPL"
        assert entry_signal.side == OrderSide.BUY
        _fill(strategy, "AAPL", OrderSide.BUY, entry_signal.quantity, 130.0, entry_ts)

        rotate_ts = _month_timestamp(6)
        rotate_signals = _feed_snapshot(strategy, monthly_prices[6], rotate_ts)
        assert len(rotate_signals) == 1
        assert rotate_signals[0].symbol == "AAPL"
        assert rotate_signals[0].side == OrderSide.SELL
        assert rotate_signals[0].signal_context["exit_reason"] == "momentum_rebalance"
        _fill(strategy, "AAPL", OrderSide.SELL, rotate_signals[0].quantity, 130.0, rotate_ts)

        deferred_entry_ts = _month_timestamp(6, day=10)
        deferred_prices = {"AAPL": 131, "MSFT": 191, "NVDA": 103, "AMZN": 97}
        deferred_signals = _feed_snapshot(strategy, deferred_prices, deferred_entry_ts)
        assert len(deferred_signals) == 1
        assert deferred_signals[0].symbol == "MSFT"
        assert deferred_signals[0].side == OrderSide.BUY
        assert deferred_signals[0].signal_context["momentum_rank"] == 1
