from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from core.models.entities import UnifiedCandle
from core.models.enums import DataProvider, OrderSide
from core.models.events import BarEvent
from services.strategy.types.sma_crossover import SMAcrossoverStrategy


SYMBOL = "AAPL"


def _bar(price: float, dt: datetime) -> BarEvent:
    candle = UnifiedCandle(
        symbol=SYMBOL,
        interval="5m",
        timestamp=dt,
        open=Decimal(str(price - 0.1)),
        high=Decimal(str(price + 0.5)),
        low=Decimal(str(price - 0.5)),
        close=Decimal(str(price)),
        volume=Decimal("100000"),
        provider=DataProvider.ALPACA,
    )
    return BarEvent(timestamp=dt, candle=candle)


def _strategy() -> SMAcrossoverStrategy:
    strategy = SMAcrossoverStrategy(config={
        "strategy_id": "sma_test",
        "fast_period": 3,
        "slow_period": 5,
        "position_size_pct": 10.0,
        "risk": {"atrPeriod": 3, "maxOpenPositions": 3},
        "exitRules": {
            "stopLoss": {"type": "atr_based", "atrMultiplier": 1.5},
            "takeProfit": {"value": 2.0},
            "trailingStop": {"enabled": True, "trailPercent": 0.5},
            "scaleOut": {
                "enabled": True,
                "quantityPercent": 50,
                "moveStopToBreakeven": True,
            },
        },
    })
    strategy.initialize([SYMBOL], Decimal("10000"), is_backtest=True)
    return strategy


def _warm_to_entry(strategy: SMAcrossoverStrategy) -> list:
    dt = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
    signals: list = []
    for idx, price in enumerate([100, 100, 100, 100, 100, 101, 102, 103, 104, 105]):
        signals = strategy.on_bar(_bar(price, dt + timedelta(minutes=5 * idx)))
        if signals:
            return signals
    return signals


def test_entry_signal_includes_explicit_tp_and_sl_prices():
    strategy = _strategy()
    signals = _warm_to_entry(strategy)
    buy_signal = next(sig for sig in signals if sig.side == OrderSide.BUY)

    assert buy_signal.signal_context["sl_price"] < float(buy_signal.signal_context["tp_price"])
    assert buy_signal.signal_context["tp_price"] > 0
    protection = buy_signal.signal_context["position_protection"]
    assert protection["scale_out_enabled"] is True
    assert protection["scale_out_fraction"] == 0.5


def test_check_exits_skips_take_profit_when_scale_out_is_managed():
    strategy = _strategy()
    pos = {
        "entry_price": 100.0,
        "quantity": 10.0,
        "entry_time": datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc),
        "side": OrderSide.BUY,
        "scale_out_enabled": True,
    }

    reason = strategy._check_exits(SYMBOL, 103.0, pos, datetime(2024, 6, 1, 13, 0, tzinfo=timezone.utc))
    assert reason is None
