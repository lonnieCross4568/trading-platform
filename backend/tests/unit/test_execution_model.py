"""Comprehensive tests for the backtest execution model — every branch covered."""
from __future__ import annotations

import pytest
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock

from services.backtest.execution_model import ExecutionModel, ExecutionModelConfig
from core.models.entities import UnifiedCandle
from core.models.enums import DataProvider, OrderSide, OrderType
from core.models.events import BarEvent, SignalEvent


# ── Helpers ───────────────────────────────────────────────────────────────────

TS = datetime(2024, 3, 15, 14, 30, tzinfo=timezone.utc)


def bar(symbol="AAPL", close=100.0, volume=100_000, high=None, low=None) -> BarEvent:
    c = UnifiedCandle(
        symbol=symbol, interval="5m",
        open=Decimal(str(close)),
        high=Decimal(str(high or close + 0.5)),
        low=Decimal(str(low or close - 0.5)),
        close=Decimal(str(close)),
        volume=Decimal(str(volume)),
        timestamp=TS, provider=DataProvider.ALPACA,
    )
    return BarEvent(timestamp=TS, candle=c)


def signal(symbol="AAPL", side=OrderSide.BUY, qty=100, order_type=OrderType.MARKET, limit=None, context=None) -> SignalEvent:
    return SignalEvent(
        timestamp=TS, symbol=symbol,
        side=side, order_type=order_type,
        quantity=Decimal(str(qty)),
        limit_price=Decimal(str(limit)) if limit else None,
        strategy_id="test",
        signal_context=dict(context or {}),
    )


def portfolio(cash=100_000, positions=None):
    p = MagicMock()
    p.cash = Decimal(str(cash))
    p.open_positions = positions or {}
    p.last_prices = {}
    p.get_symbol_exposure.return_value = Decimal("0")
    p.get_sector_exposure.return_value = Decimal("0")
    return p


# ── Market Order Tests ────────────────────────────────────────────────────────

class TestMarketOrders:
    def test_buy_slippage_increases_price(self):
        model = ExecutionModel(ExecutionModelConfig(slippage_fixed_bps=10.0))
        fills = model.process_signal(signal(), portfolio(), bar(close=100.0), TS)
        assert len(fills) == 1
        assert float(fills[0].price) > 100.0

    def test_sell_slippage_decreases_price(self):
        model = ExecutionModel(ExecutionModelConfig(slippage_fixed_bps=10.0))
        fills = model.process_signal(signal(side=OrderSide.SELL), portfolio(), bar(close=100.0), TS)
        assert len(fills) == 1
        assert float(fills[0].price) < 100.0

    def test_zero_volume_rejected(self):
        model = ExecutionModel(ExecutionModelConfig(reject_zero_volume=True))
        fills = model.process_signal(signal(), portfolio(), bar(volume=0), TS)
        assert fills == []

    def test_no_bar_returns_empty(self):
        model = ExecutionModel(ExecutionModelConfig())
        fills = model.process_signal(signal(), portfolio(), None, TS)
        assert fills == []

    def test_exit_without_bar_uses_last_price(self):
        model = ExecutionModel(ExecutionModelConfig(
            fee_model="zero",
            slippage_fixed_bps=0,
            equity_slippage_bps=0,
        ))
        p = portfolio()
        p.last_prices = {"AAPL": Decimal("101.25")}
        sig = SignalEvent(
            timestamp=TS,
            symbol="AAPL",
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            quantity=Decimal("10"),
            strategy_id="test",
            signal_context={"exit_reason": "eod_force_close"},
        )
        fills = model.process_signal(sig, p, None, TS)
        assert len(fills) == 1
        assert fills[0].price == Decimal("101.25")

    def test_buy_exit_not_blocked_by_zero_cash(self):
        model = ExecutionModel(ExecutionModelConfig(
            fee_model="zero",
            slippage_fixed_bps=0,
            equity_slippage_bps=0,
        ))
        short_pos = MagicMock()
        short_pos.quantity = Decimal("10")
        short_pos.is_short = True
        fills = model.process_signal(
            SignalEvent(
                timestamp=TS,
                symbol="AAPL",
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                quantity=Decimal("10"),
                strategy_id="test",
                signal_context={"exit_reason": "stop_loss"},
            ),
            portfolio(cash=0, positions={"AAPL": short_pos}),
            bar(close=100.0, volume=1000),
            TS,
        )
        assert len(fills) == 1
        assert fills[0].quantity == Decimal("10")

    def test_exit_ignores_zero_volume_bar(self):
        model = ExecutionModel(ExecutionModelConfig(
            fee_model="zero",
            slippage_fixed_bps=0,
            equity_slippage_bps=0,
            reject_zero_volume=True,
        ))
        long_pos = MagicMock()
        long_pos.quantity = Decimal("10")
        long_pos.is_short = False
        fills = model.process_signal(
            SignalEvent(
                timestamp=TS,
                symbol="AAPL",
                side=OrderSide.SELL,
                order_type=OrderType.MARKET,
                quantity=Decimal("10"),
                strategy_id="test",
                signal_context={"exit_reason": "eod_force_close"},
            ),
            portfolio(positions={"AAPL": long_pos}),
            bar(close=100.0, volume=0),
            TS,
        )
        assert len(fills) == 1
        assert fills[0].quantity == Decimal("10")

    def test_insufficient_cash_reduces_qty(self):
        model = ExecutionModel(ExecutionModelConfig(slippage_fixed_bps=0, fee_model="zero"))
        # $500 cash, $100 per share → max 5 full shares (equity rounds to whole shares)
        fills = model.process_signal(
            signal(qty=10),
            portfolio(cash=500),
            bar(close=100.0, volume=1_000_000),
            TS,
        )
        assert len(fills) == 1
        # Reduced to what $500 can buy
        assert float(fills[0].quantity) < 10

    def test_zero_cash_returns_empty(self):
        model = ExecutionModel(ExecutionModelConfig(slippage_fixed_bps=0, fee_model="zero"))
        fills = model.process_signal(signal(qty=1), portfolio(cash=0), bar(close=100.0), TS)
        assert fills == []

    def test_partial_fill_when_order_exceeds_volume(self):
        """Order > max_order_volume_pct triggers potential partial fill."""
        import random
        random.seed(42)
        model = ExecutionModel(ExecutionModelConfig(
            max_order_volume_pct=5.0,
            partial_fill_enabled=True,
            partial_fill_probability=1.0,  # Always partial fill
        ))
        # 1000 shares > 5% of 10000 volume (500 max)
        fills = model.process_signal(signal(qty=1000), portfolio(), bar(volume=10_000), TS)
        if fills:
            assert float(fills[0].quantity) <= 1000

    def test_crypto_partial_fill_respects_fractional_quantity(self):
        model = ExecutionModel(ExecutionModelConfig(
            max_order_volume_pct=10.0,
            partial_fill_enabled=True,
            partial_fill_probability=1.0,
            fee_model="zero",
            equity_slippage_bps=0,
            crypto_slippage_bps=0,
        ))

        fills = model.process_signal(
            signal(symbol="BTC/USD", qty=1.0),
            portfolio(cash=100_000),
            bar(symbol="BTC/USD", close=50_000.0, volume=0.02),
            TS,
        )

        assert len(fills) == 1
        assert Decimal("0") < fills[0].quantity < Decimal("1")

    def test_order_capped_at_max_volume_no_partial(self):
        model = ExecutionModel(ExecutionModelConfig(
            max_order_volume_pct=10.0,
            partial_fill_enabled=False,
        ))
        fills = model.process_signal(signal(qty=100_000), portfolio(), bar(volume=100), TS)
        if fills:
            assert float(fills[0].quantity) <= 10  # 10% of 100

    def test_latency_added_to_fill_timestamp(self):
        model = ExecutionModel(ExecutionModelConfig(simulated_latency_ms=100, fee_model="zero"))
        fills = model.process_signal(signal(), portfolio(), bar(), TS)
        assert len(fills) == 1
        # FillEvent.__post_init__ strips tzinfo → compare against naive TS
        ts_naive = TS.replace(tzinfo=None)
        diff = (fills[0].timestamp - ts_naive).total_seconds() * 1000
        assert diff == pytest.approx(100, abs=1)

    def test_fill_event_fields(self):
        model = ExecutionModel(ExecutionModelConfig(fee_model="zero", slippage_fixed_bps=0))
        fills = model.process_signal(signal(side=OrderSide.BUY, qty=50), portfolio(), bar(close=200.0), TS)
        f = fills[0]
        assert f.symbol == "AAPL"
        assert f.side == OrderSide.BUY
        assert f.quantity == Decimal("50")
        assert f.commission == Decimal("0")

    def test_market_fill_records_reference_price_and_slippage_bps(self):
        model = ExecutionModel(ExecutionModelConfig(
            fee_model="zero",
            slippage_fixed_bps=12.0,
            equity_half_spread_bps=3.0,
        ))
        fills = model.process_signal(signal(side=OrderSide.BUY, qty=10), portfolio(), bar(close=100.0), TS)
        fill = fills[0]
        assert fill.signal_context["expected_fill_price"] == pytest.approx(100.0)
        assert fill.signal_context["fill_model"] == "market"
        assert fill.signal_context["fill_reference_source"] == "bar_close"
        assert fill.signal_context["fill_slippage_bps"] == pytest.approx(15.0)
        assert fill.signal_context["expected_model_slippage_bps"] == pytest.approx(15.0)
        assert fill.signal_context["actual_fill_slippage_bps"] == pytest.approx(15.0)

    def test_pair_entry_batch_scales_to_weakest_leg(self):
        model = ExecutionModel(ExecutionModelConfig(
            max_order_volume_pct=10.0,
            partial_fill_enabled=False,
            fee_model="zero",
            equity_slippage_bps=0,
            crypto_slippage_bps=0,
        ))

        fills = model.process_pair_entry_signals(
            signals=[
                signal(
                    symbol="BTC/USD",
                    side=OrderSide.BUY,
                    qty=0.01,
                    context={"pair_id": "BTC/USD__ETH/USD", "pair_action": "entry"},
                ),
                signal(
                    symbol="ETH/USD",
                    side=OrderSide.SELL,
                    qty=10,
                    context={"pair_id": "BTC/USD__ETH/USD", "pair_action": "entry"},
                ),
            ],
            portfolio=portfolio(cash=100_000),
            current_bars={
                "BTC/USD": bar(symbol="BTC/USD", close=50_000.0, volume=1.0),
                "ETH/USD": bar(symbol="ETH/USD", close=3_000.0, volume=10.0),
            },
            timestamp=TS,
        )

        assert len(fills) == 2
        fills_by_symbol = {fill.symbol: fill for fill in fills}
        assert fills_by_symbol["BTC/USD"].quantity == Decimal("0.001")
        assert fills_by_symbol["ETH/USD"].quantity == Decimal("1.00000000")
        assert fills_by_symbol["BTC/USD"].signal_context["pair_fill_ratio"] == pytest.approx(0.1)
        assert fills_by_symbol["ETH/USD"].signal_context["pair_fill_ratio"] == pytest.approx(0.1)


# ── Limit Order Tests ─────────────────────────────────────────────────────────

class TestLimitOrders:
    def test_buy_limit_fills_when_low_touches(self):
        model = ExecutionModel(ExecutionModelConfig(fee_model="zero"))
        sig = signal(order_type=OrderType.LIMIT, limit=99.0)
        fills = model.process_signal(sig, portfolio(), bar(close=100.0, low=98.5), TS)
        assert len(fills) == 1
        assert fills[0].price == Decimal("99.0")

    def test_buy_limit_no_fill_when_low_above(self):
        model = ExecutionModel(ExecutionModelConfig())
        sig = signal(order_type=OrderType.LIMIT, limit=97.0)
        fills = model.process_signal(sig, portfolio(), bar(close=100.0, low=99.0), TS)
        assert fills == []

    def test_sell_limit_fills_when_high_touches(self):
        model = ExecutionModel(ExecutionModelConfig(fee_model="zero"))
        sig = signal(side=OrderSide.SELL, order_type=OrderType.LIMIT, limit=101.0)
        fills = model.process_signal(sig, portfolio(), bar(close=100.0, high=101.5), TS)
        assert len(fills) == 1
        assert fills[0].price == Decimal("101.0")

    def test_sell_limit_no_fill_when_high_below(self):
        model = ExecutionModel(ExecutionModelConfig())
        sig = signal(side=OrderSide.SELL, order_type=OrderType.LIMIT, limit=105.0)
        fills = model.process_signal(sig, portfolio(), bar(close=100.0, high=102.0), TS)
        assert fills == []

    def test_limit_order_without_limit_price_returns_empty(self):
        model = ExecutionModel(ExecutionModelConfig())
        sig = SignalEvent(
            timestamp=TS, symbol="AAPL", side=OrderSide.BUY,
            order_type=OrderType.LIMIT, quantity=Decimal("100"),
            strategy_id="t",
        )
        fills = model.process_signal(sig, portfolio(), bar(), TS)
        assert fills == []

    def test_limit_no_bar_returns_empty(self):
        model = ExecutionModel(ExecutionModelConfig())
        sig = signal(order_type=OrderType.LIMIT, limit=99.0)
        fills = model.process_signal(sig, portfolio(), None, TS)
        assert fills == []

    def test_limit_maker_fee_applied(self):
        model = ExecutionModel(ExecutionModelConfig(
            fee_model="maker_taker",
            maker_fee_bps=5.0,
        ))
        sig = signal(order_type=OrderType.LIMIT, limit=99.0, qty=100)
        fills = model.process_signal(sig, portfolio(), bar(low=98.0), TS)
        assert len(fills) == 1
        # 5bps on 100 * $99 = $49.50 * 0.0005 = ~$0.247
        assert float(fills[0].commission) > 0

    def test_limit_fill_records_zero_slippage_bps(self):
        model = ExecutionModel(ExecutionModelConfig(fee_model="zero"))
        fills = model.process_signal(
            signal(order_type=OrderType.LIMIT, limit=99.0, qty=10),
            portfolio(),
            bar(close=100.0, low=98.0),
            TS,
        )
        fill = fills[0]
        assert fill.signal_context["expected_fill_price"] == pytest.approx(99.0)
        assert fill.signal_context["fill_slippage_bps"] == pytest.approx(0.0)
        assert fill.signal_context["fill_model"] == "limit"


# ── Stop Order Tests ──────────────────────────────────────────────────────────

def stop_signal(side=OrderSide.SELL, qty=100, stop_price=95.0) -> SignalEvent:
    return SignalEvent(
        timestamp=TS, symbol="AAPL",
        side=side, order_type=OrderType.STOP,
        quantity=Decimal(str(qty)),
        limit_price=Decimal(str(stop_price)),
        stop_price=Decimal(str(stop_price)),
        strategy_id="test",
    )


def bar_ohlc(open_=100.0, high=102.0, low=98.0, close=101.0, volume=100_000) -> BarEvent:
    c = UnifiedCandle(
        symbol="AAPL", interval="1Day",
        open=Decimal(str(open_)),
        high=Decimal(str(high)),
        low=Decimal(str(low)),
        close=Decimal(str(close)),
        volume=Decimal(str(volume)),
        timestamp=TS, provider=DataProvider.ALPACA,
    )
    return BarEvent(timestamp=TS, candle=c)


class TestStopOrders:
    # ── STOP SELL (long SL exit) ──────────────────────────────────────────

    def test_stop_sell_fills_at_stop_price_when_low_hits(self):
        """Normal SL: bar trades through stop intraday, fill at stop price."""
        model = ExecutionModel(ExecutionModelConfig(fee_model="zero"))
        # Bar: open 100, low 94 → crosses stop at 95
        fills = model.process_signal(
            stop_signal(side=OrderSide.SELL, stop_price=95.0),
            portfolio(),
            bar_ohlc(open_=100.0, high=101.0, low=94.0, close=96.0),
            TS,
        )
        assert len(fills) == 1
        assert fills[0].price == Decimal("95.0")
        assert fills[0].side == OrderSide.SELL

    def test_stop_sell_no_fill_when_low_above_stop(self):
        """Low stays above stop — no fill."""
        model = ExecutionModel(ExecutionModelConfig())
        fills = model.process_signal(
            stop_signal(side=OrderSide.SELL, stop_price=95.0),
            portfolio(),
            bar_ohlc(open_=100.0, high=101.0, low=96.0, close=99.0),
            TS,
        )
        assert fills == []

    def test_stop_sell_gap_down_fills_at_open(self):
        """Bar opens below stop (gap down) — fill at open, not stop price."""
        model = ExecutionModel(ExecutionModelConfig(fee_model="zero"))
        # Bar opens at 92, below stop at 95 → gap-through fill at open
        fills = model.process_signal(
            stop_signal(side=OrderSide.SELL, stop_price=95.0),
            portfolio(),
            bar_ohlc(open_=92.0, high=93.0, low=90.0, close=91.0),
            TS,
        )
        assert len(fills) == 1
        assert fills[0].price == Decimal("92.0")  # filled at open, not 95

    def test_stop_sell_open_exactly_at_stop_fills_at_open(self):
        """Bar opens exactly at stop price — fill at open == stop price."""
        model = ExecutionModel(ExecutionModelConfig(fee_model="zero"))
        fills = model.process_signal(
            stop_signal(side=OrderSide.SELL, stop_price=95.0),
            portfolio(),
            bar_ohlc(open_=95.0, high=96.0, low=94.0, close=95.0),
            TS,
        )
        assert len(fills) == 1
        assert fills[0].price == Decimal("95.0")

    def test_stop_order_uses_stop_price_field_when_limit_price_missing(self):
        model = ExecutionModel(ExecutionModelConfig(fee_model="zero"))
        fills = model.process_signal(
            SignalEvent(
                timestamp=TS,
                symbol="AAPL",
                side=OrderSide.SELL,
                order_type=OrderType.STOP,
                quantity=Decimal("100"),
                stop_price=Decimal("95.0"),
                strategy_id="test",
            ),
            portfolio(),
            bar_ohlc(open_=100.0, high=101.0, low=94.0, close=96.0),
            TS,
        )
        assert len(fills) == 1
        assert fills[0].price == Decimal("95.0")

    # ── STOP BUY (short SL exit / cover) ─────────────────────────────────

    def test_stop_buy_fills_at_stop_price_when_high_hits(self):
        """Short SL: bar touches high above stop, fill at stop price."""
        model = ExecutionModel(ExecutionModelConfig(fee_model="zero"))
        fills = model.process_signal(
            stop_signal(side=OrderSide.BUY, stop_price=105.0),
            portfolio(),
            bar_ohlc(open_=100.0, high=107.0, low=99.0, close=104.0),
            TS,
        )
        assert len(fills) == 1
        assert fills[0].price == Decimal("105.0")
        assert fills[0].side == OrderSide.BUY

    def test_stop_buy_no_fill_when_high_below_stop(self):
        """High stays below stop — no fill."""
        model = ExecutionModel(ExecutionModelConfig())
        fills = model.process_signal(
            stop_signal(side=OrderSide.BUY, stop_price=105.0),
            portfolio(),
            bar_ohlc(open_=100.0, high=104.0, low=99.0, close=102.0),
            TS,
        )
        assert fills == []

    def test_stop_buy_gap_up_fills_at_open(self):
        """Bar opens above stop (gap up) — fill at open, not stop price."""
        model = ExecutionModel(ExecutionModelConfig(fee_model="zero"))
        fills = model.process_signal(
            stop_signal(side=OrderSide.BUY, stop_price=105.0),
            portfolio(),
            bar_ohlc(open_=108.0, high=110.0, low=107.0, close=109.0),
            TS,
        )
        assert len(fills) == 1
        assert fills[0].price == Decimal("108.0")  # filled at open, not 105

    def test_stop_gap_fill_records_adverse_slippage_bps(self):
        model = ExecutionModel(ExecutionModelConfig(fee_model="zero"))
        fills = model.process_signal(
            stop_signal(side=OrderSide.SELL, stop_price=95.0),
            portfolio(),
            bar_ohlc(open_=92.0, high=93.0, low=90.0, close=91.0),
            TS,
        )
        fill = fills[0]
        assert fill.signal_context["expected_fill_price"] == pytest.approx(95.0)
        assert fill.signal_context["fill_model"] == "stop"
        assert fill.signal_context["fill_slippage_bps"] == pytest.approx((95.0 - 92.0) / 95.0 * 10000, rel=1e-6)

    # ── Edge cases ────────────────────────────────────────────────────────

    def test_stop_no_bar_returns_empty(self):
        model = ExecutionModel(ExecutionModelConfig())
        fills = model.process_signal(stop_signal(), portfolio(), None, TS)
        assert fills == []

    def test_stop_no_limit_price_returns_empty(self):
        model = ExecutionModel(ExecutionModelConfig())
        sig = SignalEvent(
            timestamp=TS, symbol="AAPL", side=OrderSide.SELL,
            order_type=OrderType.STOP, quantity=Decimal("100"),
            strategy_id="t",
        )
        fills = model.process_signal(sig, portfolio(), bar_ohlc(), TS)
        assert fills == []


# ── Unknown Order Type ────────────────────────────────────────────────────────

class TestUnknownOrderType:
    def test_unknown_type_returns_empty(self):
        model = ExecutionModel(ExecutionModelConfig())
        sig = SignalEvent(
            timestamp=TS, symbol="AAPL", side=OrderSide.BUY,
            order_type=OrderType.STOP_LIMIT,  # not handled
            quantity=Decimal("100"), strategy_id="t",
        )
        fills = model.process_signal(sig, portfolio(), bar(), TS)
        assert fills == []


# ── Slippage Model Tests ──────────────────────────────────────────────────────

class TestSlippageModels:
    def test_fixed_bps_model(self):
        model = ExecutionModel(ExecutionModelConfig(
            slippage_model="fixed_bps", slippage_fixed_bps=5.0
        ))
        bps = model._compute_slippage("AAPL", 100, 1_000_000, OrderSide.BUY)
        assert bps == pytest.approx(5.0)

    def test_atr_based_model_with_atr_in_cache(self):
        model = ExecutionModel(ExecutionModelConfig(
            slippage_model="atr_based", slippage_atr_multiplier=0.1
        ))
        model.update_atr("AAPL", 2.0)
        bps = model._compute_slippage("AAPL", 100, 1_000_000, OrderSide.BUY)
        assert bps == pytest.approx(2.0 * 0.1 * 100)

    def test_atr_based_model_no_cache(self):
        model = ExecutionModel(ExecutionModelConfig(slippage_model="atr_based"))
        bps = model._compute_slippage("AAPL", 100, 1_000_000, OrderSide.BUY)
        assert bps == 0.0

    def test_volume_impact_model_zero_volume(self):
        model = ExecutionModel(ExecutionModelConfig(
            slippage_model="volume_impact", slippage_fixed_bps=2.0
        ))
        bps = model._compute_slippage("AAPL", 100, 0, OrderSide.BUY)
        assert bps == pytest.approx(2.0)

    def test_volume_impact_model_normal(self):
        model = ExecutionModel(ExecutionModelConfig(
            slippage_model="volume_impact",
            slippage_fixed_bps=2.0,
            slippage_volume_impact_pct=0.1,
        ))
        # Order = 1% of volume → extra 0.1bps
        bps = model._compute_slippage("AAPL", 1000, 100_000, OrderSide.BUY)
        assert bps == pytest.approx(2.1, abs=0.01)

    def test_unknown_slippage_model_falls_back(self):
        cfg = ExecutionModelConfig(slippage_model="unknown_model")
        model = ExecutionModel(cfg)
        bps = model._compute_slippage("AAPL", 100, 100_000, OrderSide.BUY)
        assert bps == cfg.slippage_fixed_bps


# ── Commission Model Tests ────────────────────────────────────────────────────

class TestCommissionModels:
    def test_zero_fee_model(self):
        model = ExecutionModel(ExecutionModelConfig(fee_model="zero"))
        comm = model._compute_commission(Decimal("100"), Decimal("50.00"))
        assert comm == Decimal("0")

    def test_per_share_model_above_min(self):
        cfg = ExecutionModelConfig(fee_model="per_share", fee_per_share=Decimal("0.01"), fee_min_per_order=Decimal("1.00"))
        model = ExecutionModel(cfg)
        # 200 shares × $0.01 = $2.00 > min $1.00
        comm = model._compute_commission(Decimal("200"), Decimal("50.00"))
        assert comm == Decimal("2.00")

    def test_per_share_model_uses_minimum(self):
        cfg = ExecutionModelConfig(fee_model="per_share", fee_per_share=Decimal("0.005"), fee_min_per_order=Decimal("1.00"))
        model = ExecutionModel(cfg)
        # 10 shares × $0.005 = $0.05 < min $1.00
        comm = model._compute_commission(Decimal("10"), Decimal("50.00"))
        assert comm == Decimal("1.00")

    def test_maker_taker_taker_fee(self):
        cfg = ExecutionModelConfig(fee_model="maker_taker", taker_fee_bps=10.0)
        model = ExecutionModel(cfg)
        comm = model._compute_commission(Decimal("100"), Decimal("100.00"), is_maker=False)
        assert float(comm) == pytest.approx(100 * 100 * 0.001)

    def test_maker_taker_maker_fee(self):
        cfg = ExecutionModelConfig(fee_model="maker_taker", maker_fee_bps=5.0)
        model = ExecutionModel(cfg)
        comm = model._compute_commission(Decimal("100"), Decimal("100.00"), is_maker=True)
        assert float(comm) == pytest.approx(100 * 100 * 0.0005)

    def test_crypto_taker_fee(self):
        cfg = ExecutionModelConfig(crypto_taker_fee_bps=25.0)
        model = ExecutionModel(cfg)
        comm = model._compute_commission(Decimal("1"), Decimal("50000.00"), symbol="BTC/USD", is_maker=False)
        assert float(comm) == pytest.approx(50000 * 0.0025)

    def test_crypto_maker_fee(self):
        cfg = ExecutionModelConfig(crypto_maker_fee_bps=15.0)
        model = ExecutionModel(cfg)
        comm = model._compute_commission(Decimal("1"), Decimal("50000.00"), symbol="BTC/USD", is_maker=True)
        assert float(comm) == pytest.approx(50000 * 0.0015)

    def test_equity_symbol_not_charged_crypto_fee(self):
        """Equity symbol must use per_share fee, not crypto maker/taker."""
        cfg = ExecutionModelConfig(fee_model="per_share", fee_per_share=Decimal("0.01"),
                                   fee_min_per_order=Decimal("1.00"))
        model = ExecutionModel(cfg)
        comm = model._compute_commission(Decimal("100"), Decimal("50.00"), symbol="AAPL")
        assert comm == Decimal("1.00")  # per-share, min applies

    def test_default_fee_min_is_zero(self):
        """PROFIT-02: default fee_min_per_order must be $0 (Alpaca has no floor)."""
        model = ExecutionModel(ExecutionModelConfig())
        # 10 shares × $0.005 = $0.05 — must NOT be raised to $1 with zero-min default
        comm = model._compute_commission(Decimal("10"), Decimal("100.00"), symbol="AAPL")
        assert comm == Decimal("0.05")

    def test_small_lot_not_inflated_by_old_one_dollar_minimum(self):
        """PROFIT-02: a 1-share order must not cost $1 when fee_min_per_order=0."""
        model = ExecutionModel(ExecutionModelConfig())
        # 1 share × $0.005 = $0.005; old $1 minimum would inflate this 200x
        comm = model._compute_commission(Decimal("1"), Decimal("100.00"), symbol="AAPL")
        assert float(comm) == pytest.approx(0.005)

    def test_update_atr_caches_value(self):
        model = ExecutionModel(ExecutionModelConfig())
        model.update_atr("AAPL", 2.5)
        assert model._atr_cache["AAPL"] == 2.5


class TestPerSymbolQuantityRouting:
    """Quantity precision must be determined per-symbol, not session-wide."""

    def _crypto_signal(self, symbol="BTC/USD", qty=0.0125):
        return SignalEvent(
            timestamp=TS, symbol=symbol, side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal(str(qty)), strategy_id="t",
        )

    def _equity_signal(self, symbol="TSLA", qty=0.0125):
        return SignalEvent(
            timestamp=TS, symbol=symbol, side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal(str(qty)), strategy_id="t",
        )

    def _bar_for(self, symbol="BTC/USD", close=50000.0):
        c = UnifiedCandle(
            symbol=symbol, interval="1Day",
            open=Decimal(str(close)), high=Decimal(str(close + 100)),
            low=Decimal(str(close - 100)), close=Decimal(str(close)),
            volume=Decimal("10000"), timestamp=TS, provider=DataProvider.ALPACA,
        )
        return BarEvent(timestamp=TS, candle=c)

    def test_crypto_symbol_keeps_fractional_quantity(self):
        """BTC/USD order for 0.0125 BTC must not be rounded to 0."""
        model = ExecutionModel(ExecutionModelConfig(fee_model="zero", slippage_fixed_bps=0))
        p = MagicMock()
        p.cash = Decimal("10000")
        fills = model.process_signal(self._crypto_signal(), p, self._bar_for(), TS)
        assert len(fills) == 1
        assert fills[0].quantity == Decimal("0.0125")

    def test_equity_symbol_rounds_to_whole_shares(self):
        """TSLA order for 0.0125 shares rounds to 0 and is rejected (no fill)."""
        model = ExecutionModel(ExecutionModelConfig(fee_model="zero", slippage_fixed_bps=0))
        p = MagicMock()
        p.cash = Decimal("10000")
        fills = model.process_signal(
            self._equity_signal(), p, self._bar_for(symbol="TSLA", close=200.0), TS
        )
        assert fills == []

    def test_mixed_run_routes_correctly(self):
        """In a mixed BTC/USD + TSLA run, crypto gets 8dp and equity gets 0dp."""
        model = ExecutionModel(ExecutionModelConfig(fee_model="zero", slippage_fixed_bps=0))
        p = MagicMock()
        p.cash = Decimal("100000")

        btc_fills = model.process_signal(
            self._crypto_signal("BTC/USD", qty=0.05), p,
            self._bar_for("BTC/USD", 50000), TS,
        )
        tsla_fills = model.process_signal(
            SignalEvent(timestamp=TS, symbol="TSLA", side=OrderSide.BUY,
                        order_type=OrderType.MARKET, quantity=Decimal("5"),
                        strategy_id="t"),
            p, self._bar_for("TSLA", 200.0), TS,
        )

        assert btc_fills[0].quantity == Decimal("0.05"), "BTC should retain fractional"
        assert tsla_fills[0].quantity == Decimal("5"), "TSLA should be whole shares"
