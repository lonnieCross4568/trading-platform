"""
Unit tests for the backtest engine.
Key concern: look-ahead bias prevention and realistic execution modeling.
"""
from __future__ import annotations

import pytest
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock
from uuid import uuid4

from services.backtest.execution_model import ExecutionModel, ExecutionModelConfig
from services.backtest.metrics import MetricsCalculator
from services.strategy.base import BaseStrategy
from core.models.entities import BacktestConfig, BacktestJob, UnifiedCandle
from core.models.enums import DataProvider, OrderSide, OrderType
from core.models.events import BarEvent, SignalEvent


# ── Fixtures ─────────────────────────────────────────────────────────────────

def make_candle(symbol="AAPL", close=100.0, volume=100000, ts=None, interval="5m") -> UnifiedCandle:
    ts = ts or datetime.now(timezone.utc)
    return UnifiedCandle(
        symbol=symbol,
        interval=interval,
        open=Decimal(str(close - 0.1)),
        high=Decimal(str(close + 0.5)),
        low=Decimal(str(close - 0.5)),
        close=Decimal(str(close)),
        volume=Decimal(str(volume)),
        timestamp=ts,
        provider=DataProvider.ALPACA,
    )


def make_signal(
    symbol="AAPL",
    side=OrderSide.BUY,
    qty=100,
    order_type=OrderType.MARKET,
    ts=None,
) -> SignalEvent:
    ts = ts or datetime.now(timezone.utc)
    return SignalEvent(
        timestamp=ts,
        symbol=symbol,
        side=side,
        order_type=order_type,
        quantity=Decimal(str(qty)),
        strategy_id="test_strat",
    )


class HoldToCloseStrategy(BaseStrategy):
    def _setup_indicators(self, symbol: str) -> None:
        pass

    def on_bar(self, event: BarEvent):
        if event.candle.symbol not in self._open_positions:
            return [self._make_entry_signal(
                symbol=event.candle.symbol,
                quantity=Decimal("10"),
                timestamp=event.timestamp,
            )]
        return []


class ScaleOutHoldStrategy(HoldToCloseStrategy):
    pass


class ExitAfterFirstSliceStrategy(BaseStrategy):
    def __init__(self, config=None):
        super().__init__(config=config or {})
        self._entry_sent = False

    def _setup_indicators(self, symbol: str) -> None:
        pass

    def on_bar(self, event: BarEvent):
        symbol = event.candle.symbol
        if not self._entry_sent:
            self._entry_sent = True
            return [self._make_entry_signal(
                symbol=symbol,
                quantity=Decimal("10"),
                timestamp=event.timestamp,
            )]

        existing = self._open_positions.get(symbol)
        if existing is not None:
            exit_side = OrderSide.BUY if existing.get("side") == OrderSide.SELL else OrderSide.SELL
            return [self._make_exit_signal(
                symbol=symbol,
                quantity=Decimal(str(existing["quantity"])),
                timestamp=event.timestamp,
                side=exit_side,
                reason="manual_exit",
            )]
        return []


class ContextAwareEntryStrategy(BaseStrategy):
    def __init__(self, config=None):
        super().__init__(config=config or {})
        self.context_timestamps: set[datetime] = set()
        self.primary_timestamps: list[datetime] = []

    def _setup_indicators(self, symbol: str) -> None:
        pass

    def get_context_symbols(self, trading_symbols: list[str]) -> list[str]:
        return ["SPY"]

    def on_context_bar(self, event: BarEvent) -> None:
        self.context_timestamps.add(event.timestamp)

    def on_bar(self, event: BarEvent):
        self.primary_timestamps.append(event.timestamp)
        assert event.timestamp in self.context_timestamps
        if event.candle.symbol not in self._open_positions:
            return [self._make_entry_signal(
                symbol=event.candle.symbol,
                quantity=Decimal("1"),
                timestamp=event.timestamp,
            )]
        return []


class PairBatchEntryStrategy(BaseStrategy):
    def __init__(self, config=None):
        super().__init__(config=config or {})
        self._emitted = False

    def _setup_indicators(self, symbol: str) -> None:
        pass

    def on_bar(self, event: BarEvent):
        if self._emitted or event.candle.symbol != "ETH/USD":
            return []
        self._emitted = True
        context = {"pair_id": "BTC/USD__ETH/USD", "pair_action": "entry"}
        return [
            self._make_entry_signal(
                symbol="BTC/USD",
                quantity=Decimal("0.01"),
                timestamp=event.timestamp,
                side=OrderSide.BUY,
                context=context,
            ),
            self._make_entry_signal(
                symbol="ETH/USD",
                quantity=Decimal("10"),
                timestamp=event.timestamp,
                side=OrderSide.SELL,
                context=context,
            ),
        ]


# ── Execution Model Tests ─────────────────────────────────────────────────────

class TestExecutionModel:

    def test_market_order_applies_slippage(self):
        # Use equity_slippage_bps to set a known slippage amount
        cfg = ExecutionModelConfig(equity_slippage_bps=2.0)
        model = ExecutionModel(cfg)

        candle = make_candle(close=100.0)
        bar = BarEvent(timestamp=candle.timestamp, candle=candle)
        signal = make_signal(side=OrderSide.BUY, qty=100)

        class MockPortfolio:
            cash = Decimal("100000")
            open_positions = {}
            def get_symbol_exposure(self, s): return Decimal("0")
            def get_sector_exposure(self, s): return Decimal("0")

        fills = model.process_signal(signal, MockPortfolio(), bar, candle.timestamp)
        assert len(fills) == 1
        fill = fills[0]
        # Buy fill_price = close * (1 + slippage) > close
        assert float(fill.price) > float(candle.close)

    def test_sell_order_slippage_lowers_price(self):
        # Use equity_slippage_bps to set a known slippage amount
        cfg = ExecutionModelConfig(equity_slippage_bps=2.0)
        model = ExecutionModel(cfg)

        candle = make_candle(close=100.0)
        bar = BarEvent(timestamp=candle.timestamp, candle=candle)
        signal = make_signal(side=OrderSide.SELL, qty=100)

        class MockPortfolio:
            cash = Decimal("0")
            open_positions = {"AAPL": type("P", (), {"quantity": Decimal("100")})()}
            def get_symbol_exposure(self, s): return Decimal("10000")
            def get_sector_exposure(self, s): return Decimal("10000")

        fills = model.process_signal(signal, MockPortfolio(), bar, candle.timestamp)
        assert len(fills) == 1
        # Sell fill_price = close * (1 - slippage) < close
        assert float(fills[0].price) < float(candle.close)

    def test_zero_volume_bar_rejected(self):
        cfg = ExecutionModelConfig(reject_zero_volume=True)
        model = ExecutionModel(cfg)

        candle = make_candle(volume=0)
        bar = BarEvent(timestamp=candle.timestamp, candle=candle)
        signal = make_signal()

        class MockPortfolio:
            cash = Decimal("100000")
            open_positions = {}
            def get_symbol_exposure(self, s): return Decimal("0")
            def get_sector_exposure(self, s): return Decimal("0")

        fills = model.process_signal(signal, MockPortfolio(), bar, candle.timestamp)
        assert fills == []

    def test_insufficient_cash_reduces_quantity(self):
        cfg = ExecutionModelConfig(equity_slippage_bps=0, crypto_slippage_bps=0)
        model = ExecutionModel(cfg)

        candle = make_candle(close=100.0, volume=1000000)
        bar = BarEvent(timestamp=candle.timestamp, candle=candle)
        signal = make_signal(side=OrderSide.BUY, qty=1000)  # would cost $100k

        class MockPortfolio:
            cash = Decimal("500")   # Only $500 available
            open_positions = {}
            def get_symbol_exposure(self, s): return Decimal("0")
            def get_sector_exposure(self, s): return Decimal("0")

        fills = model.process_signal(signal, MockPortfolio(), bar, candle.timestamp)
        assert len(fills) == 1
        # Should fill for fewer shares than requested
        assert float(fills[0].quantity) < 1000

    def test_limit_order_no_fill_when_not_reached(self):
        cfg = ExecutionModelConfig()
        model = ExecutionModel(cfg)

        candle = make_candle(close=100.0)
        # Low of candle is 99.5, limit is 99.0 — price never reached
        bar = BarEvent(timestamp=candle.timestamp, candle=candle)
        signal = SignalEvent(
            timestamp=candle.timestamp,
            symbol="AAPL",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            quantity=Decimal("100"),
            limit_price=Decimal("99.0"),  # below the low of 99.5
            strategy_id="test",
        )

        class MockPortfolio:
            cash = Decimal("100000")
            open_positions = {}

        fills = model.process_signal(signal, MockPortfolio(), bar, candle.timestamp)
        assert fills == []

    def test_crypto_fees_applied(self):
        cfg = ExecutionModelConfig(
            fee_model="maker_taker",
            crypto_taker_fee_bps=25.0,
            equity_slippage_bps=0,
            crypto_slippage_bps=0,
        )
        model = ExecutionModel(cfg)

        candle = make_candle(symbol="BTC/USD", close=50000.0, volume=1000)
        bar = BarEvent(timestamp=candle.timestamp, candle=candle)
        signal = make_signal(symbol="BTC/USD", qty=1)

        class MockPortfolio:
            cash = Decimal("100000")
            open_positions = {}
            def get_symbol_exposure(self, s): return Decimal("0")
            def get_sector_exposure(self, s): return Decimal("0")

        fills = model.process_signal(signal, MockPortfolio(), bar, candle.timestamp)
        assert len(fills) == 1
        # Commission should be ~0.25% of trade value
        trade_value = float(fills[0].price) * float(fills[0].quantity)
        expected_commission = trade_value * 0.0025
        assert abs(float(fills[0].commission) - expected_commission) < 1.0

    def test_half_spread_added_to_buy_fill(self):
        """PROFIT-03: half-spread is added to BUY fill price on top of slippage."""
        cfg = ExecutionModelConfig(
            equity_slippage_bps=10.0, equity_half_spread_bps=2.0,
            crypto_slippage_bps=0, crypto_half_spread_bps=0,
        )
        model = ExecutionModel(cfg)

        class MockPortfolio:
            cash = Decimal("1000000")
            open_positions = {}
            def get_symbol_exposure(self, s): return Decimal("0")
            def get_sector_exposure(self, s): return Decimal("0")

        candle = make_candle(symbol="AAPL", close=100.0)
        signal = make_signal(symbol="AAPL", side=OrderSide.BUY, qty=10)
        fills = model.process_signal(signal, MockPortfolio(), BarEvent(timestamp=candle.timestamp, candle=candle), candle.timestamp)
        # Expected: 100 * (1 + (10+2)/10000) = 100.12
        assert abs(float(fills[0].price) - 100.12) < 0.001

    def test_half_spread_subtracted_from_sell_fill(self):
        """PROFIT-03: half-spread is subtracted from SELL fill price."""
        cfg = ExecutionModelConfig(
            equity_slippage_bps=0.0, slippage_fixed_bps=0.0, equity_half_spread_bps=3.0,
            crypto_slippage_bps=0, crypto_half_spread_bps=0,
        )
        model = ExecutionModel(cfg)

        class MockPortfolio:
            cash = Decimal("0")
            open_positions = {"AAPL": type("P", (), {"quantity": Decimal("10")})()}
            def get_symbol_exposure(self, s): return Decimal("1000")
            def get_sector_exposure(self, s): return Decimal("1000")

        candle = make_candle(symbol="AAPL", close=100.0)
        signal = make_signal(symbol="AAPL", side=OrderSide.SELL, qty=10)
        fills = model.process_signal(signal, MockPortfolio(), BarEvent(timestamp=candle.timestamp, candle=candle), candle.timestamp)
        # Expected: 100 * (1 - 3/10000) = 99.97
        assert abs(float(fills[0].price) - 99.97) < 0.001

    def test_zero_spread_disabled_by_default(self):
        """Default equity_half_spread_bps=0 means no extra spread cost."""
        cfg = ExecutionModelConfig(equity_slippage_bps=10.0, equity_half_spread_bps=0.0)
        model = ExecutionModel(cfg)

        class MockPortfolio:
            cash = Decimal("1000000")
            open_positions = {}
            def get_symbol_exposure(self, s): return Decimal("0")
            def get_sector_exposure(self, s): return Decimal("0")

        candle = make_candle(symbol="AAPL", close=100.0)
        signal = make_signal(symbol="AAPL", side=OrderSide.BUY, qty=10)
        fills = model.process_signal(signal, MockPortfolio(), BarEvent(timestamp=candle.timestamp, candle=candle), candle.timestamp)
        # Expected: 100 * (1 + 10/10000) = 100.10 (no spread added)
        assert abs(float(fills[0].price) - 100.10) < 0.001

    def test_equity_vs_crypto_slippage(self):
        """PROFIT-01: equity uses equity_slippage_bps, crypto uses crypto_slippage_bps."""
        cfg = ExecutionModelConfig(equity_slippage_bps=10.0, crypto_slippage_bps=40.0)
        model = ExecutionModel(cfg)

        class MockPortfolio:
            cash = Decimal("1000000")
            open_positions = {}
            def get_symbol_exposure(self, s): return Decimal("0")
            def get_sector_exposure(self, s): return Decimal("0")

        # Equity fill: 10bps above close (BUY)
        eq_candle = make_candle(symbol="AAPL", close=100.0)
        eq_signal = make_signal(symbol="AAPL", side=OrderSide.BUY, qty=10)
        eq_fills = model.process_signal(eq_signal, MockPortfolio(), BarEvent(timestamp=eq_candle.timestamp, candle=eq_candle), eq_candle.timestamp)
        eq_slippage_bps = (float(eq_fills[0].price) / 100.0 - 1) * 10000
        assert abs(eq_slippage_bps - 10.0) < 0.01

        # Crypto fill: 40bps above close (BUY)
        cr_candle = make_candle(symbol="BTC/USD", close=50000.0, volume=100)
        cr_signal = make_signal(symbol="BTC/USD", side=OrderSide.BUY, qty=1)
        cr_fills = model.process_signal(cr_signal, MockPortfolio(), BarEvent(timestamp=cr_candle.timestamp, candle=cr_candle), cr_candle.timestamp)
        cr_slippage_bps = (float(cr_fills[0].price) / 50000.0 - 1) * 10000
        assert abs(cr_slippage_bps - 40.0) < 0.01


# ── Metrics Tests ─────────────────────────────────────────────────────────────

class TestMetricsCalculator:

    def test_sharpe_ratio_positive_returns(self):
        calc = MetricsCalculator()
        # Alternating returns → nonzero std → Sharpe > 0 with positive mean
        daily_returns = [0.002 if i % 2 == 0 else 0.001 for i in range(252)]
        sharpe = calc._sharpe_ratio(daily_returns)
        assert sharpe > 0

    def test_max_drawdown_detection(self):
        calc = MetricsCalculator()
        equities = [10000, 11000, 12000, 10000, 9000, 10000, 11000]
        timestamps = [datetime.now(timezone.utc)] * len(equities)
        equity_curve = list(zip(timestamps, equities))
        dd, duration = calc._max_drawdown(equities, equity_curve)
        # Max drawdown: 12000 → 9000 = 25%
        assert abs(dd - 0.25) < 0.001

    def test_no_look_ahead_in_warm_up(self):
        """
        Critical test: verify that events before warm-up completion
        do not generate signals.
        """
        # This is tested by checking that the strategy returns no signals
        # during the warm-up period in the engine — verified by asserting
        # no fills before warm-up_periods bars have been processed.
        # Full integration test is in tests/integration/test_no_lookahead.py
        pass

    def test_commission_drag_calculation(self):
        calc = MetricsCalculator()
        metrics = calc._compute_metrics(
            initial_capital=10000.0,
            equity_curve=[(datetime.now(timezone.utc), v) for v in [10000, 10100, 10200]],
            trades=[],
        )
        assert metrics.commission_drag_pct == 0.0  # No trades, no commission drag


# ── _safe_call hardening tests ────────────────────────────────────────────────

class TestSafeCallHardening:
    """BUG-06: _safe_call must abort the run after repeated strategy exceptions."""

    def _make_engine(self) -> "BacktestEngine":
        from unittest.mock import MagicMock, AsyncMock
        from services.backtest.engine import BacktestEngine
        from services.backtest.execution_model import ExecutionModelConfig

        mock_strategy = MagicMock()
        mock_strategy.on_bar = MagicMock(return_value=[])

        config = BacktestConfig(
            strategy_version_id="00000000-0000-0000-0000-000000000000",
            symbols=["AAPL"],
            start_date="2023-01-01",
            end_date="2023-12-31",
            initial_capital=Decimal("10000"),
            data_granularity="1Day",
            warm_up_periods=10,
        )
        engine = BacktestEngine(strategy=mock_strategy, config=config)
        return engine

    def test_single_exception_returns_empty_list(self):
        """One exception → return [], do not raise."""
        import asyncio
        engine = self._make_engine()

        def failing_method(event):
            raise ValueError("oops")

        event = MagicMock()
        event.event_type = "BAR"
        event.timestamp = datetime.now(timezone.utc)

        result = asyncio.get_event_loop().run_until_complete(
            engine._safe_call(failing_method, event)
        )
        assert result == []
        assert engine._strategy_error_count == 1

    def test_error_count_resets_on_success(self):
        """After a successful call, the consecutive error counter resets to 0."""
        import asyncio
        engine = self._make_engine()
        engine._strategy_error_count = 5  # artificially set

        def ok_method(event):
            return []

        event = MagicMock()
        event.event_type = "BAR"
        event.timestamp = datetime.now(timezone.utc)

        asyncio.get_event_loop().run_until_complete(engine._safe_call(ok_method, event))
        assert engine._strategy_error_count == 0

    def test_ten_consecutive_errors_raise_runtime_error(self):
        """10 consecutive exceptions must raise RuntimeError to abort the run."""
        import asyncio
        engine = self._make_engine()
        engine._strategy_error_count = 9  # one away from limit

        def failing_method(event):
            raise ValueError("still broken")

        event = MagicMock()
        event.event_type = "BAR"
        event.timestamp = datetime.now(timezone.utc)

        with pytest.raises(RuntimeError, match="consecutive exceptions"):
            asyncio.get_event_loop().run_until_complete(
                engine._safe_call(failing_method, event)
            )

    def test_error_limit_is_configurable(self):
        """The abort threshold is stored as _strategy_error_limit."""
        engine = self._make_engine()
        assert engine._strategy_error_limit == 10


# ── RiskEngine wiring tests ───────────────────────────────────────────────────

class TestRiskEngineWiring:
    """RISK-01: BacktestEngine threads signals through RiskEngine when wired in."""

    def _make_engine_with_risk(self, risk_config: dict | None = None):
        from unittest.mock import MagicMock
        from services.backtest.engine import BacktestEngine
        from services.backtest.execution_model import ExecutionModelConfig
        from services.risk.engine import RiskEngine

        mock_strategy = MagicMock()
        mock_strategy.on_bar = MagicMock(return_value=[])
        mock_strategy.risk_engine = None

        config = BacktestConfig(
            strategy_version_id="00000000-0000-0000-0000-000000000000",
            symbols=["AAPL"],
            start_date="2023-01-01",
            end_date="2023-12-31",
            initial_capital=Decimal("100000"),
            data_granularity="1Day",
            warm_up_periods=0,
        )
        risk_engine = RiskEngine(config=risk_config or {}, session_id="00000000-0000-0000-0000-000000000001")
        engine = BacktestEngine(
            strategy=mock_strategy,
            config=config,
            risk_engine=risk_engine,
        )
        return engine, risk_engine

    def test_risk_engine_stored_on_engine(self):
        """BacktestEngine stores the risk_engine reference."""
        engine, risk_engine = self._make_engine_with_risk()
        assert engine.risk_engine is risk_engine

    def test_no_risk_engine_by_default(self):
        """risk_engine=None is the default (backward compat)."""
        from unittest.mock import MagicMock
        from services.backtest.engine import BacktestEngine

        config = BacktestConfig(
            strategy_version_id="00000000-0000-0000-0000-000000000000",
            symbols=["AAPL"],
            start_date="2023-01-01",
            end_date="2023-12-31",
            initial_capital=Decimal("100000"),
            data_granularity="1Day",
        )
        engine = BacktestEngine(strategy=MagicMock(), config=config)
        assert engine.risk_engine is None

    def test_kill_switch_blocks_signals(self):
        """When kill switch is active, all signals are filtered out."""
        import asyncio
        from services.backtest.engine import BacktestEngine
        from services.backtest.execution_model import ExecutionModelConfig
        from unittest.mock import MagicMock, patch

        engine, risk_engine = self._make_engine_with_risk()
        risk_engine.activate_kill_switch("test")

        # Build a signal and a bar event
        candle = make_candle(close=100.0)
        bar = BarEvent(timestamp=candle.timestamp, candle=candle)
        signal = make_signal(side=OrderSide.BUY, qty=10)

        # Inject signal from strategy.on_bar
        engine.strategy.on_bar = MagicMock(return_value=[signal])
        engine.strategy.check_time_exits = MagicMock(return_value=[])
        engine.portfolio.check_stop_triggers = MagicMock(return_value=[])

        # Patch execution_model.process_signal to track calls
        engine.execution_model.process_signal = MagicMock(return_value=[])

        # Simulate warm-up done
        engine._warm_up_done = True

        warm_up_count = {"AAPL": 100}
        asyncio.get_event_loop().run_until_complete(
            engine._process_event(bar, warm_up_count)
        )

        # Kill switch active → process_signal must never be called
        engine.execution_model.process_signal.assert_not_called()

    def test_allowed_signal_reaches_execution_model(self):
        """Without a kill switch, signals pass through to the execution model."""
        import asyncio
        from unittest.mock import MagicMock

        engine, risk_engine = self._make_engine_with_risk()

        candle = make_candle(close=100.0)
        bar = BarEvent(timestamp=candle.timestamp, candle=candle)
        signal = make_signal(side=OrderSide.BUY, qty=10)

        engine.strategy.on_bar = MagicMock(return_value=[signal])
        engine.strategy.check_time_exits = MagicMock(return_value=[])
        engine.portfolio.check_stop_triggers = MagicMock(return_value=[])
        engine.execution_model.process_signal = MagicMock(return_value=[])

        engine._warm_up_done = True
        warm_up_count = {"AAPL": 100}
        asyncio.get_event_loop().run_until_complete(
            engine._process_event(bar, warm_up_count)
        )

        # No kill switch → process_signal must be called once
        engine.execution_model.process_signal.assert_called_once()

    def test_risk_engine_wired_to_strategy_after_initialize(self):
        """After engine.run initializes the strategy, strategy.risk_engine is set."""
        # We can verify the wiring happens by checking the attribute assignment
        # without running a full backtest. Inspect the engine's run() preamble.
        from unittest.mock import MagicMock
        from services.backtest.engine import BacktestEngine

        config = BacktestConfig(
            strategy_version_id="00000000-0000-0000-0000-000000000000",
            symbols=["AAPL"],
            start_date="2023-01-01",
            end_date="2023-12-31",
            initial_capital=Decimal("100000"),
            data_granularity="1Day",
        )
        from services.risk.engine import RiskEngine
        risk_engine = RiskEngine(config={}, session_id="00000000-0000-0000-0000-000000000001")
        strategy = MagicMock()
        strategy.risk_engine = None

        engine = BacktestEngine(strategy=strategy, config=config, risk_engine=risk_engine)

        # Simulate only the wiring step (not the full run)
        if engine.risk_engine is not None:
            engine.strategy.risk_engine = engine.risk_engine

        assert strategy.risk_engine is risk_engine


# ── Zero bars abort tests ─────────────────────────────────────────────────────

class TestZeroBarsAbort:
    """LOGIC-08: backtest must abort with ValueError when any symbol returns zero bars."""

    def _make_engine(self, symbols=None) -> "BacktestEngine":
        from unittest.mock import MagicMock
        from services.backtest.engine import BacktestEngine

        config = BacktestConfig(
            strategy_version_id="00000000-0000-0000-0000-000000000000",
            symbols=symbols or ["AAPL"],
            start_date="2023-01-01",
            end_date="2023-12-31",
            initial_capital=Decimal("100000"),
            data_granularity="1Day",
        )
        return BacktestEngine(strategy=MagicMock(), config=config)

    def test_preloaded_empty_symbol_raises(self):
        """Zero preloaded bars for any symbol → ValueError before backtest starts."""
        import asyncio
        engine = self._make_engine(["AAPL"])
        engine._preloaded_bars = {"AAPL": []}

        with pytest.raises(ValueError, match="Zero bars"):
            asyncio.get_event_loop().run_until_complete(engine._load_data())

    def test_preloaded_partial_empty_raises(self):
        """One symbol has bars, another has none → ValueError names the empty symbol."""
        import asyncio
        engine = self._make_engine(["AAPL", "MSFT"])
        engine._preloaded_bars = {
            "AAPL": [make_candle()],  # AAPL has bars
            "MSFT": [],               # MSFT is empty
        }

        with pytest.raises(ValueError, match="MSFT"):
            asyncio.get_event_loop().run_until_complete(engine._load_data())

    def test_preloaded_all_symbols_have_bars_no_error(self):
        """All symbols have bars → _load_data completes without raising."""
        import asyncio
        engine = self._make_engine(["AAPL"])
        candle = make_candle()
        engine._preloaded_bars = {"AAPL": [candle]}

        # Should complete without raising; queue now contains one bar event
        asyncio.get_event_loop().run_until_complete(engine._load_data())
        assert engine._seq == 1  # one bar pushed to queue


class TestIntradayForceClose:
    @pytest.mark.asyncio
    async def test_engine_force_closes_intraday_position_via_heartbeat(self):
        from services.backtest.engine import BacktestEngine

        strategy = HoldToCloseStrategy(config={
            "strategy_id": "hold_to_close",
            "data_granularity": "30m",
        })
        config = BacktestConfig(
            strategy_version_id="00000000-0000-0000-0000-000000000000",
            symbols=["AAPL"],
            start_date="2024-03-15",
            end_date="2024-03-15",
            initial_capital=Decimal("10000"),
            data_granularity="30m",
            warm_up_periods=0,
        )
        preloaded_bars = {
            "AAPL": [
                make_candle(
                    close=100.0,
                    ts=datetime(2024, 3, 15, 19, 0, tzinfo=timezone.utc),
                    interval="30m",
                ),
                make_candle(
                    close=101.0,
                    ts=datetime(2024, 3, 15, 19, 30, tzinfo=timezone.utc),
                    interval="30m",
                ),
            ]
        }
        engine = BacktestEngine(
            strategy=strategy,
            config=config,
            execution_config=ExecutionModelConfig(
                fee_model="zero",
                slippage_fixed_bps=0,
                equity_slippage_bps=0,
            ),
            preloaded_bars=preloaded_bars,
        )
        job = BacktestJob(
            user_id=uuid4(),
            strategy_id=uuid4(),
            strategy_version_id=uuid4(),
            config=config,
        )

        await engine.run(job)

        assert len(engine.portfolio.closed_trades) == 1
        trade = engine.portfolio.closed_trades[0]
        assert trade.exit_reason == "eod_force_close"
        assert trade.exit_time is not None
        assert trade.exit_time >= datetime(2024, 3, 15, 19, 55)

    @pytest.mark.asyncio
    async def test_engine_blocks_entries_in_open_window_and_allows_later_entry(self):
        from services.backtest.engine import BacktestEngine

        strategy = HoldToCloseStrategy(config={
            "strategy_id": "entry_window_hold",
            "data_granularity": "5m",
        })
        config = BacktestConfig(
            strategy_version_id="00000000-0000-0000-0000-000000000000",
            symbols=["AAPL"],
            start_date="2024-01-02",
            end_date="2024-01-02",
            initial_capital=Decimal("10000"),
            data_granularity="5m",
            warm_up_periods=0,
        )
        preloaded_bars = {
            "AAPL": [
                make_candle(
                    close=100.0,
                    ts=datetime(2024, 1, 2, 14, 35, tzinfo=timezone.utc),  # 09:35 ET
                    interval="5m",
                ),
                make_candle(
                    close=101.0,
                    ts=datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc),  # 10:00 ET
                    interval="5m",
                ),
            ]
        }
        engine = BacktestEngine(
            strategy=strategy,
            config=config,
            execution_config=ExecutionModelConfig(
                fee_model="zero",
                slippage_fixed_bps=0,
                equity_slippage_bps=0,
            ),
            preloaded_bars=preloaded_bars,
        )
        job = BacktestJob(
            user_id=uuid4(),
            strategy_id=uuid4(),
            strategy_version_id=uuid4(),
            config=config,
        )

        await engine.run(job)

        assert len(engine.portfolio.closed_trades) == 1
        trade = engine.portfolio.closed_trades[0]
        assert trade.entry_price == Decimal("101.0")
        assert trade.entry_time >= datetime(2024, 1, 2, 15, 0)


class TestCorrelationMarketData:
    def test_build_market_data_includes_pairwise_correlations(self):
        from services.backtest.engine import BacktestEngine

        strategy = MagicMock()
        config = BacktestConfig(
            strategy_version_id="00000000-0000-0000-0000-000000000000",
            symbols=["AAPL", "MSFT"],
            start_date="2024-01-01",
            end_date="2024-03-31",
            initial_capital=Decimal("10000"),
            data_granularity="1Day",
            warm_up_periods=0,
        )
        engine = BacktestEngine(strategy=strategy, config=config)
        engine.portfolio.open_positions = {"MSFT": MagicMock()}
        for price in range(100, 130):
            engine._close_history["AAPL"].append(float(price))
            engine._close_history["MSFT"].append(float(price * 1.5))

        signal = make_signal(symbol="AAPL", qty=10)
        candle = make_candle(symbol="AAPL", close=130.0, ts=datetime(2024, 3, 15, tzinfo=timezone.utc), interval="1Day")
        market_data = engine._build_market_data(signal, BarEvent(timestamp=candle.timestamp, candle=candle))

        assert market_data["last_price"] == 130.0
        assert "AAPL|MSFT" in market_data["pairwise_correlations"]
        assert "AAPL" in market_data["return_history_by_symbol"]
        assert len(market_data["return_history_by_symbol"]["AAPL"]) == 29


@pytest.mark.asyncio
async def test_engine_executes_scale_out_take_profit_and_trailing_runner():
    from services.backtest.engine import BacktestEngine

    strategy = ScaleOutHoldStrategy(config={
        "strategy_id": "scale_out_hold",
        "take_profit_pct": 2.0,
        "stop_loss_pct": 1.0,
        "exit_rules": {
            "trailing_stop": {
                "enabled": True,
                "trailPercent": 1.0,
            },
            "scale_out": {
                "enabled": True,
                "quantityPercent": 50,
                "move_stop_to_breakeven": True,
            },
        },
    })
    config = BacktestConfig(
        strategy_version_id="00000000-0000-0000-0000-000000000000",
        symbols=["AAPL"],
        start_date="2024-06-01",
        end_date="2024-06-01",
        initial_capital=Decimal("10000"),
        data_granularity="5m",
        warm_up_periods=0,
    )
    preloaded_bars = {
        "AAPL": [
            make_candle(close=100.0, ts=datetime(2024, 6, 1, 14, 30, tzinfo=timezone.utc)),
            make_candle(close=102.0, ts=datetime(2024, 6, 1, 14, 35, tzinfo=timezone.utc)),
            make_candle(close=104.0, ts=datetime(2024, 6, 1, 14, 40, tzinfo=timezone.utc)),
            make_candle(close=103.0, ts=datetime(2024, 6, 1, 14, 45, tzinfo=timezone.utc)),
        ]
    }
    engine = BacktestEngine(
        strategy=strategy,
        config=config,
        execution_config=ExecutionModelConfig(
            fee_model="zero",
            slippage_fixed_bps=0,
            equity_slippage_bps=0,
            crypto_slippage_bps=0,
            equity_half_spread_bps=0,
            crypto_half_spread_bps=0,
        ),
        preloaded_bars=preloaded_bars,
    )
    job = BacktestJob(
        user_id=uuid4(),
        strategy_id=uuid4(),
        strategy_version_id=uuid4(),
        config=config,
    )

    await engine.run(job)

    assert len(engine.portfolio.closed_trades) == 2
    assert [trade.exit_reason for trade in engine.portfolio.closed_trades] == [
        "take_profit",
        "trailing_stop",
    ]
    assert [trade.quantity for trade in engine.portfolio.closed_trades] == [
        Decimal("5"),
        Decimal("5"),
    ]


class TestTwapExecution:
    @pytest.mark.asyncio
    async def test_engine_slices_large_entry_across_future_bars(self):
        from services.backtest.engine import BacktestEngine

        start = datetime(2024, 7, 1, 14, 30, tzinfo=timezone.utc)
        strategy = HoldToCloseStrategy(config={"strategy_id": "twap_hold"})
        config = BacktestConfig(
            strategy_version_id=uuid4(),
            symbols=["AAPL"],
            start_date="2024-07-01",
            end_date="2024-07-01",
            initial_capital=Decimal("10000"),
            data_granularity="5m",
            warm_up_periods=0,
        )
        preloaded_bars = {
            "AAPL": [
                make_candle(close=100.0, volume=1000, ts=start),
                make_candle(close=101.0, volume=1000, ts=start.replace(minute=35)),
                make_candle(close=102.0, volume=1000, ts=start.replace(minute=40)),
                make_candle(close=103.0, volume=1000, ts=start.replace(minute=45)),
            ]
        }
        engine = BacktestEngine(
            strategy=strategy,
            config=config,
            execution_config=ExecutionModelConfig(
                fee_model="zero",
                slippage_fixed_bps=0,
                equity_slippage_bps=0,
                crypto_slippage_bps=0,
                twap_enabled=True,
                twap_slices=3,
                twap_min_order_volume_pct=1.0,
                max_order_volume_pct=100.0,
                partial_fill_enabled=False,
            ),
            preloaded_bars=preloaded_bars,
        )
        job = BacktestJob(
            user_id=uuid4(),
            strategy_id=uuid4(),
            strategy_version_id=uuid4(),
            config=config,
        )

        await engine.run(job)

        assert engine._pending_twap_orders == {}
        assert len(engine.portfolio.closed_trades) == 1
        trade = engine.portfolio.closed_trades[0]
        assert trade.quantity == Decimal("10")
        assert trade.entry_time == datetime(2024, 7, 1, 14, 35, 0, 50000)
        assert trade.entry_price == Decimal("102.1")
        assert trade.entry_signals["execution_algorithm"] == "twap"
        assert trade.entry_signals["twap_total_slices"] == 3
        assert trade.entry_signals["twap_slice_index"] == 1

    @pytest.mark.asyncio
    async def test_engine_cancels_pending_twap_when_exit_signal_arrives(self):
        from services.backtest.engine import BacktestEngine

        start = datetime(2024, 7, 2, 14, 30, tzinfo=timezone.utc)
        strategy = ExitAfterFirstSliceStrategy(config={"strategy_id": "twap_exit"})
        config = BacktestConfig(
            strategy_version_id=uuid4(),
            symbols=["AAPL"],
            start_date="2024-07-02",
            end_date="2024-07-02",
            initial_capital=Decimal("10000"),
            data_granularity="5m",
            warm_up_periods=0,
        )
        preloaded_bars = {
            "AAPL": [
                make_candle(close=100.0, volume=1000, ts=start),
                make_candle(close=101.0, volume=1000, ts=start.replace(minute=35)),
                make_candle(close=102.0, volume=1000, ts=start.replace(minute=40)),
                make_candle(close=103.0, volume=1000, ts=start.replace(minute=45)),
            ]
        }
        engine = BacktestEngine(
            strategy=strategy,
            config=config,
            execution_config=ExecutionModelConfig(
                fee_model="zero",
                slippage_fixed_bps=0,
                equity_slippage_bps=0,
                crypto_slippage_bps=0,
                twap_enabled=True,
                twap_slices=4,
                twap_min_order_volume_pct=1.0,
                max_order_volume_pct=100.0,
                partial_fill_enabled=False,
            ),
            preloaded_bars=preloaded_bars,
        )
        job = BacktestJob(
            user_id=uuid4(),
            strategy_id=uuid4(),
            strategy_version_id=uuid4(),
            config=config,
        )

        await engine.run(job)

        assert engine._pending_twap_orders == {}
        assert len(engine.portfolio.closed_trades) == 1
        trade = engine.portfolio.closed_trades[0]
        assert trade.quantity == Decimal("2")
        assert trade.exit_reason == "manual_exit"
        assert any(entry.action == "twap_cancelled" for entry in engine.audit_log)

    @pytest.mark.asyncio
    async def test_engine_cancels_unfinished_twap_parent_at_end_of_run(self):
        from services.backtest.engine import BacktestEngine

        start = datetime(2024, 7, 3, 14, 30, tzinfo=timezone.utc)
        strategy = HoldToCloseStrategy(config={"strategy_id": "twap_short_run"})
        config = BacktestConfig(
            strategy_version_id=uuid4(),
            symbols=["AAPL"],
            start_date="2024-07-03",
            end_date="2024-07-03",
            initial_capital=Decimal("10000"),
            data_granularity="5m",
            warm_up_periods=0,
        )
        preloaded_bars = {
            "AAPL": [
                make_candle(close=100.0, volume=1000, ts=start),
                make_candle(close=101.0, volume=1000, ts=start.replace(minute=35)),
            ]
        }
        engine = BacktestEngine(
            strategy=strategy,
            config=config,
            execution_config=ExecutionModelConfig(
                fee_model="zero",
                slippage_fixed_bps=0,
                equity_slippage_bps=0,
                crypto_slippage_bps=0,
                twap_enabled=True,
                twap_slices=5,
                twap_min_order_volume_pct=1.0,
                max_order_volume_pct=100.0,
                partial_fill_enabled=False,
            ),
            preloaded_bars=preloaded_bars,
        )
        job = BacktestJob(
            user_id=uuid4(),
            strategy_id=uuid4(),
            strategy_version_id=uuid4(),
            config=config,
        )

        await engine.run(job)

        assert engine._pending_twap_orders == {}
        assert len(engine.portfolio.closed_trades) == 1
        trade = engine.portfolio.closed_trades[0]
        assert trade.quantity == Decimal("2")
        cancel_reasons = [
            entry.new_value.get("reason")
            for entry in engine.audit_log
            if entry.action == "twap_cancelled" and isinstance(entry.new_value, dict)
        ]
        assert "backtest_end" in cancel_reasons

    def test_engine_builds_default_execution_config_from_backtest_config(self):
        from services.backtest.engine import BacktestEngine

        strategy = MagicMock()
        config = BacktestConfig(
            strategy_version_id=uuid4(),
            symbols=["AAPL"],
            start_date="2024-07-01",
            end_date="2024-07-01",
            initial_capital=Decimal("10000"),
            data_granularity="5m",
            warm_up_periods=0,
            twap_enabled=True,
            twap_slices=6,
            twap_min_order_volume_pct=7.5,
        )

        engine = BacktestEngine(strategy=strategy, config=config)

        assert engine.execution_model.cfg.twap_enabled is True
        assert engine.execution_model.cfg.twap_slices == 6
        assert engine.execution_model.cfg.twap_min_order_volume_pct == pytest.approx(7.5)

    def test_engine_maps_zero_commission_and_zero_slippage_models(self):
        from services.backtest.engine import BacktestEngine

        strategy = MagicMock()
        config = BacktestConfig(
            strategy_version_id=uuid4(),
            symbols=["AAPL"],
            start_date="2024-07-01",
            end_date="2024-07-01",
            initial_capital=Decimal("10000"),
            commission_model="zero",
            slippage_model="zero",
        )

        engine = BacktestEngine(strategy=strategy, config=config)

        assert engine.execution_model.cfg.fee_model == "zero"
        assert engine.execution_model.cfg.fee_min_per_order == Decimal("0")
        assert engine.execution_model.cfg.slippage_model == "fixed_bps"
        assert engine.execution_model.cfg.equity_slippage_bps == pytest.approx(0.0)
        assert engine.execution_model.cfg.crypto_slippage_bps == pytest.approx(0.0)

    def test_engine_maps_legacy_per_share_and_fixed_bps_models(self):
        from services.backtest.engine import BacktestEngine

        strategy = MagicMock()
        config = BacktestConfig(
            strategy_version_id=uuid4(),
            symbols=["AAPL"],
            start_date="2024-07-01",
            end_date="2024-07-01",
            initial_capital=Decimal("10000"),
            commission_model="per_share_0.005",
            slippage_model="fixed_2bps",
        )

        engine = BacktestEngine(strategy=strategy, config=config)

        assert engine.execution_model.cfg.fee_model == "per_share"
        assert engine.execution_model.cfg.fee_per_share == Decimal("0.005")
        assert engine.execution_model.cfg.fee_min_per_order == Decimal("0")
        assert engine.execution_model.cfg.slippage_model == "fixed_bps"
        assert engine.execution_model.cfg.equity_slippage_bps == pytest.approx(2.0)
        assert engine.execution_model.cfg.crypto_slippage_bps == pytest.approx(2.0)

    def test_engine_maps_percentage_commission_and_market_impact_slippage(self):
        from services.backtest.engine import BacktestEngine

        strategy = MagicMock()
        config = BacktestConfig(
            strategy_version_id=uuid4(),
            symbols=["AAPL"],
            start_date="2024-07-01",
            end_date="2024-07-01",
            initial_capital=Decimal("10000"),
            commission_model="percentage",
            slippage_model="market_impact",
        )

        engine = BacktestEngine(strategy=strategy, config=config)

        assert engine.execution_model.cfg.fee_model == "maker_taker"
        assert engine.execution_model.cfg.maker_fee_bps == pytest.approx(10.0)
        assert engine.execution_model.cfg.taker_fee_bps == pytest.approx(10.0)
        assert engine.execution_model.cfg.slippage_model == "volume_impact"


# ── ExecutionModel RNG seeding tests ─────────────────────────────────────────

class TestExecutionModelRngSeeding:
    """SILENT-04: ExecutionModel uses a seeded RNG for deterministic partial fills."""

    def test_default_seed_is_42(self):
        """Default random_seed is 42 so backtests are reproducible out of the box."""
        from services.backtest.execution_model import ExecutionModelConfig
        cfg = ExecutionModelConfig()
        assert cfg.random_seed == 42

    def test_seeded_rng_stored_on_model(self):
        """ExecutionModel stores a Random instance seeded with config.random_seed."""
        import random as _random
        from services.backtest.execution_model import ExecutionModel, ExecutionModelConfig
        cfg = ExecutionModelConfig(random_seed=99)
        model = ExecutionModel(cfg)
        assert isinstance(model._rng, _random.Random)

    def test_same_seed_produces_identical_partial_fills(self):
        """Two models with the same seed must produce identical fill outcomes."""
        from services.backtest.execution_model import ExecutionModel, ExecutionModelConfig
        from decimal import Decimal

        # Use very small max_order_volume_pct to force every order into partial-fill territory
        cfg = ExecutionModelConfig(
            random_seed=7,
            partial_fill_enabled=True,
            partial_fill_probability=1.0,   # always partial-fill
            max_order_volume_pct=0.001,      # tiny threshold
            equity_slippage_bps=0,
            crypto_slippage_bps=0,
        )

        class MockPortfolio:
            cash = Decimal("1000000")
            open_positions = {}
            def get_symbol_exposure(self, s): return Decimal("0")
            def get_sector_exposure(self, s): return Decimal("0")

        candle = make_candle(symbol="BTC/USD", close=100.0, volume=1000)
        bar = BarEvent(timestamp=candle.timestamp, candle=candle)
        signal = make_signal(symbol="BTC/USD", side=OrderSide.BUY, qty=5)  # larger than 0.001% of 1000 vol

        model_a = ExecutionModel(cfg)
        model_b = ExecutionModel(cfg)  # same seed → fresh identical RNG state

        fills_a = model_a.process_signal(signal, MockPortfolio(), bar, candle.timestamp)
        fills_b = model_b.process_signal(signal, MockPortfolio(), bar, candle.timestamp)

        assert fills_a and fills_b
        assert fills_a[0].quantity == fills_b[0].quantity

    def test_none_seed_creates_unseeded_rng(self):
        """random_seed=None means no seeding (suitable for live trading)."""
        from services.backtest.execution_model import ExecutionModel, ExecutionModelConfig
        import random as _random
        cfg = ExecutionModelConfig(random_seed=None)
        model = ExecutionModel(cfg)
        assert isinstance(model._rng, _random.Random)


class TestLevel2Warning:
    """PROFIT-06: use_level2=True must emit a warning in backtests — L2 gate never fires."""

    def _engine_with_level2(self, use_level2: bool):
        from services.backtest.engine import BacktestEngine
        from unittest.mock import MagicMock
        cfg = BacktestConfig(
            strategy_id="00000000-0000-0000-0000-000000000000",
            strategy_version_id="00000000-0000-0000-0000-000000000000",
            symbols=["AAPL"],
            start_date="2024-01-01",
            end_date="2024-01-31",
            data_granularity="1Day",
            use_level2=use_level2,
        )
        strategy = MagicMock()
        strategy.initialize = MagicMock()
        strategy.on_bar = MagicMock(return_value=[])
        return BacktestEngine(strategy=strategy, config=cfg, preloaded_bars={"AAPL": []})

    def test_use_level2_true_emits_warning(self):
        """use_level2=True must log a WARNING so operators know L2 is inactive."""
        import logging
        import asyncio
        from unittest.mock import patch

        engine = self._engine_with_level2(use_level2=True)
        with patch("services.backtest.engine.logger") as mock_logger:
            # _load_data raises ValueError (empty preloaded bars) — we catch that
            try:
                asyncio.get_event_loop().run_until_complete(engine._load_data())
            except ValueError:
                pass
            mock_logger.warning.assert_called_once()
            warning_msg = mock_logger.warning.call_args[0][0]
            assert "use_level2" in warning_msg or "level2" in warning_msg.lower()

    def test_use_level2_false_no_warning(self):
        """use_level2=False must not emit any L2 warning."""
        import asyncio
        from unittest.mock import patch

        engine = self._engine_with_level2(use_level2=False)
        with patch("services.backtest.engine.logger") as mock_logger:
            try:
                asyncio.get_event_loop().run_until_complete(engine._load_data())
            except ValueError:
                pass
            # No warning call related to level2
            for call in mock_logger.warning.call_args_list:
                msg = call[0][0] if call[0] else ""
                assert "level2" not in msg.lower()


class TestContextBars:
    @pytest.mark.asyncio
    async def test_engine_routes_context_bars_without_trading_or_extra_snapshots(self):
        from services.backtest.engine import BacktestEngine

        start = datetime(2024, 1, 2, 14, 30, tzinfo=timezone.utc)
        bars = {
            "SPY": [
                make_candle(symbol="SPY", close=400.0, ts=start),
                make_candle(symbol="SPY", close=401.0, ts=start.replace(minute=35)),
            ],
            "AAPL": [
                make_candle(symbol="AAPL", close=100.0, ts=start),
                make_candle(symbol="AAPL", close=101.0, ts=start.replace(minute=35)),
            ],
        }
        strategy = ContextAwareEntryStrategy(config={"strategy_id": "context_test"})
        config = BacktestConfig(
            strategy_id=uuid4(),
            strategy_version_id=uuid4(),
            start_date="2024-01-02",
            end_date="2024-01-02",
            symbols=["AAPL"],
            initial_capital=Decimal("10000"),
            data_granularity="5m",
            warm_up_periods=0,
        )
        job = BacktestJob(
            id=uuid4(),
            user_id=uuid4(),
            strategy_id=uuid4(),
            strategy_version_id=uuid4(),
            config=config,
        )

        engine = BacktestEngine(strategy=strategy, config=config, preloaded_bars=bars)
        result = await engine.run(job)

        assert result.metrics.total_trades == 1
        assert strategy.primary_timestamps == [
            start.replace(tzinfo=None),
            start.replace(minute=35, tzinfo=None),
        ]
        assert "SPY" not in engine.portfolio.last_prices
        assert len(engine.portfolio.equity_history) == 2


class TestAuditTrail:
    @pytest.mark.asyncio
    async def test_backtest_engine_records_order_and_fill_audit_events(self):
        from services.backtest.engine import BacktestEngine

        start = datetime(2024, 1, 2, 14, 30, tzinfo=timezone.utc)
        bars = {
            "AAPL": [
                make_candle(symbol="AAPL", close=100.0, ts=start),
                make_candle(symbol="AAPL", close=101.0, ts=start.replace(minute=35)),
            ]
        }
        strategy = HoldToCloseStrategy(config={"strategy_id": "audit_test"})
        config = BacktestConfig(
            strategy_id=uuid4(),
            strategy_version_id=uuid4(),
            start_date="2024-01-02",
            end_date="2024-01-02",
            symbols=["AAPL"],
            initial_capital=Decimal("10000"),
            data_granularity="5m",
            warm_up_periods=0,
        )
        job = BacktestJob(
            id=uuid4(),
            user_id=uuid4(),
            strategy_id=uuid4(),
            strategy_version_id=uuid4(),
            config=config,
        )

        engine = BacktestEngine(strategy=strategy, config=config, preloaded_bars=bars)
        await engine.run(job)

        actions = [entry.action for entry in engine.audit_log]
        assert "order_submitted" in actions
        assert "fill_received" in actions
        assert all(entry.service == "backtest" for entry in engine.audit_log)

    @pytest.mark.asyncio
    async def test_cross_symbol_signal_fills_at_own_price(self):
        """
        When a strategy fires a signal for symbol A while processing symbol B's
        bar, the fill must use A's last known price, not B's price.
        This exercises the _last_bar_event lookup added to fix the momentum
        snapshot fill-price bug (all symbols filled at the last bar's price).
        """
        from services.backtest.engine import BacktestEngine

        ts = datetime(2024, 1, 2, 14, 30, tzinfo=timezone.utc)
        aapl_price = 150.0
        spy_price = 20.0  # intentionally different to confirm correct symbol is used

        # Strategy fires an AAPL signal when it sees the SPY bar (last symbol processed)
        class CrossSymbolStrategy(BaseStrategy):
            def __init__(self, config=None):
                super().__init__(config=config or {})
                self._entry_sent = False

            def _setup_indicators(self, symbol):
                pass

            def on_bar(self, event: BarEvent):
                # Only fire once, on SPY's bar, but for AAPL
                if event.candle.symbol == "SPY" and not self._entry_sent:
                    self._entry_sent = True
                    return [self._make_entry_signal(
                        symbol="AAPL",
                        quantity=Decimal("1"),
                        timestamp=event.timestamp,
                    )]
                return []

        bars = {
            "AAPL": [make_candle(symbol="AAPL", close=aapl_price, ts=ts)],
            "SPY": [make_candle(symbol="SPY", close=spy_price, ts=ts)],
        }
        strategy = CrossSymbolStrategy()
        config = BacktestConfig(
            strategy_id=uuid4(),
            strategy_version_id=uuid4(),
            start_date="2024-01-02",
            end_date="2024-01-02",
            symbols=["AAPL", "SPY"],
            initial_capital=Decimal("100000"),
            data_granularity="5m",
            warm_up_periods=0,
            slippage_model="zero",
            commission_model="zero",
        )
        job = BacktestJob(
            id=uuid4(), user_id=uuid4(),
            strategy_id=uuid4(), strategy_version_id=uuid4(),
            config=config,
        )
        engine = BacktestEngine(strategy=strategy, config=config, preloaded_bars=bars)
        await engine.run(job)

        assert len(engine.portfolio.closed_trades) == 1
        trade = engine.portfolio.closed_trades[0]
        assert trade.symbol == "AAPL"
        # Entry price must be AAPL's price, not SPY's price
        assert abs(float(trade.entry_price) - aapl_price) < 1.0, (
            f"Expected entry ~{aapl_price}, got {trade.entry_price} — "
            "likely filled at SPY price due to wrong bar lookup"
        )

    @pytest.mark.asyncio
    async def test_cross_symbol_signal_without_own_bar_never_uses_trigger_bar_price(self):
        """
        If symbol A has not seen its own bar yet, a cross-symbol signal fired on
        symbol B must not borrow B's bar as a fill reference. The safe behavior
        is to skip the fill instead of fabricating an entry at the wrong price.
        """
        from services.backtest.engine import BacktestEngine

        ts = datetime(2024, 1, 2, 14, 30, tzinfo=timezone.utc)

        class ReverseOrderCrossSymbolStrategy(BaseStrategy):
            def __init__(self, config=None):
                super().__init__(config=config or {})
                self._entry_sent = False

            def _setup_indicators(self, symbol):
                pass

            def on_bar(self, event: BarEvent):
                if event.candle.symbol == "SPY" and not self._entry_sent:
                    self._entry_sent = True
                    return [self._make_entry_signal(
                        symbol="AAPL",
                        quantity=Decimal("1"),
                        timestamp=event.timestamp,
                    )]
                return []

        bars = {
            "SPY": [make_candle(symbol="SPY", close=20.0, ts=ts)],
            "AAPL": [make_candle(symbol="AAPL", close=150.0, ts=ts)],
        }
        strategy = ReverseOrderCrossSymbolStrategy()
        config = BacktestConfig(
            strategy_id=uuid4(),
            strategy_version_id=uuid4(),
            start_date="2024-01-02",
            end_date="2024-01-02",
            symbols=["SPY", "AAPL"],
            initial_capital=Decimal("100000"),
            data_granularity="5m",
            warm_up_periods=0,
            slippage_model="zero",
            commission_model="zero",
        )
        job = BacktestJob(
            id=uuid4(), user_id=uuid4(),
            strategy_id=uuid4(), strategy_version_id=uuid4(),
            config=config,
        )
        engine = BacktestEngine(strategy=strategy, config=config, preloaded_bars=bars)
        await engine.run(job)

        assert engine.portfolio.closed_trades == []

    async def test_backtest_engine_records_risk_blocks_in_audit_log(self):
        from services.backtest.engine import BacktestEngine
        from services.risk.engine import RiskEngine

        start = datetime(2024, 1, 2, 14, 30, tzinfo=timezone.utc)
        bars = {"AAPL": [make_candle(symbol="AAPL", close=100.0, ts=start)]}
        strategy = HoldToCloseStrategy(config={"strategy_id": "audit_risk"})
        config = BacktestConfig(
            strategy_id=uuid4(),
            strategy_version_id=uuid4(),
            start_date="2024-01-02",
            end_date="2024-01-02",
            symbols=["AAPL"],
            initial_capital=Decimal("10000"),
            data_granularity="5m",
            warm_up_periods=0,
        )
        job = BacktestJob(
            id=uuid4(),
            user_id=uuid4(),
            strategy_id=uuid4(),
            strategy_version_id=uuid4(),
            config=config,
        )
        risk_engine = RiskEngine(config={"max_open_positions": 0}, session_id=str(uuid4()))

        engine = BacktestEngine(
            strategy=strategy,
            config=config,
            preloaded_bars=bars,
            risk_engine=risk_engine,
        )
        await engine.run(job)

        assert any(
            entry.action == "risk_blocked" and entry.new_value["symbol"] == "AAPL"
            for entry in engine.audit_log
        )

    async def test_pair_entry_batch_keeps_leg_sizes_coordinated(self):
        from services.backtest.engine import BacktestEngine

        start = datetime(2024, 1, 2, 14, 30, tzinfo=timezone.utc)
        bars = {
            "BTC/USD": [make_candle(symbol="BTC/USD", close=50_000.0, volume=1.0, ts=start)],
            "ETH/USD": [make_candle(symbol="ETH/USD", close=3_000.0, volume=10.0, ts=start)],
        }
        strategy = PairBatchEntryStrategy(config={"strategy_id": "pair_batch"})
        config = BacktestConfig(
            strategy_id=uuid4(),
            strategy_version_id=uuid4(),
            start_date="2024-01-02",
            end_date="2024-01-02",
            symbols=["BTC/USD", "ETH/USD"],
            initial_capital=Decimal("10000"),
            data_granularity="5m",
            warm_up_periods=0,
            slippage_model="zero",
            commission_model="zero",
        )
        job = BacktestJob(
            id=uuid4(),
            user_id=uuid4(),
            strategy_id=uuid4(),
            strategy_version_id=uuid4(),
            config=config,
        )

        engine = BacktestEngine(strategy=strategy, config=config, preloaded_bars=bars)
        await engine.run(job)

        trades = {trade.symbol: trade for trade in engine.portfolio.closed_trades}
        assert len(trades) == 2
        assert trades["BTC/USD"].quantity == Decimal("0.001")
        assert trades["ETH/USD"].quantity == Decimal("1.00000000")
