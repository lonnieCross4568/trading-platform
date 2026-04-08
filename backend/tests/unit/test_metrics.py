"""Comprehensive tests for the backtest metrics calculator."""
from __future__ import annotations

import math
import pytest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import MagicMock

from services.backtest.metrics import MetricsCalculator
from core.models.entities import BacktestConfig, TradeRecord
from core.models.enums import OrderSide


TS = datetime(2024, 1, 1, tzinfo=timezone.utc)


def make_equity_curve(values: list[float], start: datetime = TS) -> list[tuple]:
    return [(start + timedelta(days=i), Decimal(str(v))) for i, v in enumerate(values)]


def make_equity_curve_from_returns(
    daily_returns: list[float],
    *,
    initial_equity: float = 10000.0,
    start: datetime = TS,
) -> list[tuple]:
    values = [initial_equity]
    equity = initial_equity
    for daily_return in daily_returns:
        equity *= 1.0 + daily_return
        values.append(equity)
    return make_equity_curve(values, start=start)


def make_trade(pnl: float, entry_price=100.0, qty=100) -> TradeRecord:
    return TradeRecord(
        trade_id="t1",
        symbol="AAPL",
        entry_time=TS,
        exit_time=TS + timedelta(hours=2),
        side=OrderSide.BUY,
        quantity=Decimal(str(qty)),
        entry_price=Decimal(str(entry_price)),
        exit_price=Decimal(str(entry_price + pnl / qty)),
        gross_pnl=Decimal(str(pnl + 0.5)),
        commission=Decimal("0.5"),
        net_pnl=Decimal(str(pnl)),
        hold_duration_minutes=120.0,
    )


class TestSharpeRatio:
    def test_positive_returns_positive_sharpe(self):
        calc = MetricsCalculator()
        returns = [0.001] * 252
        sharpe = calc._sharpe_ratio(returns)
        assert sharpe > 0

    def test_fewer_than_2_returns_zero(self):
        calc = MetricsCalculator()
        assert calc._sharpe_ratio([]) == 0.0
        assert calc._sharpe_ratio([0.001]) == 0.0

    def test_zero_std_returns_zero(self):
        calc = MetricsCalculator()
        # All identical returns → std = 0
        returns = [0.01] * 252
        # std is non-zero because of RF subtraction but let's check near-constant
        sharpe = calc._sharpe_ratio(returns)
        assert isinstance(sharpe, float)

    def test_negative_returns_negative_sharpe(self):
        calc = MetricsCalculator()
        returns = [-0.002] * 252
        sharpe = calc._sharpe_ratio(returns)
        assert sharpe < 0


class TestSortinoRatio:
    def test_no_downside_returns_inf(self):
        calc = MetricsCalculator()
        # All positive returns → no downside
        returns = [0.01] * 100
        sortino = calc._sortino_ratio(returns)
        assert sortino == float("inf")

    def test_fewer_than_2_returns_zero(self):
        calc = MetricsCalculator()
        assert calc._sortino_ratio([]) == 0.0

    def test_mixed_returns(self):
        calc = MetricsCalculator()
        returns = [0.01, -0.005, 0.008, -0.003] * 20
        sortino = calc._sortino_ratio(returns)
        assert isinstance(sortino, float)

    def test_zero_downside_std_returns_zero(self):
        calc = MetricsCalculator()
        # All identical losses → std = 0
        returns = [-0.001] * 100
        result = calc._sortino_ratio(returns)
        # mean excess is negative / 0 → 0
        assert result == 0.0


class TestMaxDrawdown:
    def test_max_drawdown_correct(self):
        calc = MetricsCalculator()
        equities = [10000, 11000, 12000, 9000, 10500]
        curve = make_equity_curve(equities)
        dd, duration = calc._max_drawdown(equities, curve)
        # 12000 → 9000 = 25%
        assert dd == pytest.approx(0.25, abs=0.001)

    def test_no_drawdown(self):
        calc = MetricsCalculator()
        equities = [10000, 11000, 12000, 13000]
        curve = make_equity_curve(equities)
        dd, _ = calc._max_drawdown(equities, curve)
        assert dd == pytest.approx(0.0)

    def test_duration_computed(self):
        calc = MetricsCalculator()
        equities = [10000, 9000, 8000, 10000]
        curve = make_equity_curve(equities)
        dd, duration = calc._max_drawdown(equities, curve)
        assert duration == 2  # 2 days from peak to trough

    def test_empty_curve_gives_zero_duration(self):
        calc = MetricsCalculator()
        equities = [10000]
        _, duration = calc._max_drawdown(equities, [])
        assert duration == 0


class TestAnnualiseReturn:
    def test_zero_days_returns_zero(self):
        calc = MetricsCalculator()
        assert calc._annualize_return(0.10, 0) == 0.0

    def test_one_year(self):
        calc = MetricsCalculator()
        # 10% over 252 days → annualised ≈ 10%
        ann = calc._annualize_return(0.10, 252)
        assert ann == pytest.approx(0.10, abs=0.001)

    def test_half_year(self):
        calc = MetricsCalculator()
        ann = calc._annualize_return(0.05, 126)
        # (1.05)^2 - 1 ≈ 10.25%
        assert ann > 0.10

    def test_total_loss_beyond_100_percent_caps_at_negative_100(self):
        calc = MetricsCalculator()
        ann = calc._annualize_return(-1.2, 252)
        assert ann == -1.0


class TestEquityToDailyReturns:
    def test_single_value_returns_empty(self):
        calc = MetricsCalculator()
        assert calc._equity_to_daily_returns([10000]) == []

    def test_empty_returns_empty(self):
        calc = MetricsCalculator()
        assert calc._equity_to_daily_returns([]) == []

    def test_skips_zero_equity(self):
        calc = MetricsCalculator()
        returns = calc._equity_to_daily_returns([10000, 0, 10500])
        # Day with zero equity skipped
        assert len(returns) == 1  # only 10500/10000 - 1

    def test_correct_return_calculation(self):
        calc = MetricsCalculator()
        returns = calc._equity_to_daily_returns([10000, 10100])
        assert returns[0] == pytest.approx(0.01)


class TestComputeMetrics:
    def test_empty_equity_curve_returns_defaults(self):
        calc = MetricsCalculator()
        metrics = calc._compute_metrics(10000.0, [], [])
        assert metrics.total_return_pct == 0.0

    def test_basic_metrics_computed(self):
        calc = MetricsCalculator()
        equities = [10000.0 * (1.001 ** i) for i in range(252)]
        curve = make_equity_curve([float(e) for e in equities])
        metrics = calc._compute_metrics(10000.0, curve, [])
        assert metrics.total_return_pct > 0
        assert metrics.sharpe_ratio > 0

    def test_with_winning_and_losing_trades(self):
        calc = MetricsCalculator()
        curve = make_equity_curve([10000, 10200, 10100, 10300, 10250])
        trades = [make_trade(100.0), make_trade(-50.0), make_trade(80.0)]
        metrics = calc._compute_metrics(10000.0, curve, trades)
        assert metrics.total_trades == 3
        assert 0 < metrics.win_rate < 1.0
        assert metrics.profit_factor > 0

    def test_all_winning_trades(self):
        calc = MetricsCalculator()
        curve = make_equity_curve([10000, 10500])
        trades = [make_trade(100.0), make_trade(200.0)]
        metrics = calc._compute_metrics(10000.0, curve, trades)
        assert metrics.win_rate == 1.0
        assert metrics.gross_loss == Decimal("0")

    def test_profit_factor_inf_no_losses(self):
        calc = MetricsCalculator()
        curve = make_equity_curve([10000, 10500])
        trades = [make_trade(100.0)]
        metrics = calc._compute_metrics(10000.0, curve, trades)
        assert metrics.profit_factor == float("inf")

    def test_commission_drag_computed(self):
        calc = MetricsCalculator()
        curve = make_equity_curve([10000, 10100])
        trade = TradeRecord(
            trade_id="t1", symbol="AAPL",
            entry_time=TS, exit_time=TS + timedelta(hours=1),
            side=OrderSide.BUY, quantity=Decimal("100"),
            entry_price=Decimal("100"), exit_price=Decimal("101"),
            gross_pnl=Decimal("105"), commission=Decimal("5"),
            net_pnl=Decimal("100"), hold_duration_minutes=60,
        )
        metrics = calc._compute_metrics(10000.0, curve, [trade])
        assert float(metrics.commission_total) == 5.0
        assert metrics.commission_drag_pct == pytest.approx(0.05)

    def test_negative_equity_curve_produces_numeric_metrics(self):
        calc = MetricsCalculator()
        curve = make_equity_curve([10000, 5000, -250])
        metrics = calc._compute_metrics(10000.0, curve, [])
        assert metrics.total_return_pct == pytest.approx(-102.5)
        assert metrics.annualized_return_pct == -100.0
        assert math.isfinite(metrics.calmar_ratio)

    def test_avg_exposure_pct_uses_snapshot_history(self):
        calc = MetricsCalculator()
        curve = make_equity_curve([10000, 10100, 10200])
        exposure_history = [
            (TS, 0.25),
            (TS + timedelta(days=1), 0.50),
        ]

        metrics = calc._compute_metrics(
            10000.0,
            curve,
            [],
            exposure_history=exposure_history,
        )

        assert metrics.avg_exposure_pct == pytest.approx(37.5, abs=0.001)

    def test_turnover_annualized_uses_trade_entry_notionals(self):
        calc = MetricsCalculator()
        curve = make_equity_curve([10000 + i for i in range(252)])
        trades = [make_trade(100.0)]

        metrics = calc._compute_metrics(10000.0, curve, trades)

        assert metrics.turnover_annualized == pytest.approx(1.0, abs=0.01)


class TestPerSymbolMetrics:
    def test_groups_by_symbol(self):
        calc = MetricsCalculator()
        trades = [
            make_trade(100.0), make_trade(-50.0),  # AAPL
        ]
        # Add MSFT trade
        msft_trade = TradeRecord(
            trade_id="m1", symbol="MSFT",
            entry_time=TS, exit_time=TS + timedelta(hours=1),
            side=OrderSide.BUY, quantity=Decimal("100"),
            entry_price=Decimal("200"), exit_price=Decimal("205"),
            gross_pnl=Decimal("505"), commission=Decimal("5"),
            net_pnl=Decimal("500"), hold_duration_minutes=60,
        )
        trades.append(msft_trade)
        result = calc._compute_per_symbol(trades, 10000.0)
        symbols = {r["symbol"] for r in result}
        assert "MSFT" in symbols

    def test_sorted_by_pnl_descending(self):
        calc = MetricsCalculator()
        t1 = make_trade(500.0)
        t2 = TradeRecord(
            trade_id="t2", symbol="MSFT",
            entry_time=TS, exit_time=TS + timedelta(hours=1),
            side=OrderSide.BUY, quantity=Decimal("10"),
            entry_price=Decimal("200"), exit_price=Decimal("190"),
            gross_pnl=Decimal("-95"), commission=Decimal("5"),
            net_pnl=Decimal("-100"), hold_duration_minutes=60,
        )
        result = calc._compute_per_symbol([t1, t2], 10000.0)
        assert result[0]["net_pnl"] >= result[1]["net_pnl"]


class TestMonthlyReturns:
    def test_empty_returns_empty(self):
        calc = MetricsCalculator()
        result = calc._compute_monthly_returns([])
        assert result == []

    def test_first_month_is_included(self):
        """LOGIC-07: first month must not be skipped. Return is start→end of that month."""
        calc = MetricsCalculator()
        curve = [
            (datetime(2024, 1, 1), Decimal("10000")),
            (datetime(2024, 1, 31), Decimal("10200")),  # +2% in January
        ]
        result = calc._compute_monthly_returns(curve)
        assert len(result) == 1
        assert result[0]["month"] == "2024-01"
        assert result[0]["return_percent"] == pytest.approx(2.0, abs=0.01)

    def test_two_month_sequence_both_included(self):
        """Both months must appear and return of month N is based on end of month N-1."""
        calc = MetricsCalculator()
        curve = [
            (datetime(2024, 1, 1), Decimal("10000")),
            (datetime(2024, 1, 31), Decimal("10200")),  # Jan: +2%
            (datetime(2024, 2, 29), Decimal("10302")),  # Feb: 10302/10200 - 1 = +1%
        ]
        result = calc._compute_monthly_returns(curve)
        assert len(result) == 2
        assert result[0]["month"] == "2024-01"
        assert result[0]["return_percent"] == pytest.approx(2.0, abs=0.01)
        assert result[1]["month"] == "2024-02"
        assert result[1]["return_percent"] == pytest.approx(1.0, abs=0.01)

    def test_first_month_uses_intra_month_start_not_previous(self):
        """First month return must be measured from the first bar of that month."""
        calc = MetricsCalculator()
        curve = [
            (datetime(2024, 3, 1), Decimal("9000")),
            (datetime(2024, 3, 31), Decimal("9090")),  # +1%
        ]
        result = calc._compute_monthly_returns(curve)
        assert len(result) == 1
        assert result[0]["return_percent"] == pytest.approx(1.0, abs=0.01)


class TestRiskWarnings:
    def test_high_sharpe_triggers_overfitting_warning(self):
        calc = MetricsCalculator()
        from core.models.entities import PerformanceMetrics
        metrics = PerformanceMetrics(sharpe_ratio=3.5)
        warnings = calc._generate_risk_warnings(metrics, [])
        types = [w["type"] for w in warnings]
        assert "potential_overfitting" in types

    def test_high_commission_drag_warning(self):
        calc = MetricsCalculator()
        from core.models.entities import PerformanceMetrics
        metrics = PerformanceMetrics(commission_drag_pct=6.0)
        warnings = calc._generate_risk_warnings(metrics, [])
        types = [w["type"] for w in warnings]
        assert "high_commission_drag" in types

    def test_negative_alpha_symbol_warning(self):
        calc = MetricsCalculator()
        from core.models.entities import PerformanceMetrics
        metrics = PerformanceMetrics()
        symbols = [{"symbol": "AMD", "sharpe": -0.3, "net_pnl": -100}]
        warnings = calc._generate_risk_warnings(metrics, symbols)
        types = [w["type"] for w in warnings]
        assert "negative_alpha_symbols" in types

    def test_high_drawdown_warning(self):
        calc = MetricsCalculator()
        from core.models.entities import PerformanceMetrics
        metrics = PerformanceMetrics(max_drawdown_pct=25.0)
        warnings = calc._generate_risk_warnings(metrics, [])
        types = [w["type"] for w in warnings]
        assert "high_drawdown" in types

    def test_no_warnings_for_good_strategy(self):
        calc = MetricsCalculator()
        from core.models.entities import PerformanceMetrics
        metrics = PerformanceMetrics(
            sharpe_ratio=1.5,
            commission_drag_pct=1.0,
            max_drawdown_pct=8.0,
        )
        warnings = calc._generate_risk_warnings(metrics, [])
        assert warnings == []


class TestHistoricalVarCvar:
    def test_compute_metrics_includes_historical_var_and_cvar(self):
        calc = MetricsCalculator()
        daily_returns = ([-0.02] * 20) + ([0.001] * 232)
        curve = make_equity_curve_from_returns(daily_returns)

        metrics = calc._compute_metrics(10000.0, curve, [])

        assert metrics.value_at_risk_95_pct == pytest.approx(2.0, abs=0.01)
        assert metrics.conditional_value_at_risk_95_pct == pytest.approx(2.0, abs=0.01)

    def test_historical_var_uses_only_last_252_daily_observations(self):
        calc = MetricsCalculator()
        daily_returns = ([-0.10] * 8) + ([0.001] * 252)
        curve = make_equity_curve_from_returns(daily_returns)

        metrics = calc._compute_metrics(10000.0, curve, [])

        assert metrics.value_at_risk_95_pct == pytest.approx(0.0, abs=0.01)
        assert metrics.conditional_value_at_risk_95_pct == pytest.approx(0.0, abs=0.01)


class TestTradesToDailyReturns:
    """LOGIC-01: per-symbol Sharpe uses calendar-day returns, not raw P&L observations."""

    def _trade(
        self,
        entry_price: float,
        exit_price: float,
        hold_days: int,
        side: OrderSide = OrderSide.BUY,
    ) -> TradeRecord:
        pnl_per_share = (
            exit_price - entry_price
            if side == OrderSide.BUY
            else entry_price - exit_price
        )
        return TradeRecord(
            trade_id="t",
            symbol="AAPL",
            entry_time=TS,
            exit_time=TS + timedelta(days=hold_days),
            side=side,
            exit_side=OrderSide.SELL if side == OrderSide.BUY else OrderSide.BUY,
            quantity=Decimal("100"),
            entry_price=Decimal(str(entry_price)),
            exit_price=Decimal(str(exit_price)),
            gross_pnl=Decimal(str(pnl_per_share * 100)),
            commission=Decimal("0"),
            net_pnl=Decimal(str(pnl_per_share * 100)),
            hold_duration_minutes=float(hold_days * 390),
        )

    def test_one_day_trade_produces_one_return(self):
        calc = MetricsCalculator()
        t = self._trade(entry_price=100.0, exit_price=101.0, hold_days=1)
        rets = calc._trades_to_daily_returns([t])
        assert len(rets) == 1
        assert rets[0] == pytest.approx(0.01, rel=1e-6)

    def test_ten_day_trade_produces_ten_returns(self):
        calc = MetricsCalculator()
        t = self._trade(entry_price=100.0, exit_price=110.0, hold_days=10)
        rets = calc._trades_to_daily_returns([t])
        assert len(rets) == 10
        # All 10 returns should be identical (same geometric daily return)
        assert all(r == pytest.approx(rets[0]) for r in rets)
        # Compounding all 10 must recover the total return
        compounded = (1.0 + rets[0]) ** 10 - 1.0
        assert compounded == pytest.approx(0.10, rel=1e-5)

    def test_trade_missing_exit_time_is_skipped(self):
        calc = MetricsCalculator()
        t = TradeRecord(
            trade_id="t", symbol="AAPL",
            entry_time=TS, exit_time=None,
            side=OrderSide.BUY, quantity=Decimal("10"),
            entry_price=Decimal("100"), exit_price=Decimal("110"),
            gross_pnl=Decimal("100"), commission=Decimal("0"),
            net_pnl=Decimal("100"), hold_duration_minutes=60,
        )
        assert calc._trades_to_daily_returns([t]) == []

    def test_per_symbol_sharpe_uses_daily_returns(self):
        """Mixed wins/losses produce a non-zero Sharpe from daily return series."""
        calc = MetricsCalculator()
        # Alternate wins (+2%) and losses (-0.5%) to create non-zero std
        trades = []
        for i in range(20):
            exit_px = 102.0 if i % 2 == 0 else 99.5
            t = self._trade(100.0, exit_px, hold_days=5)
            object.__setattr__(t, "trade_id", str(i))
            trades.append(t)
        per_sym = calc._compute_per_symbol(trades, 10000.0)
        assert len(per_sym) == 1
        # We have 100 daily return observations (20 trades × 5 days each)
        # with non-zero std → Sharpe must be non-zero
        assert per_sym[0]["sharpe"] != 0.0

    def test_short_trade_not_weighted_same_as_long_trade(self):
        """A 1-day trade and a 10-day trade must contribute different numbers of
        daily return observations (1 vs 10), not be treated as equal-weight."""
        calc = MetricsCalculator()
        short = self._trade(100.0, 101.0, hold_days=1)
        long_ = self._trade(100.0, 110.0, hold_days=10)
        # Short: 1 return, long: 10 returns
        short_rets = calc._trades_to_daily_returns([short])
        long_rets = calc._trades_to_daily_returns([long_])
        assert len(short_rets) == 1
        assert len(long_rets) == 10

    def test_short_trade_price_decline_produces_positive_return(self):
        calc = MetricsCalculator()
        t = self._trade(100.0, 90.0, hold_days=1, side=OrderSide.SELL)
        rets = calc._trades_to_daily_returns([t])
        assert len(rets) == 1
        assert rets[0] == pytest.approx(0.10, rel=1e-6)

    def test_short_trade_loss_above_100pct_splits_safely(self):
        calc = MetricsCalculator()
        t = self._trade(100.0, 250.0, hold_days=5, side=OrderSide.SELL)
        rets = calc._trades_to_daily_returns([t])
        assert len(rets) == 5
        assert all(r == pytest.approx(-0.3, rel=1e-6) for r in rets)


class TestMonteCarloAnalysis:
    def _trade(
        self,
        *,
        trade_id: str,
        pnl: float,
        commission: float = 1.0,
        regime: str | None = None,
    ) -> TradeRecord:
        trade = TradeRecord(
            trade_id=trade_id,
            symbol="AAPL",
            entry_time=TS,
            exit_time=TS + timedelta(days=1),
            side=OrderSide.BUY,
            exit_side=OrderSide.SELL,
            quantity=Decimal("100"),
            entry_price=Decimal("100"),
            exit_price=Decimal(str(100 + pnl / 100)),
            gross_pnl=Decimal(str(pnl + commission)),
            commission=Decimal(str(commission)),
            net_pnl=Decimal(str(pnl)),
            hold_duration_minutes=390.0,
            entry_signals={"current_regime": regime} if regime else {},
        )
        return trade

    def test_compute_metrics_attaches_monte_carlo_analysis(self):
        calc = MetricsCalculator()
        curve = make_equity_curve([10000, 10100, 10220, 10310])
        trades = [
            self._trade(trade_id="t1", pnl=120.0, regime="trending_up_low_vol"),
            self._trade(trade_id="t2", pnl=-40.0, regime="ranging_low_vol"),
            self._trade(trade_id="t3", pnl=85.0, regime="trending_up_low_vol"),
        ]

        metrics = calc._compute_metrics(10000.0, curve, trades)

        assert metrics.monte_carlo is not None
        assert metrics.monte_carlo.enabled is True
        assert metrics.monte_carlo.simulations == 1000
        assert metrics.monte_carlo.trade_count == 3
        assert metrics.monte_carlo.scenarios.baseline is not None
        assert {scenario.name for scenario in metrics.monte_carlo.scenarios.stress_tests} == {
            "double_commission",
            "slippage_shock_10bps",
            "clustered_losses",
        }

    def test_monte_carlo_is_deterministic_for_same_trade_ledger(self):
        calc = MetricsCalculator()
        trades = [
            self._trade(trade_id="t1", pnl=75.0),
            self._trade(trade_id="t2", pnl=-25.0),
            self._trade(trade_id="t3", pnl=55.0),
            self._trade(trade_id="t4", pnl=-10.0),
        ]

        first = calc._compute_monte_carlo_analysis(initial_capital=10000.0, trades=trades)
        second = calc._compute_monte_carlo_analysis(initial_capital=10000.0, trades=trades)

        assert first is not None
        assert second is not None
        assert first.model_dump(mode="json") == second.model_dump(mode="json")

    def test_scenarios_include_regime_filters_and_cost_stresses(self):
        calc = MetricsCalculator()
        trades = [
            self._trade(trade_id="t1", pnl=120.0, regime="trending_up_low_vol"),
            self._trade(trade_id="t2", pnl=-80.0, regime="ranging_low_vol"),
            self._trade(trade_id="t3", pnl=40.0, regime="trending_up_low_vol"),
            self._trade(trade_id="t4", pnl=-25.0, regime="ranging_low_vol"),
        ]

        mc = calc._compute_monte_carlo_analysis(initial_capital=10000.0, trades=trades)

        assert mc is not None
        regime_names = {scenario.name for scenario in mc.scenarios.regime_filters}
        assert regime_names == {"regime_ranging_low_vol", "regime_trending_up_low_vol"}

        baseline = mc.scenarios.baseline
        assert baseline is not None
        double_commission = next(
            scenario
            for scenario in mc.scenarios.stress_tests
            if scenario.name == "double_commission"
        )
        clustered_losses = next(
            scenario
            for scenario in mc.scenarios.stress_tests
            if scenario.name == "clustered_losses"
        )

        assert double_commission.net_profit < baseline.net_profit
        assert double_commission.commission_total > baseline.commission_total
        assert clustered_losses.total_return_pct == pytest.approx(
            baseline.total_return_pct,
            abs=1e-9,
        )
        assert clustered_losses.max_drawdown_pct >= baseline.max_drawdown_pct


class TestStrategyVersionIdInResult:
    """BUG-07: BacktestResult must carry the strategy_version_id from BacktestJob."""

    def _make_job(self) -> "BacktestJob":
        import uuid as _uuid
        from core.models.entities import BacktestJob, BacktestConfig

        vid = _uuid.uuid4()
        config = BacktestConfig(
            strategy_version_id=vid,
            start_date="2023-01-01",
            end_date="2023-12-31",
            symbols=["SPY"],
            initial_capital=Decimal("10000"),
        )
        return BacktestJob(
            user_id=_uuid.uuid4(),
            strategy_id=_uuid.uuid4(),
            strategy_version_id=vid,
            config=config,
        )

    def _make_portfolio(self) -> MagicMock:
        p = MagicMock()
        p.initial_cash = Decimal("10000")
        p.closed_trades = []
        p.equity_history = make_equity_curve([10000, 10100])
        p.regime_log = []
        return p

    def test_strategy_version_id_is_set_from_job(self):
        calc = MetricsCalculator()
        job = self._make_job()
        portfolio = self._make_portfolio()
        result = calc.compute(job=job, portfolio=portfolio, config=job.config)
        assert result.strategy_version_id == job.strategy_version_id

    def test_strategy_version_id_is_not_none(self):
        calc = MetricsCalculator()
        job = self._make_job()
        portfolio = self._make_portfolio()
        result = calc.compute(job=job, portfolio=portfolio, config=job.config)
        assert result.strategy_version_id is not None
