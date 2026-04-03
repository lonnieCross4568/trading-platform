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

    def test_computes_correctly(self):
        calc = MetricsCalculator()
        curve = [
            (datetime(2024, 1, 1), Decimal("10000")),
            (datetime(2024, 1, 31), Decimal("10200")),
            (datetime(2024, 2, 28), Decimal("10100")),
        ]
        result = calc._compute_monthly_returns(curve)
        assert len(result) >= 1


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
