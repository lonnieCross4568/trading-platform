"""
Performance metrics calculator for backtest results.
All calculations follow standard quant finance conventions.
"""
from __future__ import annotations

import math
import statistics
from decimal import Decimal
from typing import Any

import numpy as np

from core.models.entities import (
    BacktestConfig,
    BacktestJob,
    BacktestResult,
    PerformanceMetrics,
    TradeRecord,
)


class MetricsCalculator:
    """
    Computes comprehensive performance metrics from a completed backtest portfolio.
    """

    TRADING_DAYS_PER_YEAR = 252
    RISK_FREE_RATE = 0.05  # 5% annualized risk-free rate

    def compute(
        self,
        job: BacktestJob,
        portfolio: Any,
        config: BacktestConfig,
    ) -> BacktestResult:
        trades = portfolio.closed_trades
        equity_curve = portfolio.equity_history  # list of (timestamp, equity)

        metrics = self._compute_metrics(
            initial_capital=float(config.initial_capital),
            equity_curve=equity_curve,
            trades=trades,
        )

        per_symbol = self._compute_per_symbol(trades, float(config.initial_capital))
        regime_analysis = self._compute_regime_analysis(equity_curve, portfolio.regime_log)
        monthly_returns = self._compute_monthly_returns(equity_curve)
        risk_warnings = self._generate_risk_warnings(metrics, per_symbol)

        return BacktestResult(
            job_id=job.id,
            strategy_id=job.strategy_id,
            strategy_version=0,
            config=config,
            metrics=metrics,
            per_symbol_metrics=per_symbol,
            regime_analysis=regime_analysis,
            monthly_returns=monthly_returns,
            risk_warnings=risk_warnings,
        )

    def _compute_metrics(
        self,
        initial_capital: float,
        equity_curve: list[tuple],
        trades: list[TradeRecord],
    ) -> PerformanceMetrics:
        if not equity_curve:
            return PerformanceMetrics()

        equities = [float(e[1]) for e in equity_curve]
        final_equity = equities[-1]
        total_return = (final_equity - initial_capital) / initial_capital

        # Resample to true daily returns for Sharpe/Sortino (equity_curve may have intraday bars)
        daily_returns = self._equity_curve_to_daily_returns(equity_curve)
        trading_days_count = len(daily_returns)
        ann_return = self._annualize_return(total_return, max(trading_days_count, 1))

        # Risk-adjusted metrics
        sharpe = self._sharpe_ratio(daily_returns)
        sortino = self._sortino_ratio(daily_returns)
        max_dd, max_dd_duration = self._max_drawdown(equities, equity_curve)
        calmar = ann_return / max_dd if max_dd > 0 else 0.0

        # Trade statistics
        if trades:
            winners = [t for t in trades if float(t.net_pnl) > 0]
            losers = [t for t in trades if float(t.net_pnl) <= 0]
            win_rate = len(winners) / len(trades)
            avg_win = statistics.mean([float(t.net_pnl) / float(t.entry_price * t.quantity) for t in winners]) if winners else 0.0
            avg_loss = statistics.mean([float(t.net_pnl) / float(t.entry_price * t.quantity) for t in losers]) if losers else 0.0
            gross_profit = sum(float(t.net_pnl) for t in winners)
            gross_loss = abs(sum(float(t.net_pnl) for t in losers))
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else min(gross_profit / 0.01, 10.0) if gross_profit > 0 else 0.0
            expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)
            total_commission = sum(float(t.commission) for t in trades)
            avg_hold = statistics.mean([t.hold_duration_minutes for t in trades]) if trades else 0.0
        else:
            win_rate = avg_win = avg_loss = 0.0
            gross_profit = gross_loss = profit_factor = expectancy = total_commission = avg_hold = 0.0

        trading_days = max(len(set(str(e[0].date()) for e in equity_curve)), 1)
        avg_trades_per_day = len(trades) / trading_days if trading_days > 0 else 0

        return PerformanceMetrics(
            total_return_pct=total_return * 100,
            annualized_return_pct=ann_return * 100,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            max_drawdown_pct=max_dd * 100,
            max_drawdown_duration_days=max_dd_duration,
            win_rate=win_rate,
            loss_rate=1 - win_rate,
            profit_factor=profit_factor,
            avg_win_pct=avg_win * 100,
            avg_loss_pct=avg_loss * 100,
            expectancy_per_trade=expectancy,
            total_trades=len(trades),
            avg_trades_per_day=avg_trades_per_day,
            avg_holding_minutes=avg_hold,
            gross_profit=Decimal(str(round(gross_profit, 2))),
            gross_loss=Decimal(str(round(gross_loss, 2))),
            net_profit=Decimal(str(round(final_equity - initial_capital, 2))),
            commission_total=Decimal(str(round(total_commission, 2))),
            commission_drag_pct=(total_commission / initial_capital) * 100,
        )

    def _equity_to_daily_returns(self, equities: list[float]) -> list[float]:
        """Compute bar-to-bar returns. Use _equity_curve_to_daily_returns for Sharpe/Sortino."""
        if len(equities) < 2:
            return []
        return [
            (equities[i] - equities[i - 1]) / equities[i - 1]
            for i in range(1, len(equities))
            if equities[i - 1] > 0
        ]

    def _equity_curve_to_daily_returns(self, equity_curve: list[tuple]) -> list[float]:
        """Resample intraday equity snapshots to one-per-day end-of-day equity,
        then compute daily returns. Prevents 30m bar noise from inflating stddev."""
        if len(equity_curve) < 2:
            return []
        # Take the last snapshot for each calendar date
        daily: dict = {}
        for ts, eq in equity_curve:
            date_key = ts.date() if hasattr(ts, "date") else ts
            daily[date_key] = float(eq)
        sorted_equities = [v for _, v in sorted(daily.items())]
        if len(sorted_equities) < 2:
            return []
        return [
            (sorted_equities[i] - sorted_equities[i - 1]) / sorted_equities[i - 1]
            for i in range(1, len(sorted_equities))
            if sorted_equities[i - 1] > 0
        ]

    def _annualize_return(self, total_return: float, trading_days: int) -> float:
        if trading_days <= 0:
            return 0.0
        return (1 + total_return) ** (self.TRADING_DAYS_PER_YEAR / trading_days) - 1

    def _sharpe_ratio(self, daily_returns: list[float]) -> float:
        if len(daily_returns) < 2:
            return 0.0
        daily_rf = self.RISK_FREE_RATE / self.TRADING_DAYS_PER_YEAR
        excess = [r - daily_rf for r in daily_returns]
        mean_excess = statistics.mean(excess)
        std_excess = statistics.stdev(excess)
        if std_excess == 0:
            return 0.0
        return (mean_excess / std_excess) * math.sqrt(self.TRADING_DAYS_PER_YEAR)

    def _sortino_ratio(self, daily_returns: list[float]) -> float:
        if len(daily_returns) < 2:
            return 0.0
        daily_rf = self.RISK_FREE_RATE / self.TRADING_DAYS_PER_YEAR
        excess = [r - daily_rf for r in daily_returns]
        mean_excess = statistics.mean(excess)
        downside = [r for r in excess if r < 0]
        if not downside:
            return float("inf")
        downside_std = math.sqrt(statistics.mean([r ** 2 for r in downside]))
        if downside_std == 0:
            return 0.0
        return (mean_excess / downside_std) * math.sqrt(self.TRADING_DAYS_PER_YEAR)

    def _max_drawdown(
        self,
        equities: list[float],
        equity_curve: list[tuple],
    ) -> tuple[float, int]:
        peak = equities[0]
        max_dd = 0.0
        peak_idx = 0
        max_dd_start_idx = 0
        max_dd_end_idx = 0

        for i, equity in enumerate(equities):
            if equity > peak:
                peak = equity
                peak_idx = i
            dd = (peak - equity) / peak if peak > 0 else 0
            if dd > max_dd:
                max_dd = dd
                max_dd_start_idx = peak_idx
                max_dd_end_idx = i

        # Duration in days
        if max_dd_start_idx < max_dd_end_idx and equity_curve:
            start_dt = equity_curve[max_dd_start_idx][0]
            end_dt = equity_curve[max_dd_end_idx][0]
            duration = (end_dt - start_dt).days
        else:
            duration = 0

        return max_dd, duration

    def _compute_per_symbol(
        self,
        trades: list[TradeRecord],
        initial_capital: float,
    ) -> list[dict[str, Any]]:
        from collections import defaultdict
        symbol_trades: dict[str, list[TradeRecord]] = defaultdict(list)
        for trade in trades:
            symbol_trades[trade.symbol].append(trade)

        results = []
        for symbol, sym_trades in symbol_trades.items():
            net_pnl = sum(float(t.net_pnl) for t in sym_trades)
            winners = [t for t in sym_trades if float(t.net_pnl) > 0]
            win_rate = len(winners) / len(sym_trades) if sym_trades else 0
            daily_rets = [float(t.net_pnl) / initial_capital for t in sym_trades]
            sharpe = self._sharpe_ratio(daily_rets) if len(daily_rets) > 1 else 0.0
            results.append({
                "symbol": symbol,
                "trades": len(sym_trades),
                "net_pnl": round(net_pnl, 2),
                "win_rate": round(win_rate, 3),
                "sharpe": round(sharpe, 2),
            })
        return sorted(results, key=lambda x: x["net_pnl"], reverse=True)

    def _compute_monthly_returns(
        self,
        equity_curve: list[tuple],
    ) -> list[dict[str, Any]]:
        if not equity_curve:
            return []

        from collections import defaultdict
        monthly: dict[str, list[float]] = defaultdict(list)
        for ts, equity in equity_curve:
            key = ts.strftime("%Y-%m")
            monthly[key].append(float(equity))

        results = []
        prev_end = None
        for month, equities in sorted(monthly.items()):
            if prev_end and equities:
                monthly_return = (equities[-1] - prev_end) / prev_end * 100
                results.append({"month": month, "return_percent": round(monthly_return, 2)})
            prev_end = equities[-1] if equities else prev_end

        return results

    def _compute_regime_analysis(
        self,
        equity_curve: list[tuple],
        regime_log: list[tuple] | None,
    ) -> list[dict[str, Any]]:
        if not regime_log:
            return []

        from collections import defaultdict
        regime_metrics: dict[str, list[float]] = defaultdict(list)
        for _, regime, ret in regime_log:
            regime_metrics[regime].append(ret)

        results = []
        for regime, returns in regime_metrics.items():
            if len(returns) > 1:
                sharpe = self._sharpe_ratio(returns)
                win_rate = len([r for r in returns if r > 0]) / len(returns)
                results.append({
                    "regime": regime,
                    "periods": len(returns),
                    "sharpe": round(sharpe, 2),
                    "win_rate": round(win_rate, 3),
                })
        return results

    def _generate_risk_warnings(
        self,
        metrics: PerformanceMetrics,
        per_symbol: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        warnings = []

        # In-sample overfitting heuristic: Sharpe > 3 is suspicious
        if metrics.sharpe_ratio > 3.0:
            warnings.append({
                "type": "potential_overfitting",
                "message": f"Sharpe ratio of {metrics.sharpe_ratio:.2f} is unusually high. Run walk-forward validation.",
                "severity": "warning",
            })

        # High commission drag
        if metrics.commission_drag_pct > 5.0:
            warnings.append({
                "type": "high_commission_drag",
                "message": f"Commission drag of {metrics.commission_drag_pct:.1f}% significantly impacts returns. Consider reducing trade frequency.",
                "severity": "warning",
            })

        # Negative-Sharpe symbols
        negative_symbols = [s for s in per_symbol if s["sharpe"] < 0]
        if negative_symbols:
            syms = ", ".join(s["symbol"] for s in negative_symbols)
            warnings.append({
                "type": "negative_alpha_symbols",
                "message": f"Symbols with negative Sharpe: {syms}. Consider removing from universe.",
                "severity": "info",
            })

        # Drawdown severity
        if metrics.max_drawdown_pct > 20.0:
            warnings.append({
                "type": "high_drawdown",
                "message": f"Max drawdown of {metrics.max_drawdown_pct:.1f}% exceeds 20%. Review risk parameters.",
                "severity": "warning",
            })

        return warnings
