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
    MonteCarloAnalysis,
    MonteCarloPercentiles,
    PerformanceMetrics,
    ScenarioAnalysis,
    ScenarioSummary,
    TradeRecord,
)


class MetricsCalculator:
    """
    Computes comprehensive performance metrics from a completed backtest portfolio.
    """

    TRADING_DAYS_PER_YEAR = 252
    HISTORICAL_VAR_LOOKBACK_DAYS = 252
    RISK_FREE_RATE = 0.05  # 5% annualized risk-free rate
    MONTE_CARLO_SIMULATIONS = 1000
    MONTE_CARLO_SEED = 42

    def compute(
        self,
        job: BacktestJob,
        portfolio: Any,
        config: BacktestConfig,
    ) -> BacktestResult:
        trades = portfolio.closed_trades
        equity_curve = portfolio.equity_history  # list of (timestamp, equity)

        exposure_history = getattr(portfolio, "exposure_history", [])
        metrics = self._compute_metrics(
            initial_capital=float(config.initial_capital),
            equity_curve=equity_curve,
            trades=trades,
            exposure_history=exposure_history,
        )

        per_symbol = self._compute_per_symbol(trades, float(config.initial_capital))
        regime_analysis = self._compute_regime_analysis(equity_curve, portfolio.regime_log)
        monthly_returns = self._compute_monthly_returns(equity_curve)
        risk_warnings = self._generate_risk_warnings(metrics, per_symbol)

        return BacktestResult(
            job_id=job.id,
            strategy_id=job.strategy_id,
            strategy_version=0,
            strategy_version_id=job.strategy_version_id,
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
        exposure_history: list[tuple] | None = None,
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
        value_at_risk_95_pct, conditional_value_at_risk_95_pct = (
            self._historical_var_cvar_pct(daily_returns)
        )

        # Trade statistics
        if trades:
            winners = [t for t in trades if float(t.net_pnl) > 0]
            losers = [t for t in trades if float(t.net_pnl) <= 0]
            win_rate = len(winners) / len(trades)
            avg_win = statistics.mean([float(t.net_pnl) / float(t.entry_price * t.quantity) for t in winners]) if winners else 0.0
            avg_loss = statistics.mean([float(t.net_pnl) / float(t.entry_price * t.quantity) for t in losers]) if losers else 0.0
            gross_profit = sum(float(t.net_pnl) for t in winners)
            gross_loss = abs(sum(float(t.net_pnl) for t in losers))
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf") if gross_profit > 0 else 0.0
            expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)
            total_commission = sum(float(t.commission) for t in trades)
            avg_hold = statistics.mean([t.hold_duration_minutes for t in trades]) if trades else 0.0
        else:
            win_rate = avg_win = avg_loss = 0.0
            gross_profit = gross_loss = profit_factor = expectancy = total_commission = avg_hold = 0.0

        trading_days = max(len(set(str(e[0].date()) for e in equity_curve)), 1)
        avg_trades_per_day = len(trades) / trading_days if trading_days > 0 else 0

        # Average exposure — mean fraction of equity deployed across all snapshots
        exposures = [exposure for _, exposure in (exposure_history or [])]
        avg_exposure_pct = statistics.mean(exposures) * 100 if exposures else 0.0

        # Annualised turnover — total entry notional / (capital × years)
        if trades and trading_days > 0:
            total_entry_notional = sum(float(t.entry_price * t.quantity) for t in trades)
            years = trading_days / self.TRADING_DAYS_PER_YEAR
            turnover_annualized = total_entry_notional / (initial_capital * years)
        else:
            turnover_annualized = 0.0

        monte_carlo = self._compute_monte_carlo_analysis(
            initial_capital=initial_capital,
            trades=trades,
        )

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
            avg_exposure_pct=round(avg_exposure_pct, 4),
            turnover_annualized=round(turnover_annualized, 4),
            value_at_risk_95_pct=value_at_risk_95_pct,
            conditional_value_at_risk_95_pct=conditional_value_at_risk_95_pct,
            monte_carlo=monte_carlo,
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

    def _historical_var_cvar_pct(self, daily_returns: list[float]) -> tuple[float, float]:
        """Historical 1-day VaR/CVaR using the most recent daily equity returns."""
        if not daily_returns:
            return 0.0, 0.0

        sample = np.array(
            daily_returns[-self.HISTORICAL_VAR_LOOKBACK_DAYS:],
            dtype=float,
        )
        cutoff = float(np.percentile(sample, 5))
        tail = sample[sample <= cutoff]
        value_at_risk_95_pct = max(0.0, -cutoff * 100.0)
        conditional_value_at_risk_95_pct = max(
            0.0,
            -float(np.mean(tail)) * 100.0 if tail.size else 0.0,
        )
        return value_at_risk_95_pct, conditional_value_at_risk_95_pct

    def _annualize_return(self, total_return: float, trading_days: int) -> float:
        if trading_days <= 0:
            return 0.0

        # A strategy can drive simulated equity to zero or below before the
        # portfolio model liquidates. Once the ending equity is non-positive,
        # annualizing the growth factor would require raising a negative base
        # to a fractional power, which produces a complex number.
        growth_factor = 1.0 + total_return
        if growth_factor <= 0:
            return -1.0

        annualized = growth_factor ** (self.TRADING_DAYS_PER_YEAR / trading_days) - 1
        if not math.isfinite(annualized):
            return -1.0 if annualized < 0 else 0.0
        return annualized

    def _sharpe_ratio(self, daily_returns: list[float]) -> float:
        if len(daily_returns) < 2:
            return 0.0
        daily_rf = self.RISK_FREE_RATE / self.TRADING_DAYS_PER_YEAR
        excess = [r - daily_rf for r in daily_returns]
        mean_excess = statistics.mean(excess)
        std_excess = statistics.stdev(excess)
        if std_excess == 0:
            if mean_excess > 0:
                return float("inf")
            elif mean_excess < 0:
                return float("-inf")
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
        if len(downside) < 2:
            return 0.0
        downside_std = statistics.stdev(downside)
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

    def _trades_to_daily_returns(
        self,
        trades: list[TradeRecord],
        *,
        pnl_attr: str = "gross_pnl",
    ) -> list[float]:
        """Expand each trade into per-calendar-day returns for Sharpe calculation.

        A 10-day trade with a 5% gain contributes ~0.49%/day for 10 days,
        correctly weighting it against a 1-day trade. Using raw P&L/capital
        as a return series (the old approach) mixes short and long-duration
        trades as equally-weighted observations, which distorts standard deviation
        and makes the Sharpe meaningless for per-symbol analysis.
        """
        daily_rets: list[float] = []
        for t in trades:
            if t.exit_time is None or float(t.entry_price) <= 0 or t.exit_price is None:
                continue
            hold_days = max(int((t.exit_time - t.entry_time).total_seconds() / 86400), 1)
            entry_notional = float(t.entry_price * t.quantity)
            if entry_notional <= 0:
                continue
            trade_return = float(getattr(t, pnl_attr, t.gross_pnl)) / entry_notional
            # Geometric daily return preserves compounding for feasible returns.
            # Shorts can lose more than 100% of entry notional, so fall back to
            # an arithmetic split instead of producing complex roots.
            if trade_return <= -1.0:
                daily_return = trade_return / hold_days
            else:
                daily_return = (1.0 + trade_return) ** (1.0 / hold_days) - 1.0
            daily_rets.extend([daily_return] * hold_days)
        return daily_rets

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
            daily_rets = self._trades_to_daily_returns(sym_trades)
            sharpe = self._sharpe_ratio(daily_rets) if len(daily_rets) > 1 else 0.0
            results.append({
                "symbol": symbol,
                "trades": len(sym_trades),
                "net_pnl": round(net_pnl, 2),
                "win_rate": round(win_rate, 3),
                "sharpe": round(sharpe, 2),
            })
        return sorted(results, key=lambda x: x["net_pnl"], reverse=True)

    def _compute_monte_carlo_analysis(
        self,
        *,
        initial_capital: float,
        trades: list[TradeRecord],
    ) -> MonteCarloAnalysis | None:
        if initial_capital <= 0 or not trades:
            return None

        trade_pnls = np.array([float(t.net_pnl) for t in trades], dtype=float)
        if trade_pnls.size == 0:
            return None

        rng = np.random.default_rng(self.MONTE_CARLO_SEED)
        sample_indices = rng.integers(
            low=0,
            high=trade_pnls.size,
            size=(self.MONTE_CARLO_SIMULATIONS, trade_pnls.size),
        )
        sampled_pnls = trade_pnls[sample_indices]
        path_equities = self._equity_paths_from_trade_pnls(
            initial_capital=initial_capital,
            sampled_pnls=sampled_pnls,
        )
        terminal_equity = path_equities[:, -1]
        terminal_return_pct = (terminal_equity / initial_capital - 1.0) * 100.0
        max_drawdown_pct = self._path_max_drawdowns_pct(path_equities)
        loss_tail_cutoff = float(np.percentile(terminal_return_pct, 5))
        loss_tail = terminal_return_pct[terminal_return_pct <= loss_tail_cutoff]

        return MonteCarloAnalysis(
            enabled=True,
            simulations=self.MONTE_CARLO_SIMULATIONS,
            seed=self.MONTE_CARLO_SEED,
            trade_count=len(trades),
            expected_return_pct=float(np.mean(terminal_return_pct)),
            expected_net_profit=float(np.mean(terminal_equity) - initial_capital),
            terminal_return_pct=self._summarize_percentiles(terminal_return_pct),
            terminal_equity=self._summarize_percentiles(terminal_equity),
            max_drawdown_pct=self._summarize_percentiles(max_drawdown_pct),
            risk_of_loss_pct=float(np.mean(terminal_equity < initial_capital) * 100.0),
            risk_of_10pct_drawdown_pct=float(np.mean(max_drawdown_pct >= 10.0) * 100.0),
            risk_of_20pct_drawdown_pct=float(np.mean(max_drawdown_pct >= 20.0) * 100.0),
            value_at_risk_95_pct=max(0.0, -loss_tail_cutoff),
            conditional_value_at_risk_95_pct=max(
                0.0,
                -float(np.mean(loss_tail)) if loss_tail.size else 0.0,
            ),
            scenarios=self._compute_scenario_analysis(
                initial_capital=initial_capital,
                trades=trades,
            ),
        )

    @staticmethod
    def _equity_paths_from_trade_pnls(
        *,
        initial_capital: float,
        sampled_pnls: np.ndarray,
    ) -> np.ndarray:
        cumulative_pnl = np.cumsum(sampled_pnls, axis=1)
        start_column = np.full((sampled_pnls.shape[0], 1), initial_capital, dtype=float)
        return np.concatenate((start_column, initial_capital + cumulative_pnl), axis=1)

    @staticmethod
    def _path_max_drawdowns_pct(path_equities: np.ndarray) -> np.ndarray:
        peaks = np.maximum.accumulate(path_equities, axis=1)
        drawdowns = np.divide(
            peaks - path_equities,
            peaks,
            out=np.zeros_like(path_equities, dtype=float),
            where=peaks > 0,
        )
        return np.max(drawdowns, axis=1) * 100.0

    def _summarize_percentiles(self, values: np.ndarray) -> MonteCarloPercentiles:
        if values.size == 0:
            return MonteCarloPercentiles()
        return MonteCarloPercentiles(
            mean=float(np.mean(values)),
            p05=float(np.percentile(values, 5)),
            p25=float(np.percentile(values, 25)),
            p50=float(np.percentile(values, 50)),
            p75=float(np.percentile(values, 75)),
            p95=float(np.percentile(values, 95)),
        )

    def _compute_scenario_analysis(
        self,
        *,
        initial_capital: float,
        trades: list[TradeRecord],
    ) -> ScenarioAnalysis:
        baseline = self._build_scenario_summary(
            name="baseline",
            label="Baseline",
            description="Realized trade order and costs from the completed backtest.",
            initial_capital=initial_capital,
            trades=trades,
        )

        double_commission_trades = [
            trade.model_copy(
                update={
                    "commission": Decimal(str(float(trade.commission) * 2.0)),
                    "net_pnl": Decimal(
                        str(float(trade.net_pnl) - float(trade.commission))
                    ),
                }
            )
            for trade in trades
        ]
        slippage_shock_trades = [
            self._trade_with_additional_cost(
                trade=trade,
                additional_cost=self._slippage_shock_cost(trade),
            )
            for trade in trades
        ]
        clustered_loss_trades = sorted(trades, key=lambda trade: float(trade.net_pnl))

        regime_filters: list[ScenarioSummary] = []
        regime_groups = self._group_trades_by_regime(trades)
        for regime_name in sorted(regime_groups):
            regime_trades = regime_groups[regime_name]
            regime_filters.append(
                self._build_scenario_summary(
                    name=f"regime_{regime_name}",
                    label=f"Entries in {regime_name}",
                    description=f"Only trades entered while the strategy tagged the regime as {regime_name}.",
                    initial_capital=initial_capital,
                    trades=regime_trades,
                )
            )

        return ScenarioAnalysis(
            baseline=baseline,
            stress_tests=[
                self._build_scenario_summary(
                    name="double_commission",
                    label="Double commission",
                    description="Applies the recorded commission cost twice to every trade.",
                    initial_capital=initial_capital,
                    trades=double_commission_trades,
                ),
                self._build_scenario_summary(
                    name="slippage_shock_10bps",
                    label="10 bps slippage shock",
                    description="Adds 10 bps of slippage on both entry and exit notionals.",
                    initial_capital=initial_capital,
                    trades=slippage_shock_trades,
                ),
                self._build_scenario_summary(
                    name="clustered_losses",
                    label="Clustered losses first",
                    description="Reorders the realized trades worst-to-best to stress path-dependent drawdown.",
                    initial_capital=initial_capital,
                    trades=clustered_loss_trades,
                ),
            ],
            regime_filters=regime_filters,
        )

    def _build_scenario_summary(
        self,
        *,
        name: str,
        label: str,
        description: str,
        initial_capital: float,
        trades: list[TradeRecord],
    ) -> ScenarioSummary:
        if initial_capital <= 0 or not trades:
            return ScenarioSummary(name=name, label=label, description=description)

        trade_pnls = [float(trade.net_pnl) for trade in trades]
        equity_path = [initial_capital]
        running_equity = initial_capital
        for pnl in trade_pnls:
            running_equity += pnl
            equity_path.append(running_equity)

        max_drawdown_pct = float(
            self._path_max_drawdowns_pct(np.array([equity_path], dtype=float))[0]
        )
        scenario_daily_returns = self._trades_to_daily_returns(
            trades,
            pnl_attr="net_pnl",
        )
        sharpe = (
            self._sharpe_ratio(scenario_daily_returns)
            if len(scenario_daily_returns) > 1
            else 0.0
        )

        net_profit = running_equity - initial_capital
        win_rate = sum(pnl > 0 for pnl in trade_pnls) / len(trade_pnls)
        return ScenarioSummary(
            name=name,
            label=label,
            description=description,
            trade_count=len(trades),
            total_return_pct=(net_profit / initial_capital) * 100.0,
            net_profit=net_profit,
            avg_trade_pnl=statistics.mean(trade_pnls),
            win_rate=win_rate,
            sharpe_ratio=sharpe,
            max_drawdown_pct=max_drawdown_pct,
            commission_total=sum(float(trade.commission) for trade in trades),
        )

    @staticmethod
    def _trade_with_additional_cost(
        *,
        trade: TradeRecord,
        additional_cost: float,
    ) -> TradeRecord:
        return trade.model_copy(
            update={
                "commission": Decimal(
                    str(float(trade.commission) + additional_cost)
                ),
                "net_pnl": Decimal(str(float(trade.net_pnl) - additional_cost)),
            }
        )

    @staticmethod
    def _slippage_shock_cost(trade: TradeRecord) -> float:
        if trade.exit_price is None:
            exit_notional = float(trade.entry_price * trade.quantity)
        else:
            exit_notional = float(trade.exit_price * trade.quantity)
        entry_notional = float(trade.entry_price * trade.quantity)
        return (entry_notional + exit_notional) * 0.001

    @staticmethod
    def _group_trades_by_regime(
        trades: list[TradeRecord],
    ) -> dict[str, list[TradeRecord]]:
        from collections import defaultdict

        grouped: dict[str, list[TradeRecord]] = defaultdict(list)
        for trade in trades:
            if not isinstance(trade.entry_signals, dict):
                continue
            regime = (
                trade.entry_signals.get("current_regime")
                or trade.entry_signals.get("regime")
            )
            if not regime:
                continue
            grouped[str(regime)].append(trade)
        return grouped

    def _compute_monthly_returns(
        self,
        equity_curve: list[tuple],
    ) -> list[dict[str, Any]]:
        if not equity_curve:
            return []

        from collections import defaultdict
        # Collect first and last equity snapshot per month
        monthly_first: dict[str, float] = {}
        monthly_last: dict[str, float] = {}
        for ts, equity in equity_curve:
            key = ts.strftime("%Y-%m")
            eq = float(equity)
            if key not in monthly_first:
                monthly_first[key] = eq
            monthly_last[key] = eq  # overwrites each time → final value wins

        results = []
        sorted_months = sorted(monthly_first.keys())
        for i, month in enumerate(sorted_months):
            if i == 0:
                # First month: return relative to the very first equity snapshot
                start_eq = monthly_first[month]
            else:
                # Subsequent months: start from the previous month's closing equity
                start_eq = monthly_last[sorted_months[i - 1]]
            end_eq = monthly_last[month]
            if start_eq > 0:
                monthly_return = (end_eq - start_eq) / start_eq * 100
                results.append({"month": month, "return_percent": round(monthly_return, 2)})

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
