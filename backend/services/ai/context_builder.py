"""
Builds the analysis context passed to the AI recommendation engine.
Assembles backtest metrics, live performance, regime data, and order book stats
into a structured, normalized context object.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

@dataclass
class AnalysisContext:
    strategy_name: str
    strategy_type: str
    strategy_version: int
    strategy_id: str
    account_equity: float
    scaling_tier: str
    current_regime: str
    current_parameters: dict[str, Any]
    adjustable_parameters: list[dict[str, Any]]
    backtest_metrics: list[dict[str, Any]]
    live_performance: dict[str, Any]
    regime_context: dict[str, Any]
    order_book_stats: dict[str, Any]


class ContextBuilder:
    """
    Assembles the full analysis context for the AI service.
    Normalizes raw data into a concise, structured format suitable for prompting.
    """

    def build(
        self,
        strategy_id: str,
        strategy_config: dict[str, Any],
        backtest_results: list[dict[str, Any]],
        live_performance: dict[str, Any],
        regime_data: dict[str, Any] | None = None,
        order_book_data: dict[str, Any] | None = None,
        account_equity: float = 10000.0,
        scaling_tier: str = "small",
    ) -> AnalysisContext:
        return AnalysisContext(
            strategy_name=strategy_config.get("name", "Unknown"),
            strategy_type=strategy_config.get("type", "unknown"),
            strategy_version=strategy_config.get("version", 1),
            strategy_id=strategy_id,
            account_equity=account_equity,
            scaling_tier=scaling_tier,
            current_regime=regime_data.get("regime", "unknown") if regime_data else "unknown",
            current_parameters=self._extract_parameters(strategy_config),
            adjustable_parameters=self._extract_adjustable_parameters(strategy_config),
            backtest_metrics=self._normalize_backtest_metrics(backtest_results),
            live_performance=self._normalize_live_performance(live_performance),
            regime_context=self._normalize_regime(regime_data or {}),
            order_book_stats=self._normalize_order_book(order_book_data or {}),
        )

    def _extract_parameters(self, config: dict) -> dict[str, Any]:
        """Extract current parameter values in a flat, readable format."""
        params_list = config.get("parameters", [])
        if params_list:
            return {p["name"]: p["value"] for p in params_list}
        # Fall back to flattening the nested config structure
        return self._flatten_config(config)

    def _extract_adjustable_parameters(self, config: dict) -> list[dict[str, Any]]:
        """Extract parameters marked as AI-adjustable with their bounds."""
        params_list = config.get("parameters", [])
        if params_list:
            return [
                {
                    "name": p["name"],
                    "current_value": p["value"],
                    "type": p.get("type", "float"),
                    "min": p.get("min_value"),
                    "max": p.get("max_value"),
                    "description": p.get("description", ""),
                }
                for p in params_list
                if p.get("ai_adjustable", True)
            ]
        # Fall back: flatten all numeric leaf values in the config as adjustable.
        flat = self._flatten_config(config)
        return [
            {"name": k, "current_value": v, "type": "float" if isinstance(v, float) else "int", "min": None, "max": None, "description": ""}
            for k, v in flat.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]

    def _flatten_config(self, config: dict, prefix: str = "", skip: set | None = None) -> dict[str, Any]:
        """Recursively flatten nested config dict into dot-notation keys (for display only)."""
        if skip is None:
            skip = {"name", "type", "version", "description", "parameters", "aiAssistance", "dataSources", "universe"}
        result: dict[str, Any] = {}
        for k, v in config.items():
            if k in skip:
                continue
            full_key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
            if isinstance(v, dict):
                result.update(self._flatten_config(v, prefix=full_key, skip=set()))
            elif isinstance(v, (int, float, bool, str)):
                result[full_key] = v
        return result

    def _normalize_backtest_metrics(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Normalize last 3 backtest results into a compact summary."""
        normalized = []
        for result in results[-3:]:
            m = result.get("metrics") or {}
            cfg = result.get("config") or {}
            period = (
                f"{cfg['start_date']} to {cfg['end_date']}"
                if cfg.get("start_date") and cfg.get("end_date")
                else "unknown"
            )
            normalized.append({
                "version": result.get("strategy_version", "unknown"),
                "period": period,
                "total_return_pct": m.get("total_return_pct", 0.0),
                "sharpe_ratio": m.get("sharpe_ratio", 0.0),
                "sortino_ratio": m.get("sortino_ratio", 0.0),
                "max_drawdown_pct": m.get("max_drawdown_pct", 0.0),
                "win_rate": m.get("win_rate", 0.0),
                "total_trades": m.get("total_trades", 0),
                "profit_factor": m.get("profit_factor", 0.0),
                "expectancy": m.get("expectancy_per_trade", 0.0),
                "commission_drag_pct": m.get("commission_drag_pct", 0.0),
            })
        return normalized

    def _normalize_live_performance(self, perf: dict[str, Any]) -> dict[str, Any]:
        """Normalize live performance data, focusing on last 30 days."""
        return {
            "total_trades_30d": perf.get("total_trades", 0),
            "win_rate_30d": perf.get("win_rate", 0.0),
            "pnl_30d": perf.get("net_pnl", 0.0),
            "sharpe_30d": perf.get("sharpe_ratio", 0.0),
            "avg_hold_minutes": perf.get("avg_hold_minutes", 0.0),
            "strategy_drawdown_pct": perf.get("max_drawdown_pct", 0.0),
            "signals_blocked_by_risk": perf.get("signals_blocked", 0),
            "signals_blocked_by_news": perf.get("signals_blocked_news", 0),
        }

    def _normalize_regime(self, regime: dict[str, Any]) -> dict[str, Any]:
        return {
            "current_regime": regime.get("regime", "unknown"),
            "regime_confidence": regime.get("confidence", 0.0),
            "vix_percentile": regime.get("vix_percentile"),
            "adx_value": regime.get("adx"),
            "rolling_vol_ratio": regime.get("vol_ratio"),
            "days_in_regime": regime.get("days_in_regime"),
        }

    def _normalize_order_book(self, ob: dict[str, Any]) -> dict[str, Any]:
        return {
            "avg_obi_24h": ob.get("avg_imbalance_24h"),
            "obi_regime": ob.get("imbalance_regime"),
            "avg_spread_bps_24h": ob.get("avg_spread_bps"),
            "signal_block_rate_obi": ob.get("obi_block_rate"),
        }
