"""
RSI Mean Reversion Strategy with Order Book Imbalance Filter.

Entry: RSI oversold (below threshold) + optional OBI confirmation
Exit: RSI reverts to neutral, take profit, stop loss, or time exit

All parameters are configurable from the UI via the strategy config JSON.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any

from ..base import ATR, RSI, BaseStrategy
from core.models.events import BarEvent, DepthEvent, SignalEvent
from core.models.enums import OrderSide, OrderType


class RSIMeanReversionStrategy(BaseStrategy):
    """
    Strategy type: mean_reversion
    Configurable parameters (all overridable from UI):
      - rsi_period (int): RSI calculation period. Default: 14
      - rsi_oversold (float): RSI threshold for entry. Default: 30
      - rsi_overbought (float): RSI threshold for exit signal. Default: 55
      - obi_filter_enabled (bool): Require positive OBI for entry. Default: true
      - obi_min_imbalance (float): Minimum OBI for entry. Default: 0.15
      - news_filter_enabled (bool): Block entry on negative news. Default: true
      - news_block_threshold (float): Block if sentiment below this. Default: -0.5
      - atr_period (int): ATR period for stop sizing. Default: 14
      - atr_stop_multiplier (float): Stop = entry - ATR × multiplier. Default: 1.5
      - take_profit_pct (float): Take profit % from entry. Default: 1.5
      - max_hold_minutes (int): Max position hold time. Default: 240
    """

    STRATEGY_TYPE = "mean_reversion"
    DISPLAY_NAME = "RSI Mean Reversion + OBI Filter"

    def _setup_indicators(self, symbol: str) -> None:
        period = self.config.get("entry_rules", {}).get("primary_signal", {}).get("period", 14)
        atr_period = self.config.get("exit_rules", {}).get("stop_loss", {}).get("atr_period", 14)
        self._indicators[symbol]["rsi"] = RSI(period=period)
        self._indicators[symbol]["atr"] = ATR(period=atr_period)

    def _update_bar_indicators(self, candle) -> None:
        sym = candle.symbol
        if sym not in self._indicators:
            return
        self._record_entry_filter_bar(candle)
        self._indicators[sym]["rsi"].update(float(candle.close))
        self._indicators[sym]["atr"].update(float(candle.high), float(candle.low), float(candle.close))

    def on_bar(self, event: BarEvent) -> list[SignalEvent]:
        self._update_bar_indicators(event.candle)
        candle = event.candle
        sym = candle.symbol
        signals = []

        rsi: RSI = self._indicators[sym]["rsi"]
        atr: ATR = self._indicators[sym]["atr"]

        if not rsi.ready:
            return []

        rsi_val = rsi.value
        atr_val = atr.value or 0.0
        close = float(candle.close)

        entry_cfg = self.config.get("entry_rules", {})
        exit_cfg = self.config.get("exit_rules", {})
        risk_cfg = self.config.get("risk", {})

        rsi_threshold = entry_cfg.get("primary_signal", {}).get("threshold", 30)
        rsi_exit_threshold = exit_cfg.get("rsi_exit", {}).get("exit_above", 55)

        # ── Exit: RSI reverted to neutral ─────────────────────────────────
        if sym in self._open_positions:
            pos = self._open_positions[sym]
            if pos.get("scale_out_enabled") and not self.is_backtest:
                managed_signals = self._check_managed_protection_exits(sym, candle, event.timestamp)
                if managed_signals:
                    return managed_signals
            if rsi_val > rsi_exit_threshold:
                signals.append(self._make_exit_signal(
                    symbol=sym,
                    quantity=Decimal(str(pos["quantity"])),
                    timestamp=event.timestamp,
                    reason="rsi_exit",
                ))
                return signals

        # ── Entry: RSI oversold ───────────────────────────────────────────
        if sym in self._open_positions:
            return []  # already in position

        if rsi_val is None or rsi_val > rsi_threshold:
            return []

        # OBI filter
        obi_cfg = entry_cfg.get("filters", [{}])
        obi_filter = next((f for f in obi_cfg if f.get("type") == "order_book_imbalance"), None)
        if obi_filter and obi_filter.get("enabled", True):
            obi = self._get_obi(sym)
            min_imb = obi_filter.get("min_imbalance", 0.15)
            if obi is None or obi < min_imb:
                return []  # OBI not favorable

        # News filter
        news_cfg = entry_cfg.get("news_filter", {})
        if news_cfg.get("enabled", True):
            sentiment = self._get_news_filter_score(sym)
            block_threshold = news_cfg.get("block_on_negative_sentiment_below", -0.5)
            if sentiment < block_threshold:
                return []  # Blocked by negative news

        # Spread filter
        spread_filter = next((f for f in (obi_cfg or []) if f.get("type") == "spread_filter"), None)
        # (Would check live spread here in live trading — skip in backtest for now)

        # Compute position size
        quantity = self._compute_quantity(
            symbol=sym,
            entry_price=close,
            atr=atr_val,
            risk_cfg=risk_cfg,
        )
        if quantity <= 0:
            return []

        # Build entry signal with context
        context = {
            "rsi": round(rsi_val, 2),
            "rsi_entry_threshold": round(float(rsi_threshold), 2),
            "entry_signal_quality": round(
                max(0.0, min(1.0, (float(rsi_threshold) - rsi_val) / max(float(rsi_threshold), 1.0))),
                4,
            ),
            "atr": round(atr_val, 4),
            "obi": round(self._get_obi(sym) or 0.0, 3),
            "news_sentiment": round(self._get_news_filter_score(sym), 3),
            "entry_reason": "rsi_oversold",
        }
        context.update(self._entry_protection_context(close, atr_val, exit_cfg))

        signals.append(self._make_entry_signal(
            symbol=sym,
            quantity=Decimal(str(quantity)),
            timestamp=event.timestamp,
            context=context,
        ))
        return self._filter_entry_signals(signals, event.timestamp)

    @staticmethod
    def _entry_protection_context(
        entry_price: float,
        atr: float,
        exit_cfg: dict[str, Any],
    ) -> dict[str, float]:
        context: dict[str, float] = {}

        stop_cfg = exit_cfg.get("stop_loss", {})
        if isinstance(stop_cfg, dict):
            stop_type = str(stop_cfg.get("type", "percent")).strip().lower()
            if stop_type == "atr_based":
                atr_mult = float(stop_cfg.get("atr_multiplier", 1.5))
                if atr > 0 and atr_mult > 0:
                    context["sl_price"] = round(entry_price - atr * atr_mult, 8)
            else:
                pct = float(stop_cfg.get("value", stop_cfg.get("min_stop_percent", 1.0))) / 100
                if pct > 0:
                    context["sl_price"] = round(entry_price * (1 - pct), 8)

        tp_cfg = exit_cfg.get("take_profit", {})
        if isinstance(tp_cfg, dict) and tp_cfg:
            tp_pct = float(tp_cfg.get("value", tp_cfg.get("percent", 1.5))) / 100
            if tp_pct > 0:
                context["tp_price"] = round(entry_price * (1 + tp_pct), 8)

        return context

    def _compute_quantity(
        self,
        symbol: str,
        entry_price: float,
        atr: float,
        risk_cfg: dict,
    ) -> int:
        """Compute shares to buy based on risk config."""
        sizing_method = risk_cfg.get("sizing_method", "volatility_adjusted")
        risk_pct = risk_cfg.get("risk_per_trade_percent", 0.75) / 100
        account_equity = float(self.current_equity)
        max_position_pct = risk_cfg.get("max_position_percent_of_account", 10.0) / 100

        risk_amount = account_equity * risk_pct

        if sizing_method == "volatility_adjusted" and atr <= 0:
            return 0
        if sizing_method == "volatility_adjusted":
            atr_mult = self.config.get("exit_rules", {}).get("stop_loss", {}).get("atr_multiplier", 1.5)
            stop_distance = atr * atr_mult
            shares = int(risk_amount / stop_distance) if stop_distance > 0 else 0
        else:
            # Fixed fractional
            stop_pct = self.config.get("exit_rules", {}).get("stop_loss", {}).get(
                "value", 1.0
            ) / 100
            stop_distance = entry_price * stop_pct
            shares = int(risk_amount / stop_distance) if stop_distance > 0 else 0

        # Cap at max position size
        max_shares = int((account_equity * max_position_pct) / entry_price)
        return min(shares, max_shares)
