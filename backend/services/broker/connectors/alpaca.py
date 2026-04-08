"""
Alpaca broker connector — paper and live trading via alpaca-py SDK.
Handles order submission, cancellation, position queries, and account data.

Paper trading is the default. Live trading requires explicit configuration
and cannot be enabled without the LIVE_TRADING_ENABLED env flag.
"""
from __future__ import annotations

import logging
from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide as AlpacaSide
from alpaca.trading.enums import OrderType as AlpacaOrderType
from alpaca.trading.enums import TimeInForce as AlpacaTIF
from alpaca.trading.requests import (
    LimitOrderRequest,
    MarketOrderRequest,
    StopLimitOrderRequest,
    StopOrderRequest,
    TrailingStopOrderRequest,
)
from alpaca.trading.stream import TradingStream

from core.config import get_settings
from core.models.entities import BrokerConnection, Fill, Order, Position
from core.models.enums import (
    AccountType,
    LiquidityType,
    OrderSide,
    OrderStatus,
    OrderType,
    TimeInForce,
)

logger = logging.getLogger(__name__)
settings = get_settings()


# Mapping from our enums to Alpaca SDK enums
SIDE_MAP = {OrderSide.BUY: AlpacaSide.BUY, OrderSide.SELL: AlpacaSide.SELL}
TIF_MAP = {
    TimeInForce.DAY: AlpacaTIF.DAY,
    TimeInForce.GTC: AlpacaTIF.GTC,
    TimeInForce.MOC: AlpacaTIF.CLS,
    TimeInForce.IOC: AlpacaTIF.IOC,
    TimeInForce.FOK: AlpacaTIF.FOK,
}
STATUS_MAP = {
    "new": OrderStatus.SUBMITTED,
    "partially_filled": OrderStatus.PARTIALLY_FILLED,
    "filled": OrderStatus.FILLED,
    "canceled": OrderStatus.CANCELLED,
    "expired": OrderStatus.EXPIRED,
    "rejected": OrderStatus.REJECTED,
    "pending_new": OrderStatus.PENDING,
    "accepted": OrderStatus.SUBMITTED,
}


def _normalize_status_key(value: Any) -> str:
    if hasattr(value, "value"):
        return str(value.value)
    return str(value)


class AlpacaBrokerConnector:
    """
    Production-safe wrapper around the Alpaca trading API.
    Enforces paper-trading mode by default.
    """

    def __init__(self, connection: BrokerConnection) -> None:
        self.connection = connection
        self._is_paper = connection.paper_trading

        if not settings.live_trading_enabled and not self._is_paper:
            raise ValueError(
                "Live trading is not enabled. Set LIVE_TRADING_ENABLED=true to enable. "
                "WARNING: This will route real orders to the market."
            )

        # Load credentials from Key Vault ref or direct env
        api_key = (
            settings.alpaca_paper_api_key.get_secret_value()
            if self._is_paper
            else settings.alpaca_api_key.get_secret_value()
        )
        api_secret = (
            settings.alpaca_paper_api_secret.get_secret_value()
            if self._is_paper
            else settings.alpaca_api_secret.get_secret_value()
        )

        self._client = TradingClient(
            api_key=api_key,
            secret_key=api_secret,
            paper=self._is_paper,
        )

        logger.info(
            "Alpaca broker connector initialized: account=%s, paper=%s",
            connection.account_id,
            self._is_paper,
        )

    # ── Account ────────────────────────────────────────────────────────────

    def get_account(self) -> dict[str, Any]:
        """Get account details including equity, buying power, etc."""
        account = self._client.get_account()
        return {
            "id": str(account.id),
            "equity": Decimal(str(account.equity)),
            "cash": Decimal(str(account.cash)),
            "buying_power": Decimal(str(account.buying_power)),
            "portfolio_value": Decimal(str(account.portfolio_value)),
            "daytrade_count": account.daytrade_count,
            "pattern_day_trader": account.pattern_day_trader,
            "paper": self._is_paper,
        }

    # ── Order Submission ───────────────────────────────────────────────────

    def submit_order(self, order: Order) -> str:
        """
        Submit an order to Alpaca. Returns the broker order ID.
        Raises on any broker-side rejection.
        """
        if order.time_in_force == TimeInForce.MOC:
            if "/" in order.symbol:
                raise ValueError("MOC orders are only supported for equities on Alpaca")
            if order.type != OrderType.MARKET:
                raise ValueError("MOC orders must be submitted as market orders")

        alpaca_side = SIDE_MAP[order.side]
        alpaca_tif = TIF_MAP.get(order.time_in_force, AlpacaTIF.DAY)

        if order.type == OrderType.MARKET:
            request = MarketOrderRequest(
                symbol=order.symbol,
                qty=float(order.quantity),
                side=alpaca_side,
                time_in_force=alpaca_tif,
                client_order_id=order.client_order_id,
            )

        elif order.type == OrderType.LIMIT:
            if not order.limit_price:
                raise ValueError("Limit order requires limit_price")
            request = LimitOrderRequest(
                symbol=order.symbol,
                qty=float(order.quantity),
                side=alpaca_side,
                time_in_force=alpaca_tif,
                limit_price=float(order.limit_price),
                client_order_id=order.client_order_id,
            )

        elif order.type == OrderType.STOP:
            if not order.stop_price:
                raise ValueError("Stop order requires stop_price")
            request = StopOrderRequest(
                symbol=order.symbol,
                qty=float(order.quantity),
                side=alpaca_side,
                time_in_force=alpaca_tif,
                stop_price=float(order.stop_price),
                client_order_id=order.client_order_id,
            )

        elif order.type == OrderType.TRAILING_STOP:
            request = TrailingStopOrderRequest(
                symbol=order.symbol,
                qty=float(order.quantity),
                side=alpaca_side,
                time_in_force=alpaca_tif,
                trail_percent=float(order.stop_price) if order.stop_price else None,
                client_order_id=order.client_order_id,
            )

        else:
            raise ValueError(f"Unsupported order type: {order.type}")

        try:
            result = self._client.submit_order(order_data=request)
            broker_order_id = str(result.id)
            logger.info(
                "Order submitted: %s %s %s @ %s → broker_id=%s",
                order.side,
                order.quantity,
                order.symbol,
                order.limit_price or "MARKET",
                broker_order_id,
            )
            return broker_order_id
        except Exception as exc:
            logger.error("Order submission failed for %s: %s", order.symbol, exc)
            raise

    def cancel_order(self, broker_order_id: str) -> bool:
        """Cancel an open order. Returns True if successful."""
        try:
            self._client.cancel_order_by_id(broker_order_id)
            return True
        except Exception as exc:
            logger.warning("Failed to cancel order %s: %s", broker_order_id, exc)
            return False

    def cancel_all_orders(self) -> int:
        """Cancel all open orders. Returns number cancelled."""
        cancelled = self._client.cancel_orders()
        count = len(cancelled) if cancelled else 0
        logger.info("Cancelled %d open orders", count)
        return count

    # ── Positions ──────────────────────────────────────────────────────────

    def get_positions(self) -> list[dict[str, Any]]:
        """Get all open positions."""
        positions = self._client.get_all_positions()
        return [
            {
                "symbol": p.symbol,
                "quantity": Decimal(str(p.qty)),
                "avg_cost": Decimal(str(p.avg_entry_price)),
                "current_price": Decimal(str(p.current_price)),
                "market_value": Decimal(str(p.market_value)),
                "unrealized_pnl": Decimal(str(p.unrealized_pl)),
                "unrealized_pnl_pct": float(p.unrealized_plpc),
                "side": "long" if float(p.qty) > 0 else "short",
            }
            for p in positions
        ]

    def close_all_positions(self) -> None:
        """Close all positions immediately at market. Use for kill switch."""
        logger.warning("CLOSING ALL POSITIONS via Alpaca for account %s", self.connection.account_id)
        self._client.close_all_positions(cancel_orders=True)

    # ── Order Status ───────────────────────────────────────────────────────

    def get_order(self, broker_order_id: str) -> dict[str, Any]:
        """Get current status of an order."""
        order = self._client.get_order_by_id(broker_order_id)
        return {
            "broker_order_id": str(order.id),
            "status": STATUS_MAP.get(_normalize_status_key(order.status), OrderStatus.PENDING),
            "filled_quantity": Decimal(str(order.filled_qty or 0)),
            "avg_fill_price": Decimal(str(order.filled_avg_price or 0)),
            "submitted_at": order.submitted_at,
            "filled_at": order.filled_at,
        }

    # ── Real-Time Order Updates (WebSocket) ────────────────────────────────

    async def start_order_stream(self, on_fill_callback) -> None:
        """
        Start the Alpaca order update WebSocket stream.
        Calls on_fill_callback with fill data when orders are executed.
        """
        stream = TradingStream(
            api_key=settings.alpaca_paper_api_key.get_secret_value() if self._is_paper else settings.alpaca_api_key.get_secret_value(),
            secret_key=settings.alpaca_paper_api_secret.get_secret_value() if self._is_paper else settings.alpaca_api_secret.get_secret_value(),
            paper=self._is_paper,
        )

        @stream.on("trade_updates")
        async def handle_trade_update(data):
            event = data.get("event")
            if event == "fill":
                fill_data = {
                    "broker_order_id": str(data.get("order", {}).get("id")),
                    "symbol": data.get("order", {}).get("symbol"),
                    "side": data.get("order", {}).get("side"),
                    "quantity": Decimal(str(data.get("qty", 0))),
                    "price": Decimal(str(data.get("price", 0))),
                    "timestamp": data.get("timestamp"),
                }
                await on_fill_callback(fill_data)

        # stream.run() is the public synchronous API for TradingStream.
        # Run it in a thread pool so it does not block the asyncio event loop.
        # Using the private stream._run_forever() breaks on alpaca-py SDK upgrades.
        import asyncio as _asyncio
        await _asyncio.get_event_loop().run_in_executor(None, stream.run)
