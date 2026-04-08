"""
Coinbase Advanced Trade broker connector.
Handles crypto order submission, cancellation, and account queries via the
Coinbase Advanced Trade REST API (coinbase-advanced-py SDK).

Only crypto products are supported (e.g. "BTC-USD", "ETH-USD").
Paper trading is not available on Coinbase — use small position sizes to test.
"""
from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any

from coinbase.rest import RESTClient

from core.config import get_settings
from core.models.entities import BrokerConnection, Order
from core.models.enums import OrderSide, OrderStatus, OrderType, TimeInForce

logger = logging.getLogger(__name__)
settings = get_settings()

# Coinbase product side strings
_SIDE_MAP = {OrderSide.BUY: "BUY", OrderSide.SELL: "SELL"}

# Coinbase order status → internal status
_STATUS_MAP: dict[str, OrderStatus] = {
    "OPEN": OrderStatus.SUBMITTED,
    "FILLED": OrderStatus.FILLED,
    "CANCELLED": OrderStatus.CANCELLED,
    "EXPIRED": OrderStatus.EXPIRED,
    "FAILED": OrderStatus.REJECTED,
    "PENDING": OrderStatus.PENDING,
    "QUEUED": OrderStatus.PENDING,
    "CANCEL_QUEUED": OrderStatus.CANCELLED,
}


class CoinbaseBrokerConnector:
    """
    Wrapper around the Coinbase Advanced Trade REST API.
    Crypto-only; equities are not supported on Coinbase.
    """

    def __init__(self, connection: BrokerConnection) -> None:
        self.connection = connection

        if not settings.live_trading_enabled:
            raise ValueError(
                "Live trading is not enabled. Set LIVE_TRADING_ENABLED=true to enable. "
                "WARNING: Coinbase has no paper trading mode — orders will be real."
            )

        api_key = settings.coinbase_api_key.get_secret_value()
        api_secret = settings.coinbase_api_secret.get_secret_value()

        if not api_key or not api_secret:
            raise ValueError("COINBASE_API_KEY and COINBASE_API_SECRET must be set.")

        self._client = RESTClient(api_key=api_key, api_secret=api_secret)

        logger.info(
            "Coinbase Advanced Trade connector initialized: account=%s",
            connection.account_id,
        )

    # ── Account ────────────────────────────────────────────────────────────

    def get_account(self) -> dict[str, Any]:
        """
        Returns aggregated portfolio value from all Coinbase accounts.
        Each currency holding is listed under 'balances'.
        """
        response = self._client.get_accounts()
        accounts = response.accounts or []

        balances: dict[str, Decimal] = {}
        total_usd = Decimal("0")

        for acct in accounts:
            currency = acct.currency
            available = Decimal(str(acct.available_balance.value or "0"))
            hold = Decimal(str(acct.hold.value or "0"))
            balances[currency] = available + hold
            if currency == "USD":
                total_usd += available

        return {
            "id": self.connection.account_id,
            "cash": total_usd,
            "balances": balances,
            "paper": False,
        }

    # ── Order Submission ───────────────────────────────────────────────────

    def submit_order(self, order: Order) -> str:
        """
        Submit a crypto order to Coinbase Advanced Trade.
        Returns the Coinbase order ID.

        Symbol must be a valid Coinbase product ID (e.g. "BTC-USD").
        """
        if order.time_in_force == TimeInForce.MOC:
            raise ValueError("MOC orders are not supported on Coinbase")

        side = _SIDE_MAP[order.side]
        client_order_id = order.client_order_id or str(order.id)

        if order.type == OrderType.MARKET:
            if order.side == OrderSide.BUY:
                # Market buys use quote_size (USD amount)
                order_config = {
                    "market_market_ioc": {
                        "quote_size": str(order.quantity)
                    }
                }
            else:
                # Market sells use base_size (crypto amount)
                order_config = {
                    "market_market_ioc": {
                        "base_size": str(order.quantity)
                    }
                }

        elif order.type == OrderType.LIMIT:
            if not order.limit_price:
                raise ValueError("Limit order requires limit_price")
            tif = order.time_in_force
            if tif == TimeInForce.GTC:
                order_config = {
                    "limit_limit_gtc": {
                        "base_size": str(order.quantity),
                        "limit_price": str(order.limit_price),
                        "post_only": False,
                    }
                }
            else:
                # Default to GTD with same-day expiry for DAY / IOC / FOK
                order_config = {
                    "limit_limit_gtd": {
                        "base_size": str(order.quantity),
                        "limit_price": str(order.limit_price),
                        "post_only": False,
                        "end_time": _today_eod_rfc3339(),
                    }
                }

        else:
            raise ValueError(
                f"Order type {order.type} is not supported on Coinbase. "
                "Use MARKET or LIMIT."
            )

        try:
            result = self._client.create_order(
                client_order_id=client_order_id,
                product_id=order.symbol,
                side=side,
                order_configuration=order_config,
            )
            broker_order_id = result.order_id
            logger.info(
                "Coinbase order submitted: %s %s %s @ %s → broker_id=%s",
                order.side,
                order.quantity,
                order.symbol,
                order.limit_price or "MARKET",
                broker_order_id,
            )
            return broker_order_id
        except Exception as exc:
            logger.error("Coinbase order submission failed for %s: %s", order.symbol, exc)
            raise

    def cancel_order(self, broker_order_id: str) -> bool:
        """Cancel a single open order. Returns True if successful."""
        try:
            self._client.cancel_orders(order_ids=[broker_order_id])
            return True
        except Exception as exc:
            logger.warning("Failed to cancel Coinbase order %s: %s", broker_order_id, exc)
            return False

    def cancel_all_orders(self) -> int:
        """
        Cancel all open orders for the connected account.
        Returns the number of orders cancelled.
        """
        try:
            open_orders = self._client.list_orders(order_status="OPEN")
            ids = [o.order_id for o in (open_orders.orders or [])]
            if not ids:
                return 0
            self._client.cancel_orders(order_ids=ids)
            logger.info("Cancelled %d open Coinbase orders", len(ids))
            return len(ids)
        except Exception as exc:
            logger.error("Failed to cancel all Coinbase orders: %s", exc)
            raise

    # ── Positions ──────────────────────────────────────────────────────────

    def get_positions(self) -> list[dict[str, Any]]:
        """
        Returns non-USD account balances as positions.
        Coinbase does not have the concept of margin positions for spot crypto.
        """
        response = self._client.get_accounts()
        positions = []
        for acct in response.accounts or []:
            if acct.currency == "USD":
                continue
            available = Decimal(str(acct.available_balance.value or "0"))
            hold = Decimal(str(acct.hold.value or "0"))
            total = available + hold
            if total <= 0:
                continue
            positions.append({
                "symbol": f"{acct.currency}-USD",
                "quantity": total,
                "available": available,
                "hold": hold,
                "side": "long",
            })
        return positions

    def close_all_positions(self) -> None:
        """
        Close all crypto positions by submitting market sell orders.
        Used for kill-switch scenarios.
        """
        logger.warning(
            "CLOSING ALL POSITIONS via Coinbase for account %s",
            self.connection.account_id,
        )
        positions = self.get_positions()
        for pos in positions:
            try:
                client_order_id = f"killswitch-{pos['symbol']}"
                self._client.create_order(
                    client_order_id=client_order_id,
                    product_id=pos["symbol"],
                    side="SELL",
                    order_configuration={
                        "market_market_ioc": {"base_size": str(pos["quantity"])}
                    },
                )
                logger.info("Kill-switch sell submitted for %s", pos["symbol"])
            except Exception as exc:
                logger.error("Failed to close position %s: %s", pos["symbol"], exc)

    # ── Order Status ───────────────────────────────────────────────────────

    def get_order(self, broker_order_id: str) -> dict[str, Any]:
        """Get current status of an order by Coinbase order ID."""
        result = self._client.get_order(order_id=broker_order_id)
        order = result.order
        status_str = str(order.status) if order.status else "PENDING"
        return {
            "broker_order_id": order.order_id,
            "status": _STATUS_MAP.get(status_str, OrderStatus.PENDING),
            "filled_quantity": Decimal(str(order.filled_size or "0")),
            "avg_fill_price": Decimal(str(order.average_filled_price or "0")),
            "submitted_at": order.created_time,
            "filled_at": None,
        }


# ── Helpers ────────────────────────────────────────────────────────────────

def _today_eod_rfc3339() -> str:
    """Return today's end-of-day as an RFC3339 timestamp (UTC)."""
    from datetime import datetime, timezone
    now = datetime.now(tz=timezone.utc)
    eod = now.replace(hour=23, minute=59, second=59, microsecond=0)
    return eod.strftime("%Y-%m-%dT%H:%M:%SZ")
