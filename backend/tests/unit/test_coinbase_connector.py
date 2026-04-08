"""Tests for CoinbaseBrokerConnector — order submission, positions, kill switch, safety guards."""
from __future__ import annotations

from decimal import Decimal
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from core.models.entities import BrokerConnection, Order
from core.models.enums import (
    AccountType,
    BrokerType,
    OrderSide,
    OrderStatus,
    OrderType,
    TimeInForce,
)


def _connection() -> BrokerConnection:
    return BrokerConnection(
        user_id=uuid4(),
        broker=BrokerType.COINBASE,
        account_id="cb-account-123",
        account_type=AccountType.CASH,
        paper_trading=False,
        credentials_vault_ref="coinbase-creds",
    )


def _order(
    order_type: OrderType = OrderType.MARKET,
    side: OrderSide = OrderSide.BUY,
    limit_price: Decimal | None = None,
    tif: TimeInForce = TimeInForce.DAY,
) -> Order:
    return Order(
        session_id=uuid4(),
        symbol="BTC-USD",
        side=side,
        type=order_type,
        quantity=Decimal("0.5"),
        limit_price=limit_price,
        time_in_force=tif,
    )


def _mock_account(currency: str, available: str, hold: str) -> MagicMock:
    acct = MagicMock()
    acct.currency = currency
    acct.available_balance = MagicMock(value=available)
    acct.hold = MagicMock(value=hold)
    return acct


@pytest.fixture
def connector():
    with patch("services.broker.connectors.coinbase.RESTClient") as mock_client_cls, \
         patch("services.broker.connectors.coinbase.settings") as mock_settings:
        mock_settings.live_trading_enabled = True
        mock_settings.coinbase_api_key.get_secret_value.return_value = "test_key"
        mock_settings.coinbase_api_secret.get_secret_value.return_value = "test_secret"
        mock_client_cls.return_value = MagicMock()

        from services.broker.connectors.coinbase import CoinbaseBrokerConnector
        c = CoinbaseBrokerConnector(_connection())
        c._client = mock_client_cls.return_value
        return c


# ── Safety Guards ──────────────────────────────────────────────────────────────

class TestSafetyGuards:
    def test_blocked_when_live_trading_disabled(self):
        with patch("services.broker.connectors.coinbase.RESTClient"), \
             patch("services.broker.connectors.coinbase.settings") as s:
            s.live_trading_enabled = False
            s.coinbase_api_key.get_secret_value.return_value = "k"
            s.coinbase_api_secret.get_secret_value.return_value = "s"
            from services.broker.connectors.coinbase import CoinbaseBrokerConnector
            with pytest.raises(ValueError, match="Live trading is not enabled"):
                CoinbaseBrokerConnector(_connection())

    def test_blocked_when_api_key_missing(self):
        with patch("services.broker.connectors.coinbase.RESTClient"), \
             patch("services.broker.connectors.coinbase.settings") as s:
            s.live_trading_enabled = True
            s.coinbase_api_key.get_secret_value.return_value = ""
            s.coinbase_api_secret.get_secret_value.return_value = "secret"
            from services.broker.connectors.coinbase import CoinbaseBrokerConnector
            with pytest.raises(ValueError, match="COINBASE_API_KEY"):
                CoinbaseBrokerConnector(_connection())

    def test_blocked_when_api_secret_missing(self):
        with patch("services.broker.connectors.coinbase.RESTClient"), \
             patch("services.broker.connectors.coinbase.settings") as s:
            s.live_trading_enabled = True
            s.coinbase_api_key.get_secret_value.return_value = "key"
            s.coinbase_api_secret.get_secret_value.return_value = ""
            from services.broker.connectors.coinbase import CoinbaseBrokerConnector
            with pytest.raises(ValueError, match="COINBASE_API_KEY"):
                CoinbaseBrokerConnector(_connection())

    def test_initializes_when_credentials_present(self):
        with patch("services.broker.connectors.coinbase.RESTClient") as mock_client_cls, \
             patch("services.broker.connectors.coinbase.settings") as s:
            s.live_trading_enabled = True
            s.coinbase_api_key.get_secret_value.return_value = "key"
            s.coinbase_api_secret.get_secret_value.return_value = "secret"
            mock_client_cls.return_value = MagicMock()
            from services.broker.connectors.coinbase import CoinbaseBrokerConnector
            # Should not raise
            CoinbaseBrokerConnector(_connection())


# ── Get Account ────────────────────────────────────────────────────────────────

class TestGetAccount:
    def test_returns_usd_cash_and_balances(self, connector):
        connector._client.get_accounts.return_value = MagicMock(
            accounts=[
                _mock_account("USD", "5000.00", "200.00"),
                _mock_account("BTC", "1.5", "0.0"),
                _mock_account("ETH", "10.0", "2.0"),
            ]
        )
        result = connector.get_account()
        assert result["cash"] == Decimal("5000.00")
        assert result["balances"]["BTC"] == Decimal("1.5")
        assert result["balances"]["ETH"] == Decimal("12.0")
        assert result["paper"] is False

    def test_empty_accounts_returns_zero_cash(self, connector):
        connector._client.get_accounts.return_value = MagicMock(accounts=[])
        result = connector.get_account()
        assert result["cash"] == Decimal("0")
        assert result["balances"] == {}

    def test_account_id_matches_connection(self, connector):
        connector._client.get_accounts.return_value = MagicMock(accounts=[])
        result = connector.get_account()
        assert result["id"] == "cb-account-123"


# ── Submit Order ───────────────────────────────────────────────────────────────

class TestSubmitOrder:
    def test_market_buy_uses_quote_size(self, connector):
        connector._client.create_order.return_value = MagicMock(order_id="cb-order-1")
        order = _order(OrderType.MARKET, OrderSide.BUY)
        broker_id = connector.submit_order(order)
        assert broker_id == "cb-order-1"
        call_kwargs = connector._client.create_order.call_args[1]
        config = call_kwargs["order_configuration"]
        assert "quote_size" in config["market_market_ioc"]

    def test_market_sell_uses_base_size(self, connector):
        connector._client.create_order.return_value = MagicMock(order_id="cb-order-2")
        order = _order(OrderType.MARKET, OrderSide.SELL)
        connector.submit_order(order)
        call_kwargs = connector._client.create_order.call_args[1]
        config = call_kwargs["order_configuration"]
        assert "base_size" in config["market_market_ioc"]

    def test_limit_gtc_uses_limit_limit_gtc(self, connector):
        connector._client.create_order.return_value = MagicMock(order_id="cb-order-3")
        order = _order(OrderType.LIMIT, limit_price=Decimal("50000"), tif=TimeInForce.GTC)
        connector.submit_order(order)
        call_kwargs = connector._client.create_order.call_args[1]
        config = call_kwargs["order_configuration"]
        assert "limit_limit_gtc" in config
        assert config["limit_limit_gtc"]["limit_price"] == "50000"

    def test_limit_day_uses_limit_limit_gtd(self, connector):
        connector._client.create_order.return_value = MagicMock(order_id="cb-order-4")
        order = _order(OrderType.LIMIT, limit_price=Decimal("50000"), tif=TimeInForce.DAY)
        connector.submit_order(order)
        call_kwargs = connector._client.create_order.call_args[1]
        config = call_kwargs["order_configuration"]
        assert "limit_limit_gtd" in config

    def test_limit_order_without_price_raises(self, connector):
        order = _order(OrderType.LIMIT, limit_price=None)
        with pytest.raises(ValueError, match="limit_price"):
            connector.submit_order(order)

    def test_moc_orders_rejected(self, connector):
        order = _order(OrderType.MARKET, OrderSide.BUY, tif=TimeInForce.MOC)
        with pytest.raises(ValueError, match="MOC orders are not supported on Coinbase"):
            connector.submit_order(order)

    def test_unsupported_order_type_raises(self, connector):
        order = _order()
        order.type = OrderType.TRAILING_STOP
        with pytest.raises(ValueError, match="not supported on Coinbase"):
            connector.submit_order(order)

    def test_product_id_set_from_symbol(self, connector):
        connector._client.create_order.return_value = MagicMock(order_id="x")
        order = _order(OrderType.MARKET, OrderSide.BUY)
        connector.submit_order(order)
        call_kwargs = connector._client.create_order.call_args[1]
        assert call_kwargs["product_id"] == "BTC-USD"

    def test_broker_exception_propagates(self, connector):
        connector._client.create_order.side_effect = RuntimeError("insufficient funds")
        with pytest.raises(RuntimeError, match="insufficient funds"):
            connector.submit_order(_order())


# ── Cancel Order ──────────────────────────────────────────────────────────────

class TestCancelOrder:
    def test_returns_true_on_success(self, connector):
        connector._client.cancel_orders.return_value = None
        assert connector.cancel_order("order-abc") is True
        connector._client.cancel_orders.assert_called_once_with(order_ids=["order-abc"])

    def test_returns_false_on_exception(self, connector):
        connector._client.cancel_orders.side_effect = RuntimeError("not found")
        assert connector.cancel_order("bad-id") is False

    def test_cancel_all_fetches_open_orders_and_cancels(self, connector):
        mock_order1 = MagicMock(order_id="o1")
        mock_order2 = MagicMock(order_id="o2")
        connector._client.list_orders.return_value = MagicMock(
            orders=[mock_order1, mock_order2]
        )
        count = connector.cancel_all_orders()
        assert count == 2
        connector._client.cancel_orders.assert_called_once_with(order_ids=["o1", "o2"])

    def test_cancel_all_returns_zero_when_no_open_orders(self, connector):
        connector._client.list_orders.return_value = MagicMock(orders=[])
        assert connector.cancel_all_orders() == 0
        connector._client.cancel_orders.assert_not_called()

    def test_cancel_all_raises_on_exception(self, connector):
        connector._client.list_orders.side_effect = RuntimeError("api error")
        with pytest.raises(RuntimeError, match="api error"):
            connector.cancel_all_orders()


# ── Positions ─────────────────────────────────────────────────────────────────

class TestPositions:
    def test_returns_non_usd_holdings(self, connector):
        connector._client.get_accounts.return_value = MagicMock(
            accounts=[
                _mock_account("USD", "1000.00", "0.0"),
                _mock_account("BTC", "2.0", "0.5"),
                _mock_account("ETH", "5.0", "0.0"),
            ]
        )
        positions = connector.get_positions()
        symbols = [p["symbol"] for p in positions]
        assert "BTC-USD" in symbols
        assert "ETH-USD" in symbols
        assert "USD-USD" not in symbols

    def test_skips_zero_balance_accounts(self, connector):
        connector._client.get_accounts.return_value = MagicMock(
            accounts=[
                _mock_account("BTC", "0.0", "0.0"),
                _mock_account("SOL", "10.0", "0.0"),
            ]
        )
        positions = connector.get_positions()
        assert len(positions) == 1
        assert positions[0]["symbol"] == "SOL-USD"

    def test_quantity_includes_hold(self, connector):
        connector._client.get_accounts.return_value = MagicMock(
            accounts=[_mock_account("BTC", "1.0", "0.5")]
        )
        positions = connector.get_positions()
        assert positions[0]["quantity"] == Decimal("1.5")
        assert positions[0]["available"] == Decimal("1.0")
        assert positions[0]["hold"] == Decimal("0.5")

    def test_all_positions_are_long(self, connector):
        connector._client.get_accounts.return_value = MagicMock(
            accounts=[_mock_account("ETH", "3.0", "0.0")]
        )
        positions = connector.get_positions()
        assert positions[0]["side"] == "long"


# ── Close All Positions ───────────────────────────────────────────────────────

class TestCloseAllPositions:
    def test_submits_sell_for_each_position(self, connector):
        connector._client.get_accounts.return_value = MagicMock(
            accounts=[
                _mock_account("BTC", "1.0", "0.0"),
                _mock_account("ETH", "5.0", "0.0"),
            ]
        )
        connector.close_all_positions()
        assert connector._client.create_order.call_count == 2

    def test_all_sells_use_base_size(self, connector):
        connector._client.get_accounts.return_value = MagicMock(
            accounts=[_mock_account("BTC", "1.0", "0.0")]
        )
        connector.close_all_positions()
        call_kwargs = connector._client.create_order.call_args[1]
        config = call_kwargs["order_configuration"]
        assert "base_size" in config["market_market_ioc"]
        assert call_kwargs["side"] == "SELL"

    def test_continues_after_failed_sell(self, connector):
        """Kill switch should attempt all positions even if one fails."""
        connector._client.get_accounts.return_value = MagicMock(
            accounts=[
                _mock_account("BTC", "1.0", "0.0"),
                _mock_account("ETH", "5.0", "0.0"),
            ]
        )
        connector._client.create_order.side_effect = [RuntimeError("rejected"), None]
        # Should not raise — logs error and continues
        connector.close_all_positions()
        assert connector._client.create_order.call_count == 2

    def test_no_calls_when_no_positions(self, connector):
        connector._client.get_accounts.return_value = MagicMock(accounts=[])
        connector.close_all_positions()
        connector._client.create_order.assert_not_called()


# ── Get Order ─────────────────────────────────────────────────────────────────

class TestGetOrder:
    def test_filled_order_returns_filled_status(self, connector):
        mock_order = MagicMock()
        mock_order.order_id = "cb-order-x"
        mock_order.status = "FILLED"
        mock_order.filled_size = "0.5"
        mock_order.average_filled_price = "50000.00"
        mock_order.created_time = "2026-03-28T12:00:00Z"
        connector._client.get_order.return_value = MagicMock(order=mock_order)

        result = connector.get_order("cb-order-x")
        assert result["status"] == OrderStatus.FILLED
        assert result["filled_quantity"] == Decimal("0.5")
        assert result["avg_fill_price"] == Decimal("50000.00")

    def test_open_order_returns_submitted_status(self, connector):
        mock_order = MagicMock()
        mock_order.order_id = "cb-order-y"
        mock_order.status = "OPEN"
        mock_order.filled_size = "0"
        mock_order.average_filled_price = "0"
        mock_order.created_time = "2026-03-28T12:00:00Z"
        connector._client.get_order.return_value = MagicMock(order=mock_order)

        result = connector.get_order("cb-order-y")
        assert result["status"] == OrderStatus.SUBMITTED

    def test_unknown_status_defaults_to_pending(self, connector):
        mock_order = MagicMock()
        mock_order.order_id = "cb-order-z"
        mock_order.status = "SOME_FUTURE_STATUS"
        mock_order.filled_size = "0"
        mock_order.average_filled_price = "0"
        mock_order.created_time = None
        connector._client.get_order.return_value = MagicMock(order=mock_order)

        result = connector.get_order("cb-order-z")
        assert result["status"] == OrderStatus.PENDING


# ── Helper ────────────────────────────────────────────────────────────────────

class TestTodayEodRfc3339:
    def test_returns_rfc3339_string(self):
        from services.broker.connectors.coinbase import _today_eod_rfc3339
        result = _today_eod_rfc3339()
        assert result.endswith("23:59:59Z")
        assert "T" in result
