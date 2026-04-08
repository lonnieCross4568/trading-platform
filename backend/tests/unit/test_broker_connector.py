"""Tests for AlpacaBrokerConnector — order submission, positions, kill switch, safety guards."""
from __future__ import annotations

import pytest
from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4
from unittest.mock import MagicMock, patch, AsyncMock

from core.models.entities import BrokerConnection, Order
from core.models.enums import (
    AccountType,
    BrokerType,
    LiquidityType,
    OrderSide,
    OrderStatus,
    OrderType,
    TimeInForce,
)


def _connection(paper: bool = True) -> BrokerConnection:
    return BrokerConnection(
        user_id=uuid4(),
        broker=BrokerType.ALPACA,
        account_id="PA1234",
        account_type=AccountType.MARGIN,
        paper_trading=paper,
        credentials_vault_ref="alpaca-paper-creds",
    )


def _order(
    order_type: OrderType = OrderType.MARKET,
    side: OrderSide = OrderSide.BUY,
    limit_price: Decimal | None = None,
    stop_price: Decimal | None = None,
    tif: TimeInForce = TimeInForce.DAY,
    symbol: str = "AAPL",
) -> Order:
    from uuid import uuid4
    return Order(
        session_id=uuid4(),
        symbol=symbol,
        side=side,
        type=order_type,
        quantity=Decimal("100"),
        limit_price=limit_price,
        stop_price=stop_price,
        time_in_force=tif,
    )


@pytest.fixture
def connector():
    with patch("services.broker.connectors.alpaca.TradingClient") as mock_tc, \
         patch("services.broker.connectors.alpaca.settings") as mock_settings:
        mock_settings.live_trading_enabled = False
        mock_settings.alpaca_paper_api_key.get_secret_value.return_value = "paper_key"
        mock_settings.alpaca_paper_api_secret.get_secret_value.return_value = "paper_secret"
        mock_settings.alpaca_api_key.get_secret_value.return_value = "live_key"
        mock_settings.alpaca_api_secret.get_secret_value.return_value = "live_secret"
        mock_tc.return_value = MagicMock()

        from services.broker.connectors.alpaca import AlpacaBrokerConnector
        c = AlpacaBrokerConnector(_connection(paper=True))
        c._client = mock_tc.return_value
        return c


class TestSafetyGuards:
    def test_live_trading_blocked_by_default(self):
        with patch("services.broker.connectors.alpaca.TradingClient"), \
             patch("services.broker.connectors.alpaca.settings") as s:
            s.live_trading_enabled = False
            s.alpaca_paper_api_key.get_secret_value.return_value = "k"
            s.alpaca_paper_api_secret.get_secret_value.return_value = "s"
            from services.broker.connectors.alpaca import AlpacaBrokerConnector
            with pytest.raises(ValueError, match="Live trading is not enabled"):
                AlpacaBrokerConnector(_connection(paper=False))

    def test_paper_trading_always_allowed(self):
        with patch("services.broker.connectors.alpaca.TradingClient") as mock_tc, \
             patch("services.broker.connectors.alpaca.settings") as s:
            s.live_trading_enabled = False
            s.alpaca_paper_api_key.get_secret_value.return_value = "k"
            s.alpaca_paper_api_secret.get_secret_value.return_value = "s"
            mock_tc.return_value = MagicMock()
            from services.broker.connectors.alpaca import AlpacaBrokerConnector
            # Should not raise
            AlpacaBrokerConnector(_connection(paper=True))

    def test_live_trading_allowed_when_flag_set(self):
        with patch("services.broker.connectors.alpaca.TradingClient") as mock_tc, \
             patch("services.broker.connectors.alpaca.settings") as s:
            s.live_trading_enabled = True
            s.alpaca_api_key.get_secret_value.return_value = "live_key"
            s.alpaca_api_secret.get_secret_value.return_value = "live_secret"
            mock_tc.return_value = MagicMock()
            from services.broker.connectors.alpaca import AlpacaBrokerConnector
            # Should not raise when live trading is explicitly enabled
            AlpacaBrokerConnector(_connection(paper=False))


class TestGetAccount:
    def test_get_account_returns_dict(self, connector):
        mock_account = MagicMock()
        mock_account.id = uuid4()
        mock_account.equity = "10000.00"
        mock_account.cash = "8000.00"
        mock_account.buying_power = "16000.00"
        mock_account.portfolio_value = "10000.00"
        mock_account.daytrade_count = 0
        mock_account.pattern_day_trader = False
        connector._client.get_account.return_value = mock_account

        result = connector.get_account()
        assert isinstance(result["equity"], Decimal)
        assert result["paper"] is True
        assert result["daytrade_count"] == 0


class TestSubmitOrder:
    def test_market_order_submitted(self, connector):
        mock_result = MagicMock()
        mock_result.id = uuid4()
        connector._client.submit_order.return_value = mock_result

        order = _order(order_type=OrderType.MARKET)
        broker_id = connector.submit_order(order)
        assert broker_id == str(mock_result.id)
        connector._client.submit_order.assert_called_once()

    def test_limit_order_submitted(self, connector):
        mock_result = MagicMock()
        mock_result.id = uuid4()
        connector._client.submit_order.return_value = mock_result

        order = _order(order_type=OrderType.LIMIT, limit_price=Decimal("150.00"))
        broker_id = connector.submit_order(order)
        assert broker_id == str(mock_result.id)

    def test_limit_order_without_price_raises(self, connector):
        order = _order(order_type=OrderType.LIMIT, limit_price=None)
        with pytest.raises(ValueError, match="limit_price"):
            connector.submit_order(order)

    def test_stop_order_submitted(self, connector):
        mock_result = MagicMock()
        mock_result.id = uuid4()
        connector._client.submit_order.return_value = mock_result

        order = _order(order_type=OrderType.STOP, stop_price=Decimal("145.00"))
        broker_id = connector.submit_order(order)
        assert broker_id == str(mock_result.id)
        connector._client.submit_order.assert_called_once()

    def test_stop_order_without_price_raises(self, connector):
        order = _order(order_type=OrderType.STOP, stop_price=None)
        with pytest.raises(ValueError, match="stop_price"):
            connector.submit_order(order)

    def test_trailing_stop_order_submitted(self, connector):
        mock_result = MagicMock()
        mock_result.id = uuid4()
        connector._client.submit_order.return_value = mock_result

        order = _order(order_type=OrderType.TRAILING_STOP, stop_price=Decimal("1.5"))
        broker_id = connector.submit_order(order)
        assert broker_id == str(mock_result.id)

    def test_moc_market_order_maps_to_cls(self, connector):
        mock_result = MagicMock()
        mock_result.id = uuid4()
        connector._client.submit_order.return_value = mock_result

        order = _order(order_type=OrderType.MARKET, tif=TimeInForce.MOC)
        connector.submit_order(order)

        request = connector._client.submit_order.call_args.kwargs["order_data"]
        assert str(request.time_in_force).lower().endswith("cls")

    def test_moc_limit_order_rejected(self, connector):
        order = _order(order_type=OrderType.LIMIT, limit_price=Decimal("150"), tif=TimeInForce.MOC)
        with pytest.raises(ValueError, match="MOC orders must be submitted as market orders"):
            connector.submit_order(order)

    def test_moc_crypto_order_rejected(self, connector):
        order = _order(order_type=OrderType.MARKET, tif=TimeInForce.MOC, symbol="BTC/USD")
        with pytest.raises(ValueError, match="only supported for equities"):
            connector.submit_order(order)

    def test_unsupported_order_type_raises(self, connector):
        order = _order()
        order.type = OrderType.STOP_LIMIT  # still unsupported
        with pytest.raises(ValueError, match="Unsupported order type"):
            connector.submit_order(order)

    def test_broker_exception_propagates(self, connector):
        connector._client.submit_order.side_effect = RuntimeError("rejected")
        order = _order()
        with pytest.raises(RuntimeError, match="rejected"):
            connector.submit_order(order)


class TestCancelOrder:
    def test_cancel_returns_true_on_success(self, connector):
        connector._client.cancel_order_by_id.return_value = None
        assert connector.cancel_order("order_123") is True

    def test_cancel_returns_false_on_exception(self, connector):
        connector._client.cancel_order_by_id.side_effect = RuntimeError("not found")
        assert connector.cancel_order("bad_id") is False

    def test_cancel_all_returns_count(self, connector):
        connector._client.cancel_orders.return_value = [MagicMock(), MagicMock()]
        count = connector.cancel_all_orders()
        assert count == 2

    def test_cancel_all_returns_zero_when_none(self, connector):
        connector._client.cancel_orders.return_value = None
        assert connector.cancel_all_orders() == 0


class TestPositions:
    def test_get_positions_returns_list(self, connector):
        mock_pos = MagicMock()
        mock_pos.symbol = "AAPL"
        mock_pos.qty = "100"
        mock_pos.avg_entry_price = "150.00"
        mock_pos.current_price = "155.00"
        mock_pos.market_value = "15500.00"
        mock_pos.unrealized_pl = "500.00"
        mock_pos.unrealized_plpc = "0.0333"
        connector._client.get_all_positions.return_value = [mock_pos]

        positions = connector.get_positions()
        assert len(positions) == 1
        assert positions[0]["symbol"] == "AAPL"
        assert positions[0]["quantity"] == Decimal("100")

    def test_close_all_positions_calls_sdk(self, connector):
        connector.close_all_positions()
        connector._client.close_all_positions.assert_called_once_with(cancel_orders=True)


class TestGetOrder:
    def test_get_order_returns_status_dict(self, connector):
        mock_order = MagicMock()
        mock_order.id = uuid4()
        mock_order.status = "filled"
        mock_order.filled_qty = "100"
        mock_order.filled_avg_price = "150.50"
        mock_order.submitted_at = datetime.now(timezone.utc)
        mock_order.filled_at = datetime.now(timezone.utc)
        connector._client.get_order_by_id.return_value = mock_order

        result = connector.get_order("broker_id_123")
        assert result["status"] == OrderStatus.FILLED
        assert result["filled_quantity"] == Decimal("100")

    def test_enum_status_uses_value_for_mapping(self, connector):
        class DummyStatus:
            value = "filled"

        mock_order = MagicMock()
        mock_order.id = uuid4()
        mock_order.status = DummyStatus()
        mock_order.filled_qty = "100"
        mock_order.filled_avg_price = "150.50"
        mock_order.submitted_at = datetime.now(timezone.utc)
        mock_order.filled_at = datetime.now(timezone.utc)
        connector._client.get_order_by_id.return_value = mock_order

        result = connector.get_order("broker_id_123")
        assert result["status"] == OrderStatus.FILLED

    def test_unknown_status_defaults_to_pending(self, connector):
        mock_order = MagicMock()
        mock_order.id = uuid4()
        mock_order.status = "some_unknown_status"
        mock_order.filled_qty = "0"
        mock_order.filled_avg_price = "0"
        mock_order.submitted_at = None
        mock_order.filled_at = None
        connector._client.get_order_by_id.return_value = mock_order

        result = connector.get_order("x")
        assert result["status"] == OrderStatus.PENDING
