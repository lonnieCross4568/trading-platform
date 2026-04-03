"""Tests for AlpacaStreamClient message normalisation and subscription management."""
from __future__ import annotations

import pytest
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

from services.market_data.providers.alpaca import AlpacaStreamClient, AlpacaRESTClient
from core.models.entities import UnifiedQuote, UnifiedCandle, UnifiedOrderBook
from core.models.enums import DataProvider


TS_STR = "2024-03-15T14:30:00Z"
TS = datetime(2024, 3, 15, 14, 30, tzinfo=timezone.utc)


@pytest.fixture
def client():
    with patch("services.market_data.providers.alpaca.settings") as mock_settings:
        mock_settings.alpaca_stream_url = "wss://stream.data.alpaca.markets/v2/stocks"
        mock_settings.alpaca_crypto_stream_url = "wss://stream.data.alpaca.markets/v1beta3/crypto/us"
        mock_settings.alpaca_api_key.get_secret_value.return_value = "test_key"
        mock_settings.alpaca_api_secret.get_secret_value.return_value = "test_secret"
        mock_settings.ws_reconnect_base_delay_seconds = 1
        mock_settings.ws_reconnect_max_delay_seconds = 60
        mock_settings.ws_reconnect_max_retries = 5
        c = AlpacaStreamClient(stream_type="equity", feed="sip")
        return c


class TestAlpacaStreamClientInit:
    def test_equity_url_includes_feed(self):
        with patch("services.market_data.providers.alpaca.settings") as s:
            s.alpaca_stream_url = "wss://stream.data.alpaca.markets/v2/stocks"
            s.alpaca_crypto_stream_url = "wss://crypto"
            s.alpaca_api_key.get_secret_value.return_value = "k"
            s.alpaca_api_secret.get_secret_value.return_value = "s"
            c = AlpacaStreamClient(stream_type="equity", feed="sip")
            assert c.url.endswith("sip")

    def test_crypto_url_from_settings(self):
        with patch("services.market_data.providers.alpaca.settings") as s:
            s.alpaca_stream_url = "wss://equity"
            s.alpaca_crypto_stream_url = "wss://crypto.example.com"
            s.alpaca_api_key.get_secret_value.return_value = "k"
            s.alpaca_api_secret.get_secret_value.return_value = "s"
            c = AlpacaStreamClient(stream_type="crypto", feed="us")
            assert c.url == "wss://crypto.example.com"

    def test_initial_state(self, client):
        assert not client._running
        assert client._reconnect_count == 0
        assert client._ws is None


class TestSubscribe:
    def test_subscribe_adds_to_all_channels(self, client):
        client.subscribe(["AAPL", "MSFT"])
        assert "AAPL" in client._subscriptions["trades"]
        assert "AAPL" in client._subscriptions["quotes"]
        assert "AAPL" in client._subscriptions["bars"]
        assert "AAPL" in client._subscriptions["orderbooks"]  # equity stream

    def test_subscribe_no_trades(self, client):
        client.subscribe(["AAPL"], trades=False)
        assert "AAPL" not in client._subscriptions["trades"]
        assert "AAPL" in client._subscriptions["quotes"]

    def test_subscribe_no_quotes(self, client):
        client.subscribe(["AAPL"], quotes=False)
        assert "AAPL" not in client._subscriptions["quotes"]

    def test_subscribe_no_bars(self, client):
        client.subscribe(["AAPL"], bars=False)
        assert "AAPL" not in client._subscriptions["bars"]

    def test_subscribe_no_orderbooks(self, client):
        client.subscribe(["AAPL"], orderbooks=False)
        assert "AAPL" not in client._subscriptions["orderbooks"]

    def test_crypto_stream_skips_orderbooks(self):
        with patch("services.market_data.providers.alpaca.settings") as s:
            s.alpaca_stream_url = "wss://equity"
            s.alpaca_crypto_stream_url = "wss://crypto"
            s.alpaca_api_key.get_secret_value.return_value = "k"
            s.alpaca_api_secret.get_secret_value.return_value = "s"
            c = AlpacaStreamClient(stream_type="crypto")
            c.subscribe(["BTC/USD"], orderbooks=True)
            assert "BTC/USD" not in c._subscriptions["orderbooks"]


class TestOnHandler:
    def test_register_handler(self, client):
        handler = MagicMock()
        client.on("quote", handler)
        assert handler in client._handlers["quote"]

    def test_register_multiple_handlers(self, client):
        h1 = MagicMock()
        h2 = MagicMock()
        client.on("bar", h1)
        client.on("bar", h2)
        assert h1 in client._handlers["bar"]
        assert h2 in client._handlers["bar"]

    def test_register_different_event_types(self, client):
        h1 = MagicMock()
        h2 = MagicMock()
        client.on("quote", h1)
        client.on("trade", h2)
        assert "quote" in client._handlers
        assert "trade" in client._handlers


class TestNormalizeQuote:
    def test_basic_fields(self, client):
        msg = {
            "T": "q", "S": "AAPL",
            "bp": "185.48", "bs": "200",
            "ap": "185.52", "as": "300",
            "ax": "NASDAQ",
            "t": TS_STR,
        }
        result = client._normalize_quote(msg)
        assert isinstance(result, UnifiedQuote)
        assert result.symbol == "AAPL"
        assert result.bid_price == Decimal("185.48")
        assert result.ask_price == Decimal("185.52")
        assert result.bid_size == Decimal("200")
        assert result.ask_size == Decimal("300")
        assert result.exchange == "NASDAQ"
        assert result.provider == DataProvider.ALPACA

    def test_spread_computed(self, client):
        msg = {
            "S": "AAPL",
            "bp": "100.00", "bs": "100",
            "ap": "100.10", "as": "100",
            "t": TS_STR,
        }
        result = client._normalize_quote(msg)
        assert result.spread == Decimal("0.10")

    def test_missing_bid_ask_defaults_to_zero(self, client):
        msg = {"S": "AAPL", "t": TS_STR}
        result = client._normalize_quote(msg)
        assert result.bid_price == Decimal("0")
        assert result.ask_price == Decimal("0")


class TestNormalizeTrade:
    def test_basic_fields(self, client):
        msg = {
            "T": "t", "S": "AAPL",
            "p": "185.50", "s": "100",
            "x": "C",
            "i": "trade_123",
            "t": TS_STR,
        }
        result = client._normalize_trade(msg)
        assert result.symbol == "AAPL"
        assert result.price == Decimal("185.50")
        assert result.size == Decimal("100")
        assert result.exchange == "C"
        assert result.trade_id == "trade_123"
        assert result.provider == DataProvider.ALPACA

    def test_missing_price_defaults_to_zero(self, client):
        msg = {"S": "AAPL", "t": TS_STR}
        result = client._normalize_trade(msg)
        assert result.price == Decimal("0")

    def test_side_is_none(self, client):
        msg = {"S": "AAPL", "p": "100", "s": "10", "t": TS_STR}
        result = client._normalize_trade(msg)
        assert result.side is None


class TestNormalizeBar:
    def test_basic_fields(self, client):
        msg = {
            "T": "b", "S": "AAPL",
            "o": "185.00", "h": "186.00", "l": "184.50", "c": "185.75",
            "v": "125000",
            "vw": "185.40",
            "n": 312,
            "i": "5m",
            "t": TS_STR,
        }
        result = client._normalize_bar(msg)
        assert isinstance(result, UnifiedCandle)
        assert result.symbol == "AAPL"
        assert result.open == Decimal("185.00")
        assert result.high == Decimal("186.00")
        assert result.low == Decimal("184.50")
        assert result.close == Decimal("185.75")
        assert result.volume == Decimal("125000")
        assert result.vwap == Decimal("185.40")
        assert result.trade_count == 312
        assert result.interval == "5m"
        assert result.provider == DataProvider.ALPACA

    def test_missing_vwap_is_none(self, client):
        msg = {
            "S": "AAPL",
            "o": "100", "h": "101", "l": "99", "c": "100.5", "v": "1000",
            "t": TS_STR,
        }
        result = client._normalize_bar(msg)
        assert result.vwap is None

    def test_default_interval_is_1m(self, client):
        msg = {
            "S": "AAPL",
            "o": "100", "h": "101", "l": "99", "c": "100.5", "v": "1000",
            "t": TS_STR,
        }
        result = client._normalize_bar(msg)
        assert result.interval == "1m"


class TestNormalizeOrderBook:
    def test_basic_structure(self, client):
        msg = {
            "T": "o", "S": "AAPL",
            "b": [["185.48", "200"], ["185.46", "300"]],
            "a": [["185.52", "100"], ["185.54", "250"]],
            "t": TS_STR,
        }
        result = client._normalize_orderbook(msg)
        assert isinstance(result, UnifiedOrderBook)
        assert result.symbol == "AAPL"
        assert result.exchange == "alpaca"
        assert len(result.bids) == 2
        assert len(result.asks) == 2
        assert result.provider == DataProvider.ALPACA

    def test_bids_sorted_descending(self, client):
        msg = {
            "S": "AAPL",
            "b": [["185.44", "100"], ["185.48", "200"], ["185.46", "150"]],
            "a": [["185.52", "100"]],
            "t": TS_STR,
        }
        result = client._normalize_orderbook(msg)
        prices = [lvl.price for lvl in result.bids]
        assert prices == sorted(prices, reverse=True)

    def test_asks_sorted_ascending(self, client):
        msg = {
            "S": "AAPL",
            "b": [["185.48", "200"]],
            "a": [["185.56", "100"], ["185.52", "200"], ["185.54", "150"]],
            "t": TS_STR,
        }
        result = client._normalize_orderbook(msg)
        prices = [lvl.price for lvl in result.asks]
        assert prices == sorted(prices)

    def test_empty_bids_and_asks(self, client):
        msg = {"S": "AAPL", "b": [], "a": [], "t": TS_STR}
        result = client._normalize_orderbook(msg)
        assert result.bids == []
        assert result.asks == []

    def test_imbalance_ratio_computed(self, client):
        msg = {
            "S": "AAPL",
            "b": [["185.48", "1000"]],  # large bid depth
            "a": [["185.52", "100"]],   # small ask depth
            "t": TS_STR,
        }
        result = client._normalize_orderbook(msg)
        assert result.imbalance_ratio > 0


class TestSecondsSinceLastMessage:
    def test_returns_float(self, client):
        seconds = client.seconds_since_last_message
        assert isinstance(seconds, float)
        assert seconds >= 0.0


class TestDispatch:
    @pytest.mark.asyncio
    async def test_async_handler_called(self, client):
        calls = []

        async def handler(data):
            calls.append(data)

        client.on("quote", handler)
        await client._dispatch("quote", {"test": True})
        assert calls == [{"test": True}]

    @pytest.mark.asyncio
    async def test_sync_handler_called(self, client):
        calls = []

        def handler(data):
            calls.append(data)

        client.on("trade", handler)
        await client._dispatch("trade", {"x": 1})
        assert calls == [{"x": 1}]

    @pytest.mark.asyncio
    async def test_unknown_event_type_is_noop(self, client):
        # No handlers registered for "unknown" — should not raise
        await client._dispatch("unknown_event", {})

    @pytest.mark.asyncio
    async def test_handler_exception_does_not_propagate(self, client):
        async def bad_handler(data):
            raise RuntimeError("handler error")

        client.on("bar", bad_handler)
        # Should not raise — exceptions are swallowed
        await client._dispatch("bar", {"data": "x"})


class TestAlpacaRESTClientHeaders:
    def test_headers_contain_api_key(self):
        with patch("services.market_data.providers.alpaca.settings") as s:
            s.alpaca_base_url = "https://api.alpaca.markets"
            s.alpaca_paper_base_url = "https://paper-api.alpaca.markets"
            s.alpaca_data_url = "https://data.alpaca.markets"
            s.alpaca_api_key.get_secret_value.return_value = "test_key_123"
            s.alpaca_api_secret.get_secret_value.return_value = "test_secret_456"
            client = AlpacaRESTClient(paper=False)
            assert client._headers["APCA-API-KEY-ID"] == "test_key_123"
            assert client._headers["APCA-API-SECRET-KEY"] == "test_secret_456"

    def test_paper_uses_paper_base_url(self):
        with patch("services.market_data.providers.alpaca.settings") as s:
            s.alpaca_base_url = "https://api.alpaca.markets"
            s.alpaca_paper_base_url = "https://paper-api.alpaca.markets"
            s.alpaca_data_url = "https://data.alpaca.markets"
            s.alpaca_api_key.get_secret_value.return_value = "k"
            s.alpaca_api_secret.get_secret_value.return_value = "s"
            client = AlpacaRESTClient(paper=True)
            assert client._base == "https://paper-api.alpaca.markets"

    def test_live_uses_live_base_url(self):
        with patch("services.market_data.providers.alpaca.settings") as s:
            s.alpaca_base_url = "https://api.alpaca.markets"
            s.alpaca_paper_base_url = "https://paper-api.alpaca.markets"
            s.alpaca_data_url = "https://data.alpaca.markets"
            s.alpaca_api_key.get_secret_value.return_value = "k"
            s.alpaca_api_secret.get_secret_value.return_value = "s"
            client = AlpacaRESTClient(paper=False)
            assert client._base == "https://api.alpaca.markets"
