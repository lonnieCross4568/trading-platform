"""Unit tests for AlpacaRESTClient — crypto vs equity routing."""
from __future__ import annotations

from aiohttp import ClientResponseError, RequestInfo
from multidict import CIMultiDictProxy, CIMultiDict
from yarl import URL
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from services.market_data.providers.alpaca import AlpacaRESTClient


class TestIsCrypto:
    def test_btc_usd_is_crypto(self):
        assert AlpacaRESTClient._is_crypto("BTC/USD") is True

    def test_eth_usd_is_crypto(self):
        assert AlpacaRESTClient._is_crypto("ETH/USD") is True

    def test_sol_usd_is_crypto(self):
        assert AlpacaRESTClient._is_crypto("SOL/USD") is True

    def test_spy_is_not_crypto(self):
        assert AlpacaRESTClient._is_crypto("SPY") is False

    def test_aapl_is_not_crypto(self):
        assert AlpacaRESTClient._is_crypto("AAPL") is False

    def test_btcusd_no_slash_is_not_crypto(self):
        # Without a slash we treat as equity (user typed wrong format)
        assert AlpacaRESTClient._is_crypto("BTCUSD") is False


class TestNormalizeTimeframe:
    """Alpaca requires canonical format ('1Day', '1Hour', etc.) — reject shorthand."""

    def test_1D_maps_to_1Day(self):
        assert AlpacaRESTClient._normalize_timeframe("1D") == "1Day"

    def test_1H_maps_to_1Hour(self):
        assert AlpacaRESTClient._normalize_timeframe("1H") == "1Hour"

    def test_5m_maps_to_5Min(self):
        assert AlpacaRESTClient._normalize_timeframe("5m") == "5Min"

    def test_canonical_value_unchanged(self):
        assert AlpacaRESTClient._normalize_timeframe("1Day") == "1Day"
        assert AlpacaRESTClient._normalize_timeframe("1Min") == "1Min"
        assert AlpacaRESTClient._normalize_timeframe("15Min") == "15Min"

    def test_unknown_value_passed_through(self):
        assert AlpacaRESTClient._normalize_timeframe("custom") == "custom"


class TestGetBarsRouting:
    """Verify that get_bars hits the correct endpoint for equity vs crypto."""

    def _make_client(self) -> AlpacaRESTClient:
        with patch("services.market_data.providers.alpaca.settings") as s:
            s.alpaca_api_key.get_secret_value.return_value = "key"
            s.alpaca_api_secret.get_secret_value.return_value = "secret"
            s.alpaca_base_url = "https://api.alpaca.markets"
            s.alpaca_paper_base_url = "https://paper-api.alpaca.markets"
            s.alpaca_data_url = "https://data.alpaca.markets"
            return AlpacaRESTClient(paper=False)

    def _mock_session(self, response_data: dict):
        """Build a mock aiohttp session that returns response_data once."""
        resp = AsyncMock()
        resp.raise_for_status = MagicMock()
        resp.json = AsyncMock(return_value=response_data)
        resp.__aenter__ = AsyncMock(return_value=resp)
        resp.__aexit__ = AsyncMock(return_value=False)

        get_cm = MagicMock()
        get_cm.__aenter__ = AsyncMock(return_value=resp)
        get_cm.__aexit__ = AsyncMock(return_value=False)

        session = MagicMock()
        session.get = MagicMock(return_value=get_cm)
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        return session

    @pytest.mark.asyncio
    async def test_equity_hits_stocks_endpoint(self):
        from datetime import datetime, timezone
        client = self._make_client()

        bar = {"o": "100", "h": "101", "l": "99", "c": "100.5",
               "v": "1000000", "vw": "100.3", "n": 500,
               "t": "2024-01-02T00:00:00Z"}
        session = self._mock_session({"bars": [bar], "next_page_token": None})

        with patch("aiohttp.ClientSession", return_value=session):
            await client.get_bars(
                "SPY", "1Day",
                datetime(2024, 1, 1, tzinfo=timezone.utc),
                datetime(2024, 1, 31, tzinfo=timezone.utc),
            )

        called_url = session.get.call_args[0][0]
        assert "/v2/stocks/SPY/bars" in called_url
        assert "crypto" not in called_url

    @pytest.mark.asyncio
    async def test_crypto_hits_crypto_endpoint(self):
        from datetime import datetime, timezone
        client = self._make_client()

        bar = {"o": "40000", "h": "41000", "l": "39000", "c": "40500",
               "v": "500", "vw": "40200", "n": 1000,
               "t": "2024-01-02T00:00:00Z"}
        session = self._mock_session(
            {"bars": {"BTC/USD": [bar]}, "next_page_token": None}
        )

        with patch("aiohttp.ClientSession", return_value=session):
            candles = await client.get_bars(
                "BTC/USD", "1Day",
                datetime(2024, 1, 1, tzinfo=timezone.utc),
                datetime(2024, 1, 31, tzinfo=timezone.utc),
            )

        called_url = session.get.call_args[0][0]
        assert "/v1beta3/crypto/us/bars" in called_url
        assert "stocks" not in called_url
        assert len(candles) == 1
        assert candles[0].symbol == "BTC/USD"

    @pytest.mark.asyncio
    async def test_crypto_params_use_symbols_not_feed(self):
        """Crypto request must use 'symbols' param, not 'feed' (equity-only param)."""
        from datetime import datetime, timezone
        client = self._make_client()

        session = self._mock_session(
            {"bars": {"ETH/USD": []}, "next_page_token": None}
        )

        with patch("aiohttp.ClientSession", return_value=session):
            await client.get_bars(
                "ETH/USD", "1Day",
                datetime(2024, 1, 1, tzinfo=timezone.utc),
                datetime(2024, 1, 31, tzinfo=timezone.utc),
            )

        call_kwargs = session.get.call_args
        params = call_kwargs[1].get("params") or call_kwargs[0][1] if len(call_kwargs[0]) > 1 else {}
        # params is passed as keyword arg to session.get
        actual_params = session.get.call_args.kwargs.get("params") or session.get.call_args.args[1] if len(session.get.call_args.args) > 1 else session.get.call_args[1].get("params", {})
        assert "feed" not in str(session.get.call_args)
        assert "ETH/USD" in str(session.get.call_args)


class TestCircuitBreakerAndHealth:
    def _make_client(self, paper: bool = False) -> AlpacaRESTClient:
        with patch("services.market_data.providers.alpaca.settings") as s:
            s.alpaca_api_key.get_secret_value.return_value = "live_key"
            s.alpaca_api_secret.get_secret_value.return_value = "live_secret"
            s.alpaca_paper_api_key.get_secret_value.return_value = "paper_key"
            s.alpaca_paper_api_secret.get_secret_value.return_value = "paper_secret"
            s.alpaca_base_url = "https://api.alpaca.markets"
            s.alpaca_paper_base_url = "https://paper-api.alpaca.markets"
            s.alpaca_data_url = "https://data.alpaca.markets"
            return AlpacaRESTClient(paper=paper)

    def _failing_session(self):
        req_info = RequestInfo(url=URL("https://data.alpaca.markets"), method="GET", headers=CIMultiDictProxy(CIMultiDict()), real_url=URL("https://data.alpaca.markets"))
        response_error = ClientResponseError(req_info, (), status=503, message="down")

        resp = MagicMock()
        resp.raise_for_status.side_effect = response_error

        session = MagicMock()
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=resp)
        cm.__aexit__ = AsyncMock(return_value=False)
        session.get.return_value = cm
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        return session

    @pytest.mark.asyncio
    async def test_three_failures_open_circuit_breaker(self):
        client = self._make_client()
        session = self._failing_session()

        with patch("aiohttp.ClientSession", return_value=session), \
             patch("services.market_data.providers.alpaca.dispatch_alert", new=AsyncMock(return_value={"status": "sent"})) as mock_alert:
            for _ in range(3):
                with pytest.raises(ClientResponseError):
                    await client.get_news(limit=1)

        assert client.circuit_breaker_state == "open"
        mock_alert.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_open_circuit_breaker_halts_subsequent_calls(self):
        client = self._make_client()
        client._circuit_breaker.record_failure()
        client._circuit_breaker.record_failure()
        client._circuit_breaker.record_failure()

        with pytest.raises(RuntimeError, match="circuit breaker is open"):
            await client.get_news(limit=1)

    def test_paper_client_uses_paper_credentials_when_available(self):
        client = self._make_client(paper=True)
        assert client._headers["APCA-API-KEY-ID"] == "paper_key"
        assert client._headers["APCA-API-SECRET-KEY"] == "paper_secret"

    @pytest.mark.asyncio
    async def test_success_after_half_open_dispatches_recovery_alert(self):
        client = self._make_client()
        client._circuit_breaker.failure_threshold = 1
        client._circuit_breaker.recovery_timeout = 0
        client._circuit_breaker.record_failure()

        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json = AsyncMock(return_value=[])
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=resp)
        cm.__aexit__ = AsyncMock(return_value=False)
        session = MagicMock()
        session.get.return_value = cm
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)

        with patch("aiohttp.ClientSession", return_value=session), \
             patch("services.market_data.providers.alpaca.dispatch_alert", new=AsyncMock(return_value={"status": "sent"})) as mock_alert:
            await client.get_news(limit=1)

        assert client.circuit_breaker_state == "closed"
        mock_alert.assert_awaited()
