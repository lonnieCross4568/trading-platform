"""Alpaca historical data feed for the backtest engine."""
from __future__ import annotations

from datetime import datetime

from core.config import get_settings
from core.models.entities import UnifiedCandle, UnifiedOrderBook
from services.market_data.providers.alpaca import AlpacaRESTClient

_settings = get_settings()


class AlpacaHistoricalFeed:
    def __init__(self) -> None:
        # Respect the paper/live setting from environment rather than hardcoding paper=False.
        # Historical data access uses the same API key routing as other broker calls.
        paper = not _settings.live_trading_enabled
        self._client = AlpacaRESTClient(paper=paper)

    async def get_bars(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> list[UnifiedCandle]:
        return await self._client.get_bars(symbol, timeframe, start, end)

    async def get_orderbook_snapshots(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
    ) -> list[UnifiedOrderBook]:
        # Polygon.io provides historical order book snapshots
        # Alpaca does not offer historical L2 — return empty for now
        return []
