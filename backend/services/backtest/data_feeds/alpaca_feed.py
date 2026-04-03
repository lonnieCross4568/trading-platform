"""Alpaca historical data feed for the backtest engine."""
from __future__ import annotations

from datetime import datetime

from core.models.entities import UnifiedCandle, UnifiedOrderBook
from services.market_data.providers.alpaca import AlpacaRESTClient


class AlpacaHistoricalFeed:
    def __init__(self) -> None:
        self._client = AlpacaRESTClient(paper=False)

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
