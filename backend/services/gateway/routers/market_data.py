"""Market data REST endpoints — quotes, bars, order book snapshots."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from core.config import get_settings
from services.market_data.providers.alpaca import AlpacaRESTClient
from ..middleware.auth import get_current_user

router = APIRouter()
logger = logging.getLogger(__name__)
settings = get_settings()

# Crypto symbols traded on Alpaca's crypto endpoint
_CRYPTO_SYMBOLS = {
    "BTC/USD", "ETH/USD", "SOL/USD", "DOGE/USD", "AVAX/USD",
    "LINK/USD", "LTC/USD", "BCH/USD", "XRP/USD", "AAVE/USD",
}


def _is_crypto(symbol: str) -> bool:
    return "/" in symbol or symbol.upper() in _CRYPTO_SYMBOLS


@router.get("/quote/{symbol}")
async def get_quote(
    symbol: str,
    user_id: Annotated[str, Depends(get_current_user)],
) -> dict:
    """
    Latest best bid/ask quote for a symbol.
    In production: reads latest cached value from Redis.
    """
    return {"symbol": symbol.upper(), "data": None, "cached": False}


@router.get("/bars")
async def get_bars(
    user_id: Annotated[str, Depends(get_current_user)],
    symbol: str = Query(..., description="Ticker symbol, e.g. AAPL or BTC/USD"),
    timeframe: str = Query(default="5Min", description="Bar interval, e.g. 1Min, 5Min, 1Hour, 1Day"),
    limit: int = Query(default=100, ge=1, le=1000),
) -> list[dict]:
    """
    Historical OHLCV bars for a symbol. Fetches from Alpaca REST.
    """
    api_key = settings.alpaca_api_key.get_secret_value()
    if not api_key:
        return []

    symbol = symbol.upper()
    end = datetime.now(timezone.utc)
    lookback_map = {
        "1Min": timedelta(hours=4),
        "5Min": timedelta(hours=12),
        "15Min": timedelta(days=2),
        "1Hour": timedelta(days=7),
        "1Day": timedelta(days=200),
    }
    lookback = lookback_map.get(timeframe, timedelta(days=2))
    start = end - lookback

    try:
        if _is_crypto(symbol):
            candles = await _get_crypto_bars(symbol, timeframe, start, end, limit)
        else:
            client = AlpacaRESTClient()
            candles = await client.get_bars(
                symbol=symbol,
                timeframe=timeframe,
                start=start,
                end=end,
                limit=limit,
            )
    except Exception as exc:
        logger.warning("Failed to fetch bars for %s: %s", symbol, exc)
        raise HTTPException(status_code=502, detail=f"Data provider error: {exc}")

    candles = candles[-limit:]
    return [
        {
            "symbol": c.symbol,
            "interval": c.interval,
            "open": float(c.open),
            "high": float(c.high),
            "low": float(c.low),
            "close": float(c.close),
            "volume": float(c.volume),
            "timestamp": c.timestamp.isoformat(),
        }
        for c in candles
    ]


async def _get_crypto_bars(
    symbol: str,
    timeframe: str,
    start: datetime,
    end: datetime,
    limit: int,
) -> list:
    """Fetch crypto bars from Alpaca's crypto REST endpoint."""
    import aiohttp
    from decimal import Decimal
    from core.models.entities import UnifiedCandle
    from core.models.enums import DataProvider

    headers = {
        "APCA-API-KEY-ID": settings.alpaca_api_key.get_secret_value(),
        "APCA-API-SECRET-KEY": settings.alpaca_api_secret.get_secret_value(),
    }
    endpoint = f"{settings.alpaca_data_url}/v1beta3/crypto/us/bars"
    params = {
        "symbols": symbol,
        "timeframe": timeframe,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "limit": limit,
    }

    candles = []
    async with aiohttp.ClientSession(headers=headers) as session:
        while True:
            async with session.get(endpoint, params=params) as resp:
                if resp.status == 422:
                    return []
                resp.raise_for_status()
                data = await resp.json()
                bars = data.get("bars", {}).get(symbol, [])
                for bar in bars:
                    candles.append(UnifiedCandle(
                        symbol=symbol,
                        interval=timeframe,
                        open=Decimal(str(bar["o"])),
                        high=Decimal(str(bar["h"])),
                        low=Decimal(str(bar["l"])),
                        close=Decimal(str(bar["c"])),
                        volume=Decimal(str(bar["v"])),
                        vwap=Decimal(str(bar.get("vw", bar["c"]))),
                        trade_count=bar.get("n"),
                        timestamp=datetime.fromisoformat(bar["t"].replace("Z", "+00:00")),
                        provider=DataProvider.ALPACA,
                    ))
                next_token = data.get("next_page_token")
                if not next_token or len(candles) >= limit:
                    break
                params["page_token"] = next_token
    return candles


@router.get("/orderbook/{symbol}")
async def get_orderbook(
    symbol: str,
    user_id: Annotated[str, Depends(get_current_user)],
    depth: int = Query(default=10, ge=1, le=50),
) -> dict:
    """
    Current Level 2 order book snapshot.
    In production: reads latest snapshot from Redis.
    """
    return {"symbol": symbol.upper(), "bids": [], "asks": [], "cached": False}


@router.get("/symbols")
async def search_symbols(
    user_id: Annotated[str, Depends(get_current_user)],
    q: str = Query(default="", description="Search query"),
    asset_class: str = Query(default="equity", description="equity or crypto"),
) -> list[dict]:
    """Search tradeable symbols."""
    return []
