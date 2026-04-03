"""Shared pytest fixtures for the AlgoTrade AI test suite."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

# ── Set required env vars before any imports ─────────────────────────────────
os.environ.setdefault("SECRET_KEY", "test_secret_key_32chars_minimum!!")
os.environ.setdefault("POSTGRES_DSN", "postgresql+asyncpg://test:test@localhost/test")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379")
os.environ.setdefault("ALPACA_API_KEY", "test_key")
os.environ.setdefault("ALPACA_API_SECRET", "test_secret")
os.environ.setdefault("ALPACA_PAPER_API_KEY", "test_paper_key")
os.environ.setdefault("ALPACA_PAPER_API_SECRET", "test_paper_secret")
os.environ.setdefault("ANTHROPIC_API_KEY", "test_anthropic_key")
os.environ.setdefault("LIVE_TRADING_ENABLED", "false")

from core.models.entities import (  # noqa: E402
    UnifiedCandle,
    UnifiedOrderBook,
    UnifiedQuote,
    OrderBookLevel,
    TickData,
)
from core.models.enums import DataProvider, OrderSide, OrderType  # noqa: E402
from core.models.events import BarEvent, FillEvent, Fill  # noqa: E402


@pytest.fixture
def utcnow() -> datetime:
    return datetime(2024, 3, 15, 14, 30, 0, tzinfo=timezone.utc)


@pytest.fixture
def sample_candle(utcnow) -> UnifiedCandle:
    return UnifiedCandle(
        symbol="AAPL",
        interval="5m",
        open=Decimal("185.20"),
        high=Decimal("185.80"),
        low=Decimal("184.90"),
        close=Decimal("185.50"),
        volume=Decimal("125430"),
        vwap=Decimal("185.35"),
        trade_count=312,
        timestamp=utcnow,
        provider=DataProvider.ALPACA,
    )


@pytest.fixture
def sample_quote(utcnow) -> UnifiedQuote:
    return UnifiedQuote(
        symbol="AAPL",
        exchange="NASDAQ",
        bid_price=Decimal("185.48"),
        bid_size=Decimal("200"),
        ask_price=Decimal("185.52"),
        ask_size=Decimal("300"),
        last_price=Decimal("185.50"),
        timestamp=utcnow,
        provider=DataProvider.ALPACA,
    )


@pytest.fixture
def sample_order_book(utcnow) -> UnifiedOrderBook:
    bids = [
        OrderBookLevel(price=Decimal("185.48"), size=Decimal("200")),
        OrderBookLevel(price=Decimal("185.46"), size=Decimal("300")),
        OrderBookLevel(price=Decimal("185.44"), size=Decimal("150")),
    ]
    asks = [
        OrderBookLevel(price=Decimal("185.52"), size=Decimal("100")),
        OrderBookLevel(price=Decimal("185.54"), size=Decimal("250")),
        OrderBookLevel(price=Decimal("185.56"), size=Decimal("200")),
    ]
    return UnifiedOrderBook(
        symbol="AAPL",
        exchange="NASDAQ",
        bids=bids,
        asks=asks,
        timestamp=utcnow,
        provider=DataProvider.ALPACA,
    )


@pytest.fixture
def mock_portfolio():
    p = MagicMock()
    p.cash = Decimal("10000")
    p.equity = Decimal("10000")
    p.open_positions = {}
    p.get_symbol_exposure.return_value = Decimal("0")
    p.get_sector_exposure.return_value = Decimal("0")
    return p
