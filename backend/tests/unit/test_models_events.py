"""Tests for event dataclasses — construction, ordering, timestamp normalisation."""
from __future__ import annotations

import heapq
from datetime import datetime, timezone, timedelta
from decimal import Decimal

import pytest

from core.models.events import (
    BarEvent,
    DepthEvent,
    FillEvent,
    HeartbeatEvent,
    NewsEvent,
    OrderEvent,
    QuoteEvent,
    RiskBlockEvent,
    SignalEvent,
    TickEvent,
    EventType,
)
from core.models.enums import DataProvider, OrderSide, OrderType


class TestBaseEventTimestampNormalisation:
    def test_aware_datetime_converted_to_naive_utc(self, sample_candle, utcnow):
        aware_ts = utcnow  # has tzinfo=UTC
        event = BarEvent(timestamp=aware_ts, candle=sample_candle)
        # After normalisation tzinfo should be stripped (naive UTC)
        assert event.timestamp.tzinfo is None

    def test_naive_datetime_unchanged(self, sample_candle):
        naive_ts = datetime(2024, 1, 15, 10, 0, 0)  # no tzinfo
        event = BarEvent(timestamp=naive_ts, candle=sample_candle)
        assert event.timestamp == naive_ts

    def test_non_utc_timezone_converted(self, sample_candle):
        from datetime import timezone as tz
        eastern = timezone(timedelta(hours=-5))
        ts_eastern = datetime(2024, 1, 15, 9, 30, 0, tzinfo=eastern)
        event = BarEvent(timestamp=ts_eastern, candle=sample_candle)
        # Should be converted to UTC naive: 14:30
        assert event.timestamp.hour == 14
        assert event.timestamp.tzinfo is None


class TestEventOrdering:
    def test_events_sorted_by_timestamp_in_heap(self, sample_candle, utcnow):
        t1 = datetime(2024, 1, 15, 10, 0)
        t2 = datetime(2024, 1, 15, 10, 5)
        t3 = datetime(2024, 1, 15, 10, 1)
        e1 = BarEvent(timestamp=t1, candle=sample_candle)
        e2 = BarEvent(timestamp=t2, candle=sample_candle)
        e3 = BarEvent(timestamp=t3, candle=sample_candle)
        heap = [e2, e1, e3]
        heapq.heapify(heap)
        assert heapq.heappop(heap).timestamp == t1
        assert heapq.heappop(heap).timestamp == t3
        assert heapq.heappop(heap).timestamp == t2


class TestAllEventTypes:
    def test_bar_event(self, sample_candle):
        e = BarEvent(timestamp=datetime(2024, 1, 1), candle=sample_candle)
        assert e.event_type == EventType.BAR

    def test_tick_event(self, utcnow):
        from core.models.entities import TickData
        tick = TickData(
            symbol="AAPL", exchange="NASDAQ",
            price=Decimal("185"), size=Decimal("100"),
            timestamp=utcnow, provider=DataProvider.ALPACA,
        )
        e = TickEvent(timestamp=datetime(2024, 1, 1), tick=tick)
        assert e.event_type == EventType.TICK

    def test_quote_event(self, sample_quote):
        e = QuoteEvent(timestamp=datetime(2024, 1, 1), quote=sample_quote)
        assert e.event_type == EventType.QUOTE

    def test_depth_event(self, sample_order_book):
        e = DepthEvent(timestamp=datetime(2024, 1, 1), book=sample_order_book)
        assert e.event_type == EventType.DEPTH

    def test_news_event(self):
        e = NewsEvent(
            timestamp=datetime(2024, 1, 1),
            headline="AAPL beats earnings",
            sentiment_score=0.8,
            symbols=["AAPL"],
            impact_type="earnings",
            source="benzinga",
        )
        assert e.event_type == EventType.NEWS
        assert e.symbols == ["AAPL"]

    def test_signal_event_defaults(self):
        e = SignalEvent(timestamp=datetime(2024, 1, 1))
        assert e.event_type == EventType.SIGNAL
        assert e.side == OrderSide.BUY

    def test_risk_block_event(self):
        e = RiskBlockEvent(
            timestamp=datetime(2024, 1, 1),
            strategy_id="s1",
            symbol="AAPL",
            reason="daily loss",
        )
        assert e.event_type == EventType.RISK_BLOCK

    def test_heartbeat_event(self):
        e = HeartbeatEvent(timestamp=datetime(2024, 1, 1), source="engine")
        assert e.event_type == EventType.HEARTBEAT
        assert e.source == "engine"
