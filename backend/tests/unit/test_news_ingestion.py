"""Tests for news ingestion — classification, urgency, deduplication, signal building."""
from __future__ import annotations

import asyncio
import math
import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

from services.news.ingestion import AlpacaNewsStreamClient, NewsIngestionService
from services.news.entity_extractor import EntityExtractor
from services.news.signal_builder import SentimentSignalBuilder
from core.models.enums import NewsImpactType


TS = datetime(2024, 3, 15, 14, 30, tzinfo=timezone.utc)


class TestAlpacaNewsStreamNormalise:
    def test_normalise_basic_fields(self):
        client = AlpacaNewsStreamClient()
        raw = {
            "headline": "AAPL beats earnings",
            "summary": "Apple beats Q1 earnings",
            "author": "Reporter",
            "source": "benzinga",
            "url": "https://example.com",
            "created_at": "2024-03-15T14:30:00Z",
            "symbols": ["AAPL"],
            "id": "123",
        }
        result = client._normalize(raw)
        assert result["headline"] == "AAPL beats earnings"
        assert result["symbols"] == ["AAPL"]
        assert result["raw_id"] == "123"

    def test_normalise_missing_fields_have_defaults(self):
        client = AlpacaNewsStreamClient()
        result = client._normalize({})
        assert result["headline"] == ""
        assert result["symbols"] == []

    def test_subscribe_symbols_sets_list(self):
        client = AlpacaNewsStreamClient()
        client.subscribe_symbols(["AAPL", "MSFT"])
        assert client._subscribed_symbols == ["AAPL", "MSFT"]

    def test_on_news_registers_handler(self):
        client = AlpacaNewsStreamClient()
        handler = AsyncMock()
        client.on_news(handler)
        assert handler in client._handlers


class TestImpactClassification:
    def setup_method(self):
        self.svc = NewsIngestionService()

    @pytest.mark.parametrize("headline,expected", [
        ("AAPL beats earnings expectations", NewsImpactType.EARNINGS),
        ("AAPL revenue miss for Q3", NewsImpactType.EARNINGS),
        ("Fed raises interest rates", NewsImpactType.MACRO),
        ("GDP growth exceeds forecasts", NewsImpactType.MACRO),
        ("SEC investigation into company", NewsImpactType.REGULATORY),
        ("Company merger acquisition announced", NewsImpactType.MA),
        ("CEO buys shares insider", NewsImpactType.INSIDER),
        ("Analyst upgrade buy rating", NewsImpactType.ANALYST),
        ("Company opens new office", NewsImpactType.GENERAL),
    ])
    def test_classification(self, headline, expected):
        result = self.svc._classify_impact(headline)
        assert result == expected


class TestUrgencyClassification:
    def setup_method(self):
        self.svc = NewsIngestionService()

    def test_breaking_news_recent(self):
        ts = (datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat()
        result = self.svc._classify_urgency({"published_at": ts})
        assert result == "breaking"

    def test_same_day_news(self):
        ts = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
        result = self.svc._classify_urgency({"published_at": ts})
        assert result == "same-day"

    def test_background_news_old(self):
        ts = (datetime.now(timezone.utc) - timedelta(hours=5)).isoformat()
        result = self.svc._classify_urgency({"published_at": ts})
        assert result == "background"

    def test_no_published_at_is_background(self):
        result = self.svc._classify_urgency({})
        assert result == "background"

    def test_empty_published_at_is_background(self):
        result = self.svc._classify_urgency({"published_at": ""})
        assert result == "background"


class TestDeduplication:
    @pytest.mark.asyncio
    async def test_duplicate_news_item_skipped(self):
        svc = NewsIngestionService()
        svc._scorer = AsyncMock()
        svc._scorer.score.return_value = {"score": 0.5, "label": "positive"}
        svc._extractor = AsyncMock()
        svc._extractor.extract.return_value = []
        svc._signal_builder = AsyncMock()
        svc._signal_builder.update = AsyncMock()

        raw = {
            "headline": "Test", "raw_id": "abc123",
            "published_at": TS.isoformat(),
            "source": "test", "symbols": [],
        }
        # First call processes
        await svc._process_news_item(raw)
        # Second call with same ID should be skipped
        call_count_before = svc._scorer.score.call_count
        await svc._process_news_item(raw)
        assert svc._scorer.score.call_count == call_count_before  # no additional call

    @pytest.mark.asyncio
    async def test_empty_headline_skipped(self):
        svc = NewsIngestionService()
        svc._scorer = AsyncMock()
        await svc._process_news_item({"headline": "", "raw_id": "x", "published_at": TS.isoformat()})
        svc._scorer.score.assert_not_called()

    @pytest.mark.asyncio
    async def test_seen_ids_cleared_at_10000(self):
        svc = NewsIngestionService()
        svc._seen_ids = set(str(i) for i in range(10000))
        svc._scorer = AsyncMock()
        svc._scorer.score.return_value = {"score": 0.0, "label": "neutral"}
        svc._extractor = AsyncMock()
        svc._extractor.extract.return_value = []
        svc._signal_builder = AsyncMock()
        svc._signal_builder.update = AsyncMock()

        raw = {
            "headline": "New headline",
            "raw_id": "new_id",
            "published_at": TS.isoformat(),
            "source": "test",
            "symbols": [],
        }
        await svc._process_news_item(raw)
        # After clearing, the set should be small
        assert len(svc._seen_ids) < 10000


class TestEntityExtractor:
    @pytest.mark.asyncio
    async def test_extracts_dollar_prefix_ticker(self):
        extractor = EntityExtractor()
        result = await extractor.extract("$AAPL reports strong earnings")
        assert "AAPL" in result

    @pytest.mark.asyncio
    async def test_extracts_standalone_ticker(self):
        extractor = EntityExtractor()
        result = await extractor.extract("MSFT stock rises after earnings beat")
        assert "MSFT" in result

    @pytest.mark.asyncio
    async def test_filters_false_positives(self):
        extractor = EntityExtractor()
        result = await extractor.extract("The CEO of US company I AM talking to")
        # CEO, US, I, AM should be filtered
        assert "CEO" not in result
        assert "US" not in result

    @pytest.mark.asyncio
    async def test_no_tickers_returns_empty(self):
        extractor = EntityExtractor()
        result = await extractor.extract("just a normal sentence without any tickers")
        # Lowercase words won't match uppercase regex
        assert result == []

    @pytest.mark.asyncio
    async def test_single_char_tickers_filtered(self):
        extractor = EntityExtractor()
        result = await extractor.extract("A stock went up today")
        # "A" is in FALSE_POSITIVES and len < 2
        assert "A" not in result


class TestSentimentSignalBuilder:
    @pytest.mark.asyncio
    async def test_update_creates_signal(self):
        from core.models.entities import NewsItem
        from core.models.enums import DataProvider
        builder = SentimentSignalBuilder()
        news = NewsItem(
            headline="AAPL beats earnings",
            source="test",
            published_at=TS,
            sentiment_score=0.8,
            provider=DataProvider.ALPACA,
        )
        signal = await builder.update("AAPL", news)
        assert signal.symbol == "AAPL"
        assert signal.rolling_score != 0.0

    @pytest.mark.asyncio
    async def test_ema_accumulates_over_multiple_updates(self):
        from core.models.entities import NewsItem
        from core.models.enums import DataProvider
        builder = SentimentSignalBuilder()
        news = NewsItem(
            headline="Good news",
            source="test",
            published_at=TS,
            sentiment_score=1.0,
            provider=DataProvider.ALPACA,
        )
        for _ in range(10):
            await builder.update("AAPL", news)
        sig = builder.get_signal("AAPL")
        # After many positive updates, rolling score should be positive
        assert sig.rolling_score > 0

    def test_get_signal_missing_returns_none(self):
        builder = SentimentSignalBuilder()
        assert builder.get_signal("NONEXISTENT") is None

    def test_get_rolling_score_missing_returns_zero(self):
        builder = SentimentSignalBuilder()
        assert builder.get_rolling_score("UNKNOWN") == 0.0

    @pytest.mark.asyncio
    async def test_old_history_trimmed(self):
        from core.models.entities import NewsItem
        from core.models.enums import DataProvider
        builder = SentimentSignalBuilder()
        old_news = NewsItem(
            headline="Old news",
            source="test",
            published_at=datetime(2020, 1, 1, tzinfo=timezone.utc),  # very old
            sentiment_score=0.5,
            provider=DataProvider.ALPACA,
        )
        await builder.update("AAPL", old_news)
        # History should be trimmed (old item should not be present after 24h cutoff)
        # After update, history might be empty since the item is > 24h old
        history = builder._history.get("AAPL", [])
        assert len(history) == 0
