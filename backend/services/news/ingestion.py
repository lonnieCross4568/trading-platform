"""
News ingestion service — streams news from Alpaca/Benzinga WebSocket
and enriches items with sentiment scoring and symbol association.

Alpaca Algo Trader Plus includes Benzinga news at no additional cost.
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone

import websockets

from core.config import get_settings
from core.models.entities import NewsItem, NewsSymbolAssociation, SentimentSignal
from core.models.enums import DataProvider, NewsImpactType, NewsSentimentLabel
from .scorer import SentimentScorer
from .entity_extractor import EntityExtractor
from .signal_builder import SentimentSignalBuilder

logger = logging.getLogger(__name__)
settings = get_settings()


class AlpacaNewsStreamClient:
    """
    Streams real-time news from Alpaca's Benzinga-powered news WebSocket.
    Endpoint: wss://stream.data.alpaca.markets/v1beta1/news
    Included with Alpaca Algo Trader Plus at no extra cost.
    """

    def __init__(self) -> None:
        self._ws = None
        self._running = False
        self._handlers: list = []
        self._subscribed_symbols: list[str] = ["*"]  # "*" = all symbols

    def on_news(self, handler) -> None:
        self._handlers.append(handler)

    def subscribe_symbols(self, symbols: list[str]) -> None:
        self._subscribed_symbols = symbols

    async def start(self) -> None:
        self._running = True
        reconnect_count = 0
        while self._running:
            try:
                await self._connect()
                reconnect_count = 0
            except Exception as exc:
                if not self._running:
                    break
                delay = min(2 ** reconnect_count, 60)
                reconnect_count += 1
                logger.warning("News stream disconnected: %s. Reconnecting in %ds", exc, delay)
                await asyncio.sleep(delay)

    async def stop(self) -> None:
        self._running = False
        if self._ws:
            await self._ws.close()

    async def _connect(self) -> None:
        url = settings.alpaca_news_stream_url
        async with websockets.connect(url) as ws:
            self._ws = ws

            # Authenticate
            await ws.send(json.dumps({
                "action": "auth",
                "key": settings.alpaca_api_key.get_secret_value(),
                "secret": settings.alpaca_api_secret.get_secret_value(),
            }))
            resp = json.loads(await ws.recv())
            if not any(msg.get("T") == "success" for msg in (resp if isinstance(resp, list) else [resp])):
                raise ValueError(f"News stream auth failed: {resp}")

            # Subscribe
            await ws.send(json.dumps({
                "action": "subscribe",
                "news": self._subscribed_symbols,
            }))

            logger.info("Alpaca news stream connected, subscribed to: %s", self._subscribed_symbols)

            async for raw in ws:
                messages = json.loads(raw)
                if not isinstance(messages, list):
                    messages = [messages]
                for msg in messages:
                    if msg.get("T") == "n":
                        await self._dispatch(msg)

    async def _dispatch(self, raw_news: dict) -> None:
        news_item = self._normalize(raw_news)
        for handler in self._handlers:
            try:
                await handler(news_item)
            except Exception:
                logger.exception("News handler error")

    def _normalize(self, msg: dict) -> dict:
        return {
            "headline": msg.get("headline", ""),
            "summary": msg.get("summary", ""),
            "author": msg.get("author", ""),
            "source": msg.get("source", "benzinga"),
            "url": msg.get("url", ""),
            "published_at": msg.get("created_at", datetime.now(timezone.utc).isoformat()),
            "symbols": msg.get("symbols", []),
            "raw_id": msg.get("id"),
        }


class NewsIngestionService:
    """
    Full news ingestion pipeline:
    Stream → Score → Associate → Publish to Redis
    """

    def __init__(self) -> None:
        self._stream = AlpacaNewsStreamClient()
        self._scorer = SentimentScorer()
        self._extractor = EntityExtractor()
        self._signal_builder = SentimentSignalBuilder()
        self._seen_ids: set[str] = set()

    async def start(self) -> None:
        """Start the full ingestion pipeline."""
        if settings.news_sentiment_enabled:
            self._stream.on_news(self._process_news_item)
            await self._stream.start()

    async def _process_news_item(self, raw: dict) -> None:
        """Process a single news item through the full pipeline."""
        # Deduplication
        raw_id = str(raw.get("raw_id", ""))
        if raw_id and raw_id in self._seen_ids:
            return
        if raw_id:
            self._seen_ids.add(raw_id)
            if len(self._seen_ids) > 10000:
                self._seen_ids.clear()  # Prevent unbounded growth

        headline = raw.get("headline", "")
        if not headline:
            return

        # Sentiment scoring
        sentiment_result = await self._scorer.score(headline, raw.get("summary", ""))

        # Impact classification
        impact_type = self._classify_impact(headline)

        # Build NewsItem
        news_item = NewsItem(
            headline=headline,
            body=raw.get("summary"),
            source=raw.get("source", "alpaca"),
            url=raw.get("url"),
            published_at=datetime.fromisoformat(raw["published_at"].replace("Z", "+00:00")),
            sentiment_score=sentiment_result["score"],
            sentiment_label=NewsSentimentLabel(sentiment_result["label"]),
            impact_type=impact_type,
            urgency=self._classify_urgency(raw),
            provider=DataProvider.ALPACA,
        )

        # Symbol association
        symbols = raw.get("symbols", [])
        extracted_symbols = await self._extractor.extract(headline)
        all_symbols = list(set(symbols + extracted_symbols))

        # Update rolling sentiment signals
        for symbol in all_symbols:
            await self._signal_builder.update(symbol, news_item)

        # Publish to Redis for strategy engine consumption
        await self._publish(news_item, all_symbols)

        logger.debug(
            "News processed: '%s...' sentiment=%.2f symbols=%s",
            headline[:50],
            news_item.sentiment_score,
            all_symbols,
        )

    def _classify_impact(self, headline: str) -> NewsImpactType:
        """Simple keyword-based impact classification."""
        headline_lower = headline.lower()
        if any(w in headline_lower for w in ["earnings", "revenue", "eps", "beat", "miss", "guidance"]):
            return NewsImpactType.EARNINGS
        if any(w in headline_lower for w in ["fed", "fomc", "inflation", "gdp", "unemployment", "rate"]):
            return NewsImpactType.MACRO
        if any(w in headline_lower for w in ["sec", "regulatory", "fine", "lawsuit", "investigation"]):
            return NewsImpactType.REGULATORY
        if any(w in headline_lower for w in ["merger", "acquisition", "buyout", "deal", "takeover"]):
            return NewsImpactType.MA
        if any(w in headline_lower for w in ["insider", "ceo", "cfo", "buys", "sells shares"]):
            return NewsImpactType.INSIDER
        if any(w in headline_lower for w in ["upgrade", "downgrade", "price target", "analyst"]):
            return NewsImpactType.ANALYST
        return NewsImpactType.GENERAL

    def _classify_urgency(self, raw: dict) -> str:
        published = raw.get("published_at", "")
        if not published:
            return "background"
        pub_dt = datetime.fromisoformat(published.replace("Z", "+00:00"))
        age_minutes = (datetime.now(timezone.utc) - pub_dt).total_seconds() / 60
        if age_minutes < 5:
            return "breaking"
        if age_minutes < 60:
            return "same-day"
        return "background"

    async def _publish(self, news_item: NewsItem, symbols: list[str]) -> None:
        """Publish news signal to Redis for strategy engine consumption."""
        # In production: use redis pub/sub
        pass
