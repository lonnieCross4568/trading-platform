"""
News ingestion service — streams news from Alpaca/Benzinga WebSocket
and enriches items with sentiment scoring and symbol association.

Alpaca Algo Trader Plus includes Benzinga news at no additional cost.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
from datetime import datetime, timezone
from typing import Any

import websockets

from core.config import get_settings
from core.models.entities import NewsItem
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
        await self._process_pipeline_item(raw, item_kind="news")

    async def process_alternative_data_item(self, raw: dict) -> None:
        """
        Ingest a normalized alternative-data payload through the same symbol,
        sentiment, and publish pipeline as conventional news.

        Supported `data_type` values:
          - options_flow
          - dark_pool
          - short_interest
        """
        await self._process_pipeline_item(raw, item_kind="alternative_data")

    async def _process_pipeline_item(self, raw: dict, *, item_kind: str) -> None:
        """Process a news or alternative-data payload through the full pipeline."""
        # Deduplication
        raw_id = str(raw.get("raw_id", ""))
        if raw_id and raw_id in self._seen_ids:
            return
        if raw_id:
            self._seen_ids.add(raw_id)
            if len(self._seen_ids) > 10000:
                self._seen_ids.clear()  # Prevent unbounded growth

        normalized = self._normalize_pipeline_item(raw, item_kind=item_kind)
        if normalized is None:
            return

        headline = normalized["headline"]

        # Sentiment scoring
        sentiment_result = await self._resolve_sentiment_result(normalized)
        impact_type = normalized["impact_type"]

        # Build NewsItem
        news_item = NewsItem(
            headline=headline,
            body=normalized.get("summary"),
            source=normalized["source"],
            url=normalized.get("url"),
            published_at=normalized["published_at"],
            sentiment_score=sentiment_result["score"],
            sentiment_label=NewsSentimentLabel(sentiment_result["label"]),
            impact_type=impact_type,
            urgency=self._classify_urgency({"published_at": normalized["published_at"].isoformat()}),
            provider=normalized["provider"],
            metadata=normalized.get("metadata", {}),
        )

        # Symbol association
        symbols = normalized.get("symbols", [])
        extracted_symbols = await self._extractor.extract(headline)
        all_symbols = sorted(set(symbols + extracted_symbols))
        if not all_symbols:
            return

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

    def _normalize_pipeline_item(
        self,
        raw: dict[str, Any],
        *,
        item_kind: str,
    ) -> dict[str, Any] | None:
        if item_kind == "alternative_data":
            return self._normalize_alternative_data_item(raw)
        return self._normalize_news_item(raw)

    def _normalize_news_item(self, raw: dict[str, Any]) -> dict[str, Any] | None:
        headline = str(raw.get("headline", "")).strip()
        if not headline:
            return None

        published_at = self._parse_published_at(raw.get("published_at"))
        provider = self._coerce_provider(raw.get("provider"), default=DataProvider.ALPACA)
        summary = raw.get("summary")
        if summary is not None:
            summary = str(summary)

        return {
            "headline": headline,
            "summary": summary,
            "source": str(raw.get("source", "alpaca")).strip() or "alpaca",
            "url": raw.get("url"),
            "published_at": published_at,
            "symbols": self._coerce_symbols(raw),
            "impact_type": self._impact_type_from_raw(raw) or self._classify_impact(headline),
            "provider": provider,
            "metadata": {
                "item_kind": "news",
                **self._coerce_metadata(raw.get("metadata")),
            },
            "item_kind": "news",
        }

    def _normalize_alternative_data_item(self, raw: dict[str, Any]) -> dict[str, Any] | None:
        impact_type = self._impact_type_from_raw(raw)
        if impact_type not in {
            NewsImpactType.OPTIONS_FLOW,
            NewsImpactType.DARK_POOL,
            NewsImpactType.SHORT_INTEREST,
        }:
            alt_kind = str(
                raw.get("data_type")
                or raw.get("alt_data_type")
                or raw.get("event_type")
                or raw.get("type")
                or ""
            ).strip().lower()
            impact_type = self._impact_type_from_alternative_kind(alt_kind)
        if impact_type is None:
            return None

        symbols = self._coerce_symbols(raw)
        if not symbols:
            return None

        published_at = self._parse_published_at(raw.get("published_at"))
        source = str(raw.get("source", "alternative_data")).strip() or "alternative_data"
        summary = raw.get("summary") or raw.get("body")
        if summary is not None:
            summary = str(summary)
        metadata = self._build_alternative_metadata(raw, impact_type)
        headline = str(raw.get("headline", "")).strip() or self._build_alternative_headline(
            impact_type=impact_type,
            symbols=symbols,
            metadata=metadata,
        )

        normalized = {
            "headline": headline,
            "summary": summary,
            "source": source,
            "url": raw.get("url"),
            "published_at": published_at,
            "symbols": symbols,
            "impact_type": impact_type,
            "provider": self._coerce_provider(raw.get("provider"), default=DataProvider.SYNTHETIC),
            "metadata": metadata,
            "item_kind": "alternative_data",
        }
        sentiment_override = self._score_alternative_data(raw, impact_type, metadata)
        if sentiment_override is not None:
            normalized["sentiment_override"] = sentiment_override
        return normalized

    async def _resolve_sentiment_result(self, normalized: dict[str, Any]) -> dict[str, Any]:
        override = normalized.get("sentiment_override")
        if isinstance(override, dict):
            return override
        return await self._scorer.score(
            normalized["headline"],
            normalized.get("summary", "") or "",
        )

    def _classify_impact(self, headline: str) -> NewsImpactType:
        """Simple keyword-based impact classification."""
        headline_lower = headline.lower()
        if any(
            w in headline_lower
            for w in [
                "options flow",
                "call sweep",
                "put sweep",
                "unusual options",
                "block trade in calls",
                "block trade in puts",
            ]
        ):
            return NewsImpactType.OPTIONS_FLOW
        if any(
            w in headline_lower
            for w in [
                "dark pool",
                "off-exchange print",
                "off exchange print",
                "institutional print",
            ]
        ):
            return NewsImpactType.DARK_POOL
        if any(
            w in headline_lower
            for w in [
                "short interest",
                "days to cover",
                "borrow fee",
                "cost to borrow",
                "float sold short",
            ]
        ):
            return NewsImpactType.SHORT_INTEREST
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

    @staticmethod
    def _coerce_symbols(raw: dict[str, Any]) -> list[str]:
        symbols = raw.get("symbols")
        if isinstance(symbols, str):
            symbols = [symbols]
        elif symbols is None:
            symbol = raw.get("symbol")
            symbols = [symbol] if symbol else []
        elif not isinstance(symbols, list):
            symbols = [symbols]

        cleaned: list[str] = []
        for symbol in symbols:
            normalized = str(symbol or "").strip().upper()
            if normalized:
                cleaned.append(normalized)
        return cleaned

    @staticmethod
    def _coerce_provider(value: Any, *, default: DataProvider) -> DataProvider:
        if isinstance(value, DataProvider):
            return value
        try:
            return DataProvider(str(value).strip().lower())
        except Exception:
            return default

    @staticmethod
    def _parse_published_at(value: Any) -> datetime:
        if isinstance(value, datetime):
            dt = value
        else:
            raw = str(value or "").strip()
            if not raw:
                return datetime.now(timezone.utc)
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    @staticmethod
    def _coerce_metadata(value: Any) -> dict[str, Any]:
        return dict(value) if isinstance(value, dict) else {}

    @staticmethod
    def _impact_type_from_raw(raw: dict[str, Any]) -> NewsImpactType | None:
        raw_value = raw.get("impact_type")
        if raw_value is None:
            return None
        try:
            return NewsImpactType(str(raw_value).strip().lower())
        except ValueError:
            return None

    @staticmethod
    def _impact_type_from_alternative_kind(kind: str) -> NewsImpactType | None:
        normalized = kind.replace("-", "_").replace(" ", "_")
        mapping = {
            "options": NewsImpactType.OPTIONS_FLOW,
            "options_flow": NewsImpactType.OPTIONS_FLOW,
            "unusual_options": NewsImpactType.OPTIONS_FLOW,
            "dark_pool": NewsImpactType.DARK_POOL,
            "darkpool": NewsImpactType.DARK_POOL,
            "dark_pool_print": NewsImpactType.DARK_POOL,
            "dark_pool_prints": NewsImpactType.DARK_POOL,
            "short_interest": NewsImpactType.SHORT_INTEREST,
            "shortinterest": NewsImpactType.SHORT_INTEREST,
            "borrow_fee": NewsImpactType.SHORT_INTEREST,
        }
        return mapping.get(normalized)

    @staticmethod
    def _build_alternative_metadata(
        raw: dict[str, Any],
        impact_type: NewsImpactType,
    ) -> dict[str, Any]:
        metadata = NewsIngestionService._coerce_metadata(raw.get("metadata"))
        metadata.setdefault("item_kind", "alternative_data")
        metadata.setdefault("impact_type", impact_type.value)

        keys_by_impact = {
            NewsImpactType.OPTIONS_FLOW: (
                "direction",
                "call_put_ratio",
                "net_premium",
                "call_premium",
                "put_premium",
                "premium",
                "contract_count",
                "expiry",
                "strike",
            ),
            NewsImpactType.DARK_POOL: (
                "direction",
                "notional",
                "premium",
                "price",
                "price_vs_close_bps",
                "share_count",
                "venue",
            ),
            NewsImpactType.SHORT_INTEREST: (
                "short_interest_pct_float",
                "short_interest_change_pct",
                "days_to_cover",
                "borrow_fee_bps",
                "utilization_pct",
            ),
        }

        for key in keys_by_impact.get(impact_type, ()):
            if key in raw and raw[key] is not None:
                metadata.setdefault(key, raw[key])
        return metadata

    @staticmethod
    def _build_alternative_headline(
        *,
        impact_type: NewsImpactType,
        symbols: list[str],
        metadata: dict[str, Any],
    ) -> str:
        symbol_text = ", ".join(symbols)
        direction = str(metadata.get("direction", "")).strip().lower()

        if impact_type == NewsImpactType.OPTIONS_FLOW:
            direction_text = direction if direction in {"bullish", "bearish"} else "notable"
            return f"{direction_text.title()} options flow detected in {symbol_text}"
        if impact_type == NewsImpactType.DARK_POOL:
            direction_text = direction if direction in {"buy", "sell", "bullish", "bearish"} else "notable"
            return f"{direction_text.title()} dark pool activity detected in {symbol_text}"
        if impact_type == NewsImpactType.SHORT_INTEREST:
            change = metadata.get("short_interest_change_pct")
            if change is not None:
                return f"Short interest changed {change}% for {symbol_text}"
            return f"Short interest update detected for {symbol_text}"
        return f"Alternative data event detected for {symbol_text}"

    def _score_alternative_data(
        self,
        raw: dict[str, Any],
        impact_type: NewsImpactType,
        metadata: dict[str, Any],
    ) -> dict[str, Any] | None:
        explicit_score = raw.get("sentiment_score")
        if explicit_score is not None:
            try:
                score = float(explicit_score)
            except (TypeError, ValueError):
                score = 0.0
            return self._build_sentiment_result(score=score, model="alternative_data")

        if impact_type == NewsImpactType.OPTIONS_FLOW:
            score = self._score_options_flow(metadata)
        elif impact_type == NewsImpactType.DARK_POOL:
            score = self._score_dark_pool(metadata)
        elif impact_type == NewsImpactType.SHORT_INTEREST:
            score = self._score_short_interest(metadata)
        else:
            return None
        return self._build_sentiment_result(score=score, model="alternative_data")

    @staticmethod
    def _build_sentiment_result(*, score: float, model: str) -> dict[str, Any]:
        clipped = max(-1.0, min(1.0, float(score)))
        if clipped > 0.05:
            label = "positive"
        elif clipped < -0.05:
            label = "negative"
        else:
            label = "neutral"
        return {
            "score": round(clipped, 4),
            "label": label,
            "confidence": round(min(max(abs(clipped), 0.35), 1.0), 4),
            "model": model,
        }

    @staticmethod
    def _score_options_flow(metadata: dict[str, Any]) -> float:
        direction = str(metadata.get("direction", "")).strip().lower()
        if direction in {"bullish", "call", "calls", "buy"}:
            return 0.7
        if direction in {"bearish", "put", "puts", "sell"}:
            return -0.7

        try:
            call_put_ratio = float(metadata.get("call_put_ratio"))
        except (TypeError, ValueError):
            call_put_ratio = None
        if call_put_ratio is not None and math.isfinite(call_put_ratio):
            if call_put_ratio > 1.0:
                return min((call_put_ratio - 1.0) * 0.4, 0.9)
            if call_put_ratio < 1.0:
                return -min((1.0 - call_put_ratio) * 0.4, 0.9)

        try:
            net_premium = float(metadata.get("net_premium"))
        except (TypeError, ValueError):
            net_premium = 0.0
        return max(-0.8, min(0.8, net_premium / 1_000_000.0))

    @staticmethod
    def _score_dark_pool(metadata: dict[str, Any]) -> float:
        direction = str(metadata.get("direction", "")).strip().lower()
        if direction in {"buy", "bullish", "accumulation"}:
            return 0.55
        if direction in {"sell", "bearish", "distribution"}:
            return -0.55

        try:
            price_vs_close_bps = float(metadata.get("price_vs_close_bps"))
        except (TypeError, ValueError):
            price_vs_close_bps = 0.0
        if price_vs_close_bps > 0:
            return min(price_vs_close_bps / 50.0, 0.75)
        if price_vs_close_bps < 0:
            return max(price_vs_close_bps / 50.0, -0.75)
        return 0.0

    @staticmethod
    def _score_short_interest(metadata: dict[str, Any]) -> float:
        try:
            change_pct = float(metadata.get("short_interest_change_pct"))
        except (TypeError, ValueError):
            change_pct = None
        if change_pct is not None and math.isfinite(change_pct):
            # Rising short interest is bearish; falling short interest is bullish.
            return max(-0.9, min(0.9, -change_pct / 20.0))

        try:
            borrow_fee_bps = float(metadata.get("borrow_fee_bps"))
        except (TypeError, ValueError):
            borrow_fee_bps = 0.0
        if borrow_fee_bps > 0:
            return max(-0.8, -borrow_fee_bps / 1000.0)
        return 0.0
