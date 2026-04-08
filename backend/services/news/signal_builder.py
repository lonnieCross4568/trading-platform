"""
Sentiment signal builder — maintains rolling EMA sentiment scores per symbol.
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

from core.models.entities import NewsItem, SentimentSignal
from core.models.enums import NewsImpactType


class SentimentSignalBuilder:
    """Maintains per-symbol rolling sentiment signals using exponential decay."""

    _EMA_ALPHA = 0.3          # EMA smoothing factor
    _DECAY_LAMBDA = 0.1       # Recency decay: score × exp(-λ × age_hours)

    def __init__(self) -> None:
        self._signals: dict[str, SentimentSignal] = {}
        self._history: dict[str, list[tuple[datetime, float, NewsImpactType]]] = {}

    async def update(self, symbol: str, news_item: NewsItem) -> SentimentSignal:
        """Apply a new news item to the rolling sentiment signal for a symbol."""
        now = datetime.now(timezone.utc)
        age_hours = (now - news_item.published_at.replace(tzinfo=timezone.utc)
                     if news_item.published_at.tzinfo is None
                     else now - news_item.published_at).total_seconds() / 3600

        decayed = news_item.sentiment_score * math.exp(-self._DECAY_LAMBDA * age_hours)

        # EMA update
        current = self._signals.get(symbol)
        if current is None:
            rolling = decayed
        else:
            rolling = self._EMA_ALPHA * decayed + (1 - self._EMA_ALPHA) * current.rolling_score

        signal = SentimentSignal(
            symbol=symbol,
            rolling_score=round(rolling, 4),
            updated_at=now,
        )
        self._signals[symbol] = signal

        # Track history for windowed scoring — store published_at so old news is trimmed
        pub_time = news_item.published_at
        if pub_time.tzinfo is None:
            pub_time = pub_time.replace(tzinfo=timezone.utc)
        history = self._history.setdefault(symbol, [])
        history.append((pub_time, decayed, news_item.impact_type))
        # Keep only last 24h
        cutoff = now - timedelta(seconds=86400)
        self._history[symbol] = [(t, s, impact) for t, s, impact in history if t > cutoff]
        trimmed_history = self._history[symbol]

        score_1h, count_1h = self._window_metrics(trimmed_history, now - timedelta(hours=1))
        score_4h, _ = self._window_metrics(trimmed_history, now - timedelta(hours=4))
        score_24h, count_24h = self._window_metrics(trimmed_history, cutoff)
        dominant_impact_type = self._dominant_impact_type(trimmed_history)

        signal = SentimentSignal(
            symbol=symbol,
            rolling_score=round(rolling, 4),
            score_1h=round(score_1h, 4),
            score_4h=round(score_4h, 4),
            score_24h=round(score_24h, 4),
            news_count_1h=count_1h,
            news_count_24h=count_24h,
            dominant_impact_type=dominant_impact_type,
            updated_at=now,
        )
        self._signals[symbol] = signal

        return signal

    @staticmethod
    def _window_metrics(
        history: list[tuple[datetime, float, NewsImpactType]],
        cutoff: datetime,
    ) -> tuple[float, int]:
        scores = [score for ts, score, _ in history if ts > cutoff]
        return sum(scores), len(scores)

    @staticmethod
    def _dominant_impact_type(
        history: list[tuple[datetime, float, NewsImpactType]],
    ) -> NewsImpactType:
        if not history:
            return NewsImpactType.GENERAL

        impact_weights: dict[NewsImpactType, float] = defaultdict(float)
        impact_counts: dict[NewsImpactType, int] = defaultdict(int)
        for _, score, impact in history:
            impact_counts[impact] += 1
            impact_weights[impact] += abs(score)

        return max(
            impact_counts,
            key=lambda impact: (impact_counts[impact], impact_weights[impact], impact.value),
        )

    def get_signal(self, symbol: str) -> SentimentSignal | None:
        return self._signals.get(symbol)

    def get_rolling_score(self, symbol: str) -> float:
        sig = self._signals.get(symbol)
        return sig.rolling_score if sig else 0.0
