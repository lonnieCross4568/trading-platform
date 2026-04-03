"""
Sentiment signal builder — maintains rolling EMA sentiment scores per symbol.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from core.models.entities import NewsItem, SentimentSignal


class SentimentSignalBuilder:
    """Maintains per-symbol rolling sentiment signals using exponential decay."""

    _EMA_ALPHA = 0.3          # EMA smoothing factor
    _DECAY_LAMBDA = 0.1       # Recency decay: score × exp(-λ × age_hours)

    def __init__(self) -> None:
        self._signals: dict[str, SentimentSignal] = {}
        self._history: dict[str, list[tuple[datetime, float]]] = {}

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

        # Track history for windowed scoring
        history = self._history.setdefault(symbol, [])
        history.append((now, decayed))
        # Keep only last 24h
        cutoff = now.timestamp() - 86400
        self._history[symbol] = [(t, s) for t, s in history if t.timestamp() > cutoff]

        return signal

    def get_signal(self, symbol: str) -> SentimentSignal | None:
        return self._signals.get(symbol)

    def get_rolling_score(self, symbol: str) -> float:
        sig = self._signals.get(symbol)
        return sig.rolling_score if sig else 0.0
