"""
Sentiment scorer — uses finBERT for financial text sentiment analysis.
Falls back to a keyword-based scorer if the model is unavailable (useful in dev).

finBERT is a BERT model fine-tuned on financial text.
Model: ProsusAI/finbert (available on HuggingFace, ~440MB download)
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class SentimentScorer:
    """
    Scores financial news text for sentiment.
    Returns a score in [-1.0, 1.0] and a label (positive/negative/neutral).
    """

    def __init__(self, use_finbert: bool = True) -> None:
        self._pipeline = None
        self._use_finbert = use_finbert
        if use_finbert:
            self._load_model()

    def _load_model(self) -> None:
        try:
            from transformers import pipeline
            self._pipeline = pipeline(
                "text-classification",
                model="ProsusAI/finbert",
                tokenizer="ProsusAI/finbert",
                device=-1,  # CPU — use device=0 for GPU
                top_k=None,
            )
            logger.info("finBERT sentiment model loaded successfully")
        except Exception as exc:
            logger.warning("finBERT unavailable (%s), falling back to keyword scorer", exc)
            self._pipeline = None

    async def score(self, headline: str, body: str = "") -> dict[str, Any]:
        """
        Score a news headline (and optionally body) for sentiment.
        Returns: {"score": float, "label": str, "confidence": float}
        """
        text = headline[:512]  # BERT max tokens

        if self._pipeline:
            return self._finbert_score(text)
        return self._keyword_score(text)

    def _finbert_score(self, text: str) -> dict[str, Any]:
        """Use finBERT to classify sentiment."""
        try:
            results = self._pipeline(text)[0]  # list of {label, score}
            scores = {r["label"].lower(): r["score"] for r in results}

            positive = scores.get("positive", 0)
            negative = scores.get("negative", 0)
            neutral = scores.get("neutral", 0)

            # Convert to [-1, 1] scale
            net_score = positive - negative

            if positive > negative and positive > neutral:
                label = "positive"
            elif negative > positive and negative > neutral:
                label = "negative"
            else:
                label = "neutral"

            return {
                "score": round(net_score, 4),
                "label": label,
                "confidence": max(positive, negative, neutral),
                "model": "finbert",
            }
        except Exception as exc:
            logger.warning("finBERT inference error: %s", exc)
            return self._keyword_score(text)

    def _keyword_score(self, text: str) -> dict[str, Any]:
        """
        Fallback keyword-based sentiment scoring.
        Simple but deterministic — good for testing and dev.
        """
        text_lower = text.lower()

        positive_words = [
            "beat", "beats", "exceeded", "record", "growth", "surge", "rally", "gain",
            "upgrade", "buy", "bullish", "profit", "strong", "positive", "above",
            "outperform", "better", "higher", "raised", "boost", "approval"
        ]
        negative_words = [
            "miss", "missed", "fell short", "decline", "drop", "loss", "cut",
            "downgrade", "sell", "bearish", "below", "weak", "concern", "risk",
            "lawsuit", "fine", "investigation", "recall", "warning", "lower", "reduced"
        ]

        pos_count = sum(1 for w in positive_words if w in text_lower)
        neg_count = sum(1 for w in negative_words if w in text_lower)

        if pos_count > neg_count:
            score = min(pos_count * 0.2, 1.0)
            label = "positive"
        elif neg_count > pos_count:
            score = -min(neg_count * 0.2, 1.0)
            label = "negative"
        else:
            score = 0.0
            label = "neutral"

        return {
            "score": round(score, 4),
            "label": label,
            "confidence": 0.5,  # keyword scorer is less confident
            "model": "keyword",
        }
