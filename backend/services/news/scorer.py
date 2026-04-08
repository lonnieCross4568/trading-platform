"""
Sentiment scorer — uses finBERT for financial text sentiment analysis.
Falls back to a keyword-based scorer if the model is unavailable (useful in dev).

finBERT is a BERT model fine-tuned on financial text.
Model: ProsusAI/finbert (available on HuggingFace, ~440MB download)
"""
from __future__ import annotations

import logging
from typing import Any

from core.alerts import dispatch_alert

logger = logging.getLogger(__name__)

try:
    from transformers import pipeline
except ImportError:
    pipeline = None  # type: ignore


class SentimentScorer:
    """
    Scores financial news text for sentiment.
    Returns a score in [-1.0, 1.0] and a label (positive/negative/neutral).
    """

    def __init__(self, use_finbert: bool = True) -> None:
        self._pipeline = None
        self._use_finbert = use_finbert
        self._fallback_warned: bool = False
        self._alerted_fallback_reasons: set[str] = set()
        if use_finbert:
            self._load_model()

    def _load_model(self) -> None:
        try:
            if pipeline is None:
                raise ImportError("transformers not installed")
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

        finBERT inference is CPU-bound and must not run on the event loop —
        it blocks FastAPI for the entire duration of the forward pass (~50-200ms
        per headline on CPU, longer on the first call due to BERT warmup).
        run_in_executor offloads it to the default ThreadPoolExecutor so the
        event loop stays responsive while inference runs in a worker thread.
        """
        import asyncio
        text = headline[:512]  # BERT max tokens

        if self._pipeline:
            return await self._finbert_score(text)
        if not self._fallback_warned:
            logger.warning(
                "finBERT model unavailable — all sentiment analysis is using the "
                "keyword scorer. Signal quality may be degraded. "
                "Check that transformers and ProsusAI/finbert are installed."
            )
            self._fallback_warned = True
        await self._emit_fallback_alert(
            reason="model_unavailable",
            details={
                "mode": "keyword",
                "use_finbert": self._use_finbert,
            },
        )
        return self._keyword_score(text)

    async def _finbert_score(self, text: str) -> dict[str, Any]:
        """Use finBERT to classify sentiment."""
        import asyncio
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, self._finbert_score_sync, text)
        fallback_reason = result.pop("_fallback_reason", None)
        fallback_error = result.pop("_fallback_error", None)
        if fallback_reason is not None:
            await self._emit_fallback_alert(
                reason=str(fallback_reason),
                details={
                    "mode": "keyword",
                    "error": fallback_error,
                },
            )
        return result

    async def _emit_fallback_alert(
        self,
        *,
        reason: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        if not self._use_finbert or reason in self._alerted_fallback_reasons:
            return

        self._alerted_fallback_reasons.add(reason)
        try:
            await dispatch_alert(
                title="finBERT fallback active",
                message=(
                    "News sentiment scoring fell back to the keyword scorer because "
                    f"finBERT is {reason.replace('_', ' ')}."
                ),
                severity="warning",
                service="news",
                details={
                    "fallback_reason": reason,
                    **(details or {}),
                },
                dedupe_key=f"news:finbert_fallback:{reason}",
            )
        except Exception as exc:
            logger.warning("Failed to dispatch finBERT fallback alert: %s", exc)

    def _finbert_score_sync(self, text: str) -> dict[str, Any]:
        """Synchronous finBERT inference — runs in a ThreadPoolExecutor."""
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
            logger.warning("finBERT inference error, falling back to keyword scorer: %s", exc)
            result = self._keyword_score(text)
            result["_fallback_reason"] = "inference_error"
            result["_fallback_error"] = str(exc)
            return result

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
            "lawsuit", "fine", "investigation", "recall", "warning", "lower", "reduced",
            "falls",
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
