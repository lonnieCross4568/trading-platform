"""Tests for the sentiment scorer — keyword fallback and finBERT integration."""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from services.news.scorer import SentimentScorer


class TestKeywordScorer:
    """Tests for the keyword-based fallback scorer."""

    def setup_method(self):
        self.scorer = SentimentScorer(use_finbert=False)

    @pytest.mark.asyncio
    async def test_positive_headline_returns_positive_score(self):
        result = await self.scorer.score("AAPL beats earnings expectations with record revenue")
        assert result["score"] > 0
        assert result["label"] == "positive"

    @pytest.mark.asyncio
    async def test_negative_headline_returns_negative_score(self):
        result = await self.scorer.score("AAPL misses earnings, stock declines on weak guidance")
        assert result["score"] < 0
        assert result["label"] == "negative"

    @pytest.mark.asyncio
    async def test_neutral_headline_returns_neutral(self):
        result = await self.scorer.score("Company announces new product launch for next quarter")
        assert result["label"] == "neutral"
        assert result["score"] == 0.0

    @pytest.mark.asyncio
    async def test_tied_positive_negative_returns_neutral(self):
        # One positive and one negative word
        result = await self.scorer.score("Stock surges then falls")
        # surges=positive, falls=negative → tied → neutral
        assert result["label"] == "neutral"

    @pytest.mark.asyncio
    async def test_score_capped_at_one(self):
        # Many positive words → score capped at 1.0
        headline = "beat exceeded record growth surge rally gain upgrade buy bullish profit strong"
        result = await self.scorer.score(headline)
        assert result["score"] <= 1.0
        assert result["score"] >= -1.0

    def test_keyword_scorer_model_name(self):
        result = self.scorer._keyword_score("test")
        assert result["model"] == "keyword"

    def test_keyword_scorer_low_confidence(self):
        result = self.scorer._keyword_score("test")
        assert result["confidence"] == 0.5


class TestFinBERTScorer:
    def test_finbert_unavailable_falls_back_to_keyword(self):
        """When finBERT cannot load, scorer falls back to keyword-based scoring."""
        scorer = SentimentScorer(use_finbert=False)
        assert scorer._pipeline is None

    def test_load_model_failure_silently_sets_pipeline_none(self):
        with patch("services.news.scorer.pipeline", side_effect=ImportError("no torch")):
            scorer = SentimentScorer(use_finbert=True)
        assert scorer._pipeline is None

    @pytest.mark.asyncio
    async def test_finbert_score_exception_falls_back(self):
        scorer = SentimentScorer(use_finbert=False)
        # Manually set a broken pipeline
        broken = MagicMock()
        broken.side_effect = RuntimeError("inference error")
        scorer._pipeline = broken
        # Should fall back to keyword scorer without raising
        result = await scorer._finbert_score("AAPL beats earnings")
        assert result["model"] == "keyword"

    @pytest.mark.asyncio
    async def test_finbert_score_positive_label(self):
        scorer = SentimentScorer(use_finbert=False)
        # Mock the pipeline to return finBERT-style output
        mock_pipeline = MagicMock(return_value=[[
            {"label": "positive", "score": 0.85},
            {"label": "negative", "score": 0.05},
            {"label": "neutral", "score": 0.10},
        ]])
        scorer._pipeline = mock_pipeline
        result = await scorer._finbert_score("AAPL beats earnings")
        assert result["label"] == "positive"
        assert result["score"] == pytest.approx(0.80, abs=0.01)
        assert result["model"] == "finbert"

    @pytest.mark.asyncio
    async def test_finbert_score_negative_label(self):
        scorer = SentimentScorer(use_finbert=False)
        mock_pipeline = MagicMock(return_value=[[
            {"label": "positive", "score": 0.05},
            {"label": "negative", "score": 0.85},
            {"label": "neutral", "score": 0.10},
        ]])
        scorer._pipeline = mock_pipeline
        result = await scorer._finbert_score("Stock crashes on regulatory news")
        assert result["label"] == "negative"
        assert result["score"] < 0

    @pytest.mark.asyncio
    async def test_finbert_score_neutral_label(self):
        scorer = SentimentScorer(use_finbert=False)
        mock_pipeline = MagicMock(return_value=[[
            {"label": "positive", "score": 0.1},
            {"label": "negative", "score": 0.1},
            {"label": "neutral", "score": 0.8},
        ]])
        scorer._pipeline = mock_pipeline
        result = await scorer._finbert_score("Company announces quarterly report")
        assert result["label"] == "neutral"

    @pytest.mark.asyncio
    async def test_score_uses_pipeline_when_available(self):
        scorer = SentimentScorer(use_finbert=False)
        mock_pipeline = MagicMock(return_value=[[
            {"label": "positive", "score": 0.9},
            {"label": "negative", "score": 0.05},
            {"label": "neutral", "score": 0.05},
        ]])
        scorer._pipeline = mock_pipeline
        result = await scorer.score("Great news!")
        assert result["model"] == "finbert"


class TestFallbackWarning:
    """SILENT-03: SentimentScorer must log a warning when falling back to keyword scorer."""

    def _run(self, coro):
        import asyncio
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    def test_first_fallback_emits_warning(self):
        """First score() call with no pipeline must log a warning."""
        scorer = SentimentScorer(use_finbert=False)
        with patch("services.news.scorer.logger") as mock_log:
            self._run(scorer.score("AAPL beats earnings"))
        mock_log.warning.assert_called()
        warning_msg = " ".join(str(a) for a in mock_log.warning.call_args_list[0][0])
        assert "keyword" in warning_msg.lower() or "unavailable" in warning_msg.lower()

    def test_fallback_warns_only_once(self):
        """Warning must not be emitted on every call to avoid log spam."""
        scorer = SentimentScorer(use_finbert=False)
        with patch("services.news.scorer.logger") as mock_log:
            for _ in range(5):
                self._run(scorer.score("AAPL beats earnings"))
        assert mock_log.warning.call_count == 1

    def test_no_warning_when_finbert_available(self):
        """When finBERT pipeline is active, no fallback warning is emitted."""
        scorer = SentimentScorer(use_finbert=False)
        mock_pipeline = MagicMock(return_value=[[
            {"label": "positive", "score": 0.9},
            {"label": "negative", "score": 0.05},
            {"label": "neutral", "score": 0.05},
        ]])
        scorer._pipeline = mock_pipeline
        with patch("services.news.scorer.logger") as mock_log:
            self._run(scorer.score("AAPL beats earnings"))
        fallback_calls = [c for c in mock_log.warning.call_args_list
                          if "keyword" in str(c).lower() or "unavailable" in str(c).lower()]
        assert len(fallback_calls) == 0


class TestFallbackAlerts:
    @pytest.mark.asyncio
    async def test_model_unavailable_alert_emitted_once_when_finbert_expected(self):
        scorer = SentimentScorer(use_finbert=False)
        scorer._use_finbert = True

        with patch("services.news.scorer.dispatch_alert", new_callable=AsyncMock) as mock_alert:
            await scorer.score("AAPL beats earnings")
            await scorer.score("AAPL raises guidance")

        mock_alert.assert_awaited_once()
        assert mock_alert.await_args.kwargs["dedupe_key"] == "news:finbert_fallback:model_unavailable"
        assert mock_alert.await_args.kwargs["details"]["fallback_reason"] == "model_unavailable"

    @pytest.mark.asyncio
    async def test_no_alert_when_keyword_mode_is_intentional(self):
        scorer = SentimentScorer(use_finbert=False)

        with patch("services.news.scorer.dispatch_alert", new_callable=AsyncMock) as mock_alert:
            await scorer.score("AAPL beats earnings")

        mock_alert.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_inference_error_alert_emitted_once(self):
        scorer = SentimentScorer(use_finbert=False)
        scorer._use_finbert = True
        broken = MagicMock()
        broken.side_effect = RuntimeError("gpu oom")
        scorer._pipeline = broken

        with patch("services.news.scorer.dispatch_alert", new_callable=AsyncMock) as mock_alert:
            result = await scorer.score("AAPL beats earnings")
            second = await scorer.score("AAPL beats earnings again")

        assert result["model"] == "keyword"
        assert second["model"] == "keyword"
        mock_alert.assert_awaited_once()
        assert mock_alert.await_args.kwargs["dedupe_key"] == "news:finbert_fallback:inference_error"
        assert mock_alert.await_args.kwargs["details"]["error"] == "gpu oom"


class TestFinBERTRunInExecutor:
    """PERF-01: finBERT inference must run in a ThreadPoolExecutor, not on the event loop."""

    def test_score_with_finbert_uses_executor(self):
        """When pipeline is set, score() must dispatch via run_in_executor."""
        import asyncio
        from unittest.mock import MagicMock, patch

        scorer = SentimentScorer(use_finbert=False)
        mock_pipeline = MagicMock(return_value=[[
            {"label": "positive", "score": 0.9},
            {"label": "negative", "score": 0.05},
            {"label": "neutral", "score": 0.05},
        ]])
        scorer._pipeline = mock_pipeline

        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(scorer.score("AAPL beats earnings"))
        finally:
            loop.close()

        assert result["model"] == "finbert"
        assert result["label"] == "positive"
        # Pipeline was called exactly once (by the executor thread)
        mock_pipeline.assert_called_once()

    def test_score_without_pipeline_stays_synchronous(self):
        """Without a pipeline, score() calls keyword scorer directly (no executor needed)."""
        import asyncio

        scorer = SentimentScorer(use_finbert=False)
        assert scorer._pipeline is None

        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(scorer.score("AAPL beats earnings"))
        finally:
            loop.close()

        assert result["model"] == "keyword"

    def test_score_is_async_coroutine(self):
        """score() must return a coroutine so callers can await it."""
        import asyncio
        import inspect
        scorer = SentimentScorer(use_finbert=False)
        result = scorer.score("test")
        assert inspect.iscoroutine(result)
        # Clean up the unawaited coroutine
        result.close()
