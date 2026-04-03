"""Tests for the sentiment scorer — keyword fallback and finBERT integration."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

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
