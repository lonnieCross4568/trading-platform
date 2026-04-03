"""Tests for core domain models — validators, computed properties, scaling tiers."""
from __future__ import annotations

import pytest
from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

from core.models.entities import (
    SCALING_TIERS,
    OrderBookLevel,
    Position,
    ScalingTierConfig,
    SentimentSignal,
    UnifiedOrderBook,
    UnifiedQuote,
)
from core.models.enums import DataProvider, OrderSide, ScalingTier


class TestUnifiedQuote:
    def test_spread_computed_correctly(self):
        q = UnifiedQuote(
            symbol="AAPL",
            exchange="NASDAQ",
            bid_price=Decimal("100.00"),
            ask_price=Decimal("100.10"),
            bid_size=Decimal("100"),
            ask_size=Decimal("200"),
            timestamp=datetime.now(timezone.utc),
            provider=DataProvider.ALPACA,
        )
        assert q.spread == Decimal("0.10")
        assert q.spread_bps == pytest.approx(Decimal("9.995"), abs=Decimal("0.01"))

    def test_zero_bid_price_skips_spread(self):
        q = UnifiedQuote(
            symbol="AAPL",
            exchange="NASDAQ",
            bid_price=Decimal("0"),
            ask_price=Decimal("100.00"),
            bid_size=Decimal("0"),
            ask_size=Decimal("100"),
            timestamp=datetime.now(timezone.utc),
            provider=DataProvider.ALPACA,
        )
        assert q.spread == Decimal("0")
        assert q.spread_bps == Decimal("0")

    def test_equal_bid_ask_zero_spread(self):
        q = UnifiedQuote(
            symbol="X",
            exchange="NYSE",
            bid_price=Decimal("50.00"),
            ask_price=Decimal("50.00"),
            bid_size=Decimal("100"),
            ask_size=Decimal("100"),
            timestamp=datetime.now(timezone.utc),
            provider=DataProvider.ALPACA,
        )
        assert q.spread == Decimal("0")


class TestUnifiedOrderBook:
    def test_computed_features_populated(self, sample_order_book):
        book = sample_order_book
        assert book.mid_price > Decimal("0")
        assert book.spread > Decimal("0")
        assert book.spread_bps > Decimal("0")
        assert book.bid_depth_5 > Decimal("0")
        assert book.ask_depth_5 > Decimal("0")
        # Bids: 200+300+150=650; Asks: 100+250+200=550 → OBI = (650-550)/(650+550)
        expected_obi = (650 - 550) / (650 + 550)
        assert abs(book.imbalance_ratio - expected_obi) < 0.001

    def test_empty_bids_skips_computation(self):
        book = UnifiedOrderBook(
            symbol="AAPL",
            exchange="NASDAQ",
            bids=[],
            asks=[OrderBookLevel(price=Decimal("100"), size=Decimal("100"))],
            timestamp=datetime.now(timezone.utc),
            provider=DataProvider.ALPACA,
        )
        assert book.mid_price == Decimal("0")
        assert book.imbalance_ratio == 0.0

    def test_empty_asks_skips_computation(self):
        book = UnifiedOrderBook(
            symbol="AAPL",
            exchange="NASDAQ",
            bids=[OrderBookLevel(price=Decimal("100"), size=Decimal("100"))],
            asks=[],
            timestamp=datetime.now(timezone.utc),
            provider=DataProvider.ALPACA,
        )
        assert book.mid_price == Decimal("0")

    def test_equal_bid_ask_depth_zero_obi(self):
        level = OrderBookLevel(price=Decimal("100"), size=Decimal("100"))
        book = UnifiedOrderBook(
            symbol="X",
            exchange="NYSE",
            bids=[level],
            asks=[OrderBookLevel(price=Decimal("100.01"), size=Decimal("100"))],
            timestamp=datetime.now(timezone.utc),
            provider=DataProvider.ALPACA,
        )
        assert book.imbalance_ratio == pytest.approx(0.0, abs=0.001)

    def test_depth_5_capped_at_5_levels(self):
        bids = [OrderBookLevel(price=Decimal(str(100 - i)), size=Decimal("10")) for i in range(8)]
        asks = [OrderBookLevel(price=Decimal(str(101 + i)), size=Decimal("10")) for i in range(8)]
        book = UnifiedOrderBook(
            symbol="X",
            exchange="NYSE",
            bids=bids,
            asks=asks,
            timestamp=datetime.now(timezone.utc),
            provider=DataProvider.ALPACA,
        )
        assert book.bid_depth_5 == Decimal("50")   # 5 × 10
        assert book.bid_depth_10 == Decimal("80")  # 8 × 10

    def test_weighted_mid_calculated(self, sample_order_book):
        assert sample_order_book.weighted_mid > Decimal("0")


class TestPosition:
    def _make_position(self):
        from core.models.entities import Position
        return Position(
            session_id=uuid4(),
            symbol="AAPL",
            side=OrderSide.BUY,
            quantity=Decimal("100"),
            avg_cost=Decimal("150.00"),
            current_price=Decimal("160.00"),
        )

    def test_market_value(self):
        pos = self._make_position()
        assert pos.market_value == Decimal("16000.00")

    def test_pnl_pct_positive(self):
        pos = self._make_position()
        assert abs(pos.pnl_pct - pytest.approx(6.667, abs=0.01)) < 0.01

    def test_pnl_pct_zero_avg_cost(self):
        from core.models.entities import Position
        pos = Position(
            session_id=uuid4(),
            symbol="X",
            side=OrderSide.BUY,
            quantity=Decimal("100"),
            avg_cost=Decimal("0"),
            current_price=Decimal("50"),
        )
        assert pos.pnl_pct == 0.0


class TestScalingTiers:
    def test_five_tiers_defined(self):
        assert len(SCALING_TIERS) == 5

    def test_micro_tier(self):
        tier = SCALING_TIERS[0]
        assert tier.tier == ScalingTier.MICRO
        assert tier.max_positions == 3

    def test_large_tier(self):
        tier = SCALING_TIERS[-1]
        assert tier.tier == ScalingTier.LARGE
        assert tier.max_positions == 40

    def test_tiers_cover_full_range(self):
        """Every equity value maps to exactly one tier."""
        from services.risk.engine import get_scaling_tier
        for equity in [100, 5000, 25000, 100000, 500000, 1000000]:
            tier = get_scaling_tier(Decimal(str(equity)))
            assert tier is not None
