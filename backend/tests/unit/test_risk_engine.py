"""Comprehensive tests for the risk engine — every check, every branch."""
from __future__ import annotations

import pytest
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock

from services.risk.engine import RiskEngine, get_scaling_tier
from core.models.entities import SCALING_TIERS
from core.models.enums import OrderSide, RiskEventType, ScalingTier
from core.models.events import SignalEvent


TS = datetime(2024, 3, 15, 14, 30, tzinfo=timezone.utc)


def _signal(side=OrderSide.BUY, qty=100, symbol="AAPL") -> SignalEvent:
    return SignalEvent(
        timestamp=TS, symbol=symbol,
        side=side, quantity=Decimal(str(qty)),
        strategy_id="test",
    )


def _market_data(**kwargs) -> dict:
    base = {
        "last_price": 100.0,
        "avg_daily_volume_20d": 1_000_000,
        "spread_bps": 5.0,
        "sector": "Technology",
    }
    base.update(kwargs)
    return base


def _portfolio(equity=10000, positions=None) -> MagicMock:
    p = MagicMock()
    p.equity = Decimal(str(equity))
    p.cash = Decimal(str(equity))
    p.open_positions = positions or {}
    p.get_symbol_exposure.return_value = Decimal("0")
    p.get_sector_exposure.return_value = Decimal("0")
    return p


def _tier():
    return SCALING_TIERS[0]  # MICRO tier


def _engine(config=None) -> RiskEngine:
    cfg = config or {
        "max_daily_loss_pct": 2.0,
        "max_open_positions": 3,
        "max_symbol_exposure_pct": 20.0,
        "max_sector_exposure_pct": 30.0,
        "max_order_volume_pct": 5.0,
        "max_spread_bps": 20.0,
        "min_notional": 1.0,
    }
    return RiskEngine(config=cfg, session_id="sess_test")


class TestKillSwitch:
    def test_kill_switch_blocks_all_signals(self):
        engine = _engine()
        engine.activate_kill_switch("test reason")
        result = engine.check_signal(_signal(), _portfolio(), _market_data(), {}, _tier())
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.KILL_SWITCH

    def test_kill_switch_blocks_on_second_check(self):
        engine = _engine()
        engine.activate_kill_switch("reason")
        # Even after kill, subsequent checks are blocked
        for _ in range(3):
            r = engine.check_signal(_signal(), _portfolio(), _market_data(), {}, _tier())
            assert not r.allowed

    def test_kill_switch_logs_event(self):
        engine = _engine()
        engine.activate_kill_switch("test")
        assert len(engine._risk_events) == 1
        assert engine._risk_events[0].event_type == RiskEventType.KILL_SWITCH


class TestDailyLossLimit:
    def test_sell_signal_bypasses_loss_check(self):
        engine = _engine()
        engine.update_daily_pnl(Decimal("-9999"), TS)  # Huge loss
        result = engine.check_signal(
            _signal(side=OrderSide.SELL), _portfolio(), _market_data(), {}, _tier()
        )
        assert result.allowed  # Sells are not blocked by daily loss

    def test_daily_loss_at_limit_blocks(self):
        engine = _engine()
        # max_daily_loss_pct = 2%, equity = 10000 → max loss = $200
        engine._daily_pnl = Decimal("-200")
        result = engine.check_signal(_signal(), _portfolio(equity=10000), _market_data(), {}, _tier())
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.DAILY_LOSS_LIMIT

    def test_daily_loss_at_80_pct_warns_but_allows(self):
        engine = _engine()
        # 80% of $200 limit = $160 loss
        engine._daily_pnl = Decimal("-160")
        result = engine.check_signal(_signal(), _portfolio(equity=10000), _market_data(), {}, _tier())
        assert result.allowed
        assert len(result.warnings) > 0

    def test_daily_loss_resets_on_new_day(self):
        from datetime import date
        engine = _engine()
        engine._daily_pnl = Decimal("-200")
        engine._daily_pnl_date = date(2024, 1, 1)
        # Update with a new day's timestamp
        engine.update_daily_pnl(Decimal("-10"), datetime(2024, 1, 2, tzinfo=timezone.utc))
        assert engine._daily_pnl == Decimal("-10")

    def test_daily_loss_accumulates_same_day(self):
        engine = _engine()
        engine.update_daily_pnl(Decimal("-50"), TS)
        engine.update_daily_pnl(Decimal("-30"), TS)
        assert engine._daily_pnl == Decimal("-80")


class TestMaxPositions:
    def test_already_in_symbol_not_blocked(self):
        engine = _engine()
        pos = MagicMock()
        portfolio = _portfolio(positions={"AAPL": pos})
        result = engine.check_signal(_signal(symbol="AAPL"), portfolio, _market_data(), {}, _tier())
        assert result.allowed  # already holding, not new position

    def test_new_symbol_at_max_positions_blocked(self):
        engine = _engine()
        portfolio = _portfolio(positions={"MSFT": MagicMock(), "NVDA": MagicMock(), "TSLA": MagicMock()})
        result = engine.check_signal(_signal(symbol="AAPL"), portfolio, _market_data(), {}, _tier())
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.MAX_POSITIONS

    def test_new_symbol_below_max_allowed(self):
        engine = _engine()
        portfolio = _portfolio(positions={"MSFT": MagicMock()})
        result = engine.check_signal(_signal(symbol="AAPL"), portfolio, _market_data(), {}, _tier())
        assert result.allowed

    def test_sell_signal_bypasses_position_count_check(self):
        engine = _engine()
        full_portfolio = _portfolio(positions={f"SYM{i}": MagicMock() for i in range(10)})
        result = engine.check_signal(
            _signal(side=OrderSide.SELL), full_portfolio, _market_data(), {}, _tier()
        )
        assert result.allowed


class TestSymbolExposure:
    def test_exposure_exceeded_blocks(self):
        engine = _engine()
        p = _portfolio(equity=10000)
        # max_symbol_exposure_pct=20%, equity=$10k → max $2000
        p.get_symbol_exposure.return_value = Decimal("2500")  # Already $2500
        result = engine.check_signal(_signal(qty=10), p, _market_data(last_price=100), {}, _tier())
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.SYMBOL_EXPOSURE

    def test_zero_equity_skips_exposure_check(self):
        engine = _engine()
        p = _portfolio(equity=0)
        result = engine.check_signal(_signal(), p, _market_data(), {}, _tier())
        assert result.allowed


class TestSectorExposure:
    def test_no_sector_in_market_data_passes(self):
        engine = _engine()
        md = _market_data()
        del md["sector"]
        result = engine.check_signal(_signal(), _portfolio(), md, {}, _tier())
        assert result.allowed

    def test_sector_exposure_exceeded_blocks(self):
        engine = _engine()
        p = _portfolio(equity=10000)
        p.get_sector_exposure.return_value = Decimal("3500")  # 35% > 30% limit
        result = engine.check_signal(_signal(qty=1), p, _market_data(last_price=100), {}, _tier())
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.SECTOR_EXPOSURE


class TestLiquidityFilter:
    def test_no_avg_volume_passes(self):
        engine = _engine()
        md = _market_data()
        del md["avg_daily_volume_20d"]
        result = engine.check_signal(_signal(), _portfolio(), md, {}, _tier())
        assert result.allowed

    def test_zero_avg_volume_passes(self):
        engine = _engine()
        result = engine.check_signal(
            _signal(), _portfolio(), _market_data(avg_daily_volume_20d=0), {}, _tier()
        )
        assert result.allowed

    def test_order_too_large_blocks(self):
        engine = _engine()
        # max_order_volume_pct=5%, volume=1000 → max order=50
        result = engine.check_signal(
            _signal(qty=100), _portfolio(), _market_data(avg_daily_volume_20d=1000), {}, _tier()
        )
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.LIQUIDITY_FILTER


class TestSpreadFilter:
    def test_no_spread_data_passes(self):
        engine = _engine()
        md = _market_data()
        del md["spread_bps"]
        result = engine.check_signal(_signal(), _portfolio(), md, {}, _tier())
        assert result.allowed

    def test_excessive_spread_blocks(self):
        engine = _engine()
        result = engine.check_signal(
            _signal(), _portfolio(), _market_data(spread_bps=25.0), {}, _tier()
        )
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.SPREAD_FILTER


class TestNewsFilter:
    def test_sell_bypasses_news_filter(self):
        engine = _engine({"entry_rules": {"news_filter": {"block_on_negative_sentiment_below": -0.3}}})
        result = engine.check_signal(
            _signal(side=OrderSide.SELL),
            _portfolio(),
            _market_data(),
            {"AAPL": -0.9},
            _tier(),
        )
        assert result.allowed

    def test_negative_sentiment_blocks_buy(self):
        engine = _engine({"entry_rules": {"news_filter": {"block_on_negative_sentiment_below": -0.5}}})
        result = engine.check_signal(
            _signal(), _portfolio(), _market_data(), {"AAPL": -0.7}, _tier()
        )
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.NEWS_EVENT_FILTER

    def test_neutral_sentiment_allows(self):
        engine = _engine({"entry_rules": {"news_filter": {"block_on_negative_sentiment_below": -0.5}}})
        result = engine.check_signal(
            _signal(), _portfolio(), _market_data(), {"AAPL": 0.1}, _tier()
        )
        assert result.allowed

    def test_no_sentiment_data_allows(self):
        engine = _engine({"entry_rules": {"news_filter": {"block_on_negative_sentiment_below": -0.5}}})
        result = engine.check_signal(_signal(), _portfolio(), _market_data(), {}, _tier())
        assert result.allowed  # 0.0 default > -0.5


class TestMinNotional:
    def test_below_min_notional_blocks(self):
        engine = _engine({"min_notional": 100.0})
        result = engine.check_signal(
            _signal(qty=1), _portfolio(), _market_data(last_price=0.01), {}, _tier()
        )
        assert not result.allowed

    def test_above_min_notional_allows(self):
        engine = _engine({"min_notional": 1.0})
        result = engine.check_signal(
            _signal(qty=100), _portfolio(), _market_data(last_price=100), {}, _tier()
        )
        assert result.allowed


class TestGetScalingTier:
    @pytest.mark.parametrize("equity,expected_tier", [
        (100, ScalingTier.MICRO),
        (5000, ScalingTier.SMALL),
        (25000, ScalingTier.MEDIUM),
        (100000, ScalingTier.GROWTH),
        (500000, ScalingTier.LARGE),
    ])
    def test_tier_selection(self, equity, expected_tier):
        tier = get_scaling_tier(Decimal(str(equity)))
        assert tier.tier == expected_tier

    def test_zero_equity_returns_micro(self):
        tier = get_scaling_tier(Decimal("0"))
        assert tier.tier == ScalingTier.MICRO


class TestAllChecksPassing:
    def test_all_checks_pass_returns_allowed(self):
        engine = _engine()
        result = engine.check_signal(
            _signal(), _portfolio(), _market_data(), {}, _tier()
        )
        assert result.allowed
        assert result.blocked_reason is None
