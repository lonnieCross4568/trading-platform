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


def _signal(side=OrderSide.BUY, qty=100, symbol="AAPL", signal_context=None) -> SignalEvent:
    return SignalEvent(
        timestamp=TS, symbol=symbol,
        side=side, quantity=Decimal(str(qty)),
        strategy_id="test",
        signal_context=signal_context or {},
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
    return RiskEngine(config=cfg, session_id="00000000-0000-0000-0000-000000000001")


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
    def test_long_close_sell_bypasses_loss_check(self):
        """Closing an existing long position is always allowed even at daily loss limit."""
        engine = _permissive_engine({"max_daily_loss_pct": 2.0})
        engine._daily_pnl = Decimal("-9999")  # Huge loss — at any normal limit
        pos = MagicMock()
        pos.quantity = 100  # long position → this SELL is a close, not a short entry
        portfolio = _portfolio(equity=10000, positions={"AAPL": pos})
        result = engine.check_signal(
            _signal(side=OrderSide.SELL, qty=1), portfolio, _market_data(last_price=1), {}, _tier()
        )
        assert result.allowed  # Long close bypasses daily loss limit

    def test_daily_loss_at_limit_blocks(self):
        # max_daily_loss_pct = 2%, equity = 10000 → max loss = $200
        # Use permissive config so only the daily loss check can block
        engine = _permissive_engine({"max_daily_loss_pct": 2.0})
        engine._daily_pnl = Decimal("-200")
        result = engine.check_signal(
            _signal(qty=1), _portfolio(equity=10000), _market_data(last_price=1), {}, _tier()
        )
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.DAILY_LOSS_LIMIT

    def test_daily_loss_at_80_pct_warns_but_allows(self):
        # 80% of $200 limit = $160 loss
        engine = _permissive_engine({"max_daily_loss_pct": 2.0})
        engine._daily_pnl = Decimal("-160")
        result = engine.check_signal(
            _signal(qty=1), _portfolio(equity=10000), _market_data(last_price=1), {}, _tier()
        )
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

    def test_short_cover_buy_bypasses_daily_loss_limit(self):
        engine = _permissive_engine({"max_daily_loss_pct": 2.0})
        engine._daily_pnl = Decimal("-9999")
        pos = MagicMock()
        pos.quantity = 100
        pos.is_short = True
        portfolio = _portfolio(equity=10000, positions={"AAPL": pos})
        result = engine.check_signal(
            _signal(side=OrderSide.BUY, qty=10), portfolio, _market_data(last_price=1), {}, _tier()
        )
        assert result.allowed


class TestShortEntryDailyLossLimit:
    """RISK-05: short SELL entry orders must respect the daily loss limit."""

    def test_short_entry_blocked_at_daily_loss_limit(self):
        """Opening a new short when daily loss limit is reached must be blocked."""
        # Use permissive limits except for the loss cap, and no existing position
        engine = _permissive_engine({"max_daily_loss_pct": 2.0})
        engine._daily_pnl = Decimal("-200")  # equity=$10k, 2% = $200 → at limit
        portfolio = _portfolio(equity=10000)
        portfolio.open_positions = {}  # no existing position → SELL is a short entry
        result = engine.check_signal(
            _signal(side=OrderSide.SELL, qty=1), portfolio, _market_data(last_price=1), {}, _tier()
        )
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.DAILY_LOSS_LIMIT

    def test_adding_to_short_blocked_at_daily_loss_limit(self):
        """Adding to an existing short position at daily loss limit must be blocked."""
        engine = _permissive_engine({"max_daily_loss_pct": 2.0})
        engine._daily_pnl = Decimal("-200")
        pos = MagicMock()
        pos.quantity = -50  # existing short position (negative)
        portfolio = _portfolio(equity=10000, positions={"AAPL": pos})
        result = engine.check_signal(
            _signal(side=OrderSide.SELL, qty=1), portfolio, _market_data(last_price=1), {}, _tier()
        )
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.DAILY_LOSS_LIMIT

    def test_long_close_bypasses_daily_loss_limit(self):
        """Closing a long position must always be allowed even at daily loss limit."""
        engine = _permissive_engine({"max_daily_loss_pct": 2.0})
        engine._daily_pnl = Decimal("-200")
        pos = MagicMock()
        pos.quantity = 100  # long position → this is a close, not a short entry
        portfolio = _portfolio(equity=10000, positions={"AAPL": pos})
        result = engine.check_signal(
            _signal(side=OrderSide.SELL, qty=10), portfolio, _market_data(last_price=1), {}, _tier()
        )
        assert result.allowed

    def test_short_entry_allowed_below_loss_limit(self):
        """Short entry is allowed when daily loss is below limit."""
        engine = _permissive_engine({"max_daily_loss_pct": 2.0})
        engine._daily_pnl = Decimal("-50")  # $50 loss, limit=$200
        portfolio = _portfolio(equity=10000)
        portfolio.open_positions = {}
        result = engine.check_signal(
            _signal(side=OrderSide.SELL, qty=1), portfolio, _market_data(last_price=1), {}, _tier()
        )
        assert result.allowed


class TestMaxPositions:
    def test_already_in_symbol_not_blocked(self):
        engine = _permissive_engine({"max_open_positions": 3})
        pos = MagicMock()
        portfolio = _portfolio(positions={"AAPL": pos})
        result = engine.check_signal(_signal(symbol="AAPL"), portfolio, _market_data(), {}, _tier())
        assert result.allowed  # already holding, not new position

    def test_new_symbol_at_max_positions_blocked(self):
        engine = _engine()
        portfolio = _portfolio(positions={"MSFT": MagicMock(), "NVDA": MagicMock(), "TSLA": MagicMock()})
        result = engine.check_signal(_signal(qty=1, symbol="AAPL"), portfolio, _market_data(last_price=1), {}, _tier())
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.MAX_POSITIONS

    def test_new_symbol_below_max_allowed(self):
        engine = _permissive_engine({"max_open_positions": 3})
        portfolio = _portfolio(positions={"MSFT": MagicMock()})
        result = engine.check_signal(_signal(symbol="AAPL"), portfolio, _market_data(), {}, _tier())
        assert result.allowed

    def test_long_exit_bypasses_position_count_check(self):
        engine = _permissive_engine({"max_open_positions": 3})
        full_portfolio = _portfolio(positions={f"SYM{i}": MagicMock() for i in range(10)})
        pos = MagicMock()
        pos.quantity = 100
        full_portfolio.open_positions["AAPL"] = pos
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
        engine = _permissive_engine({"max_sector_exposure_pct": 30.0})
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
        engine = _permissive_engine({"max_order_volume_pct": 5.0})
        md = _market_data()
        del md["avg_daily_volume_20d"]
        result = engine.check_signal(_signal(), _portfolio(), md, {}, _tier())
        assert result.allowed

    def test_zero_avg_volume_passes(self):
        engine = _permissive_engine({"max_order_volume_pct": 5.0})
        result = engine.check_signal(
            _signal(), _portfolio(), _market_data(avg_daily_volume_20d=0), {}, _tier()
        )
        assert result.allowed

    def test_order_too_large_blocks(self):
        engine = _permissive_engine({"max_order_volume_pct": 5.0})
        # max_order_volume_pct=5%, volume=1000 → max order=50
        result = engine.check_signal(
            _signal(qty=100), _portfolio(), _market_data(avg_daily_volume_20d=1000), {}, _tier()
        )
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.LIQUIDITY_FILTER


class TestSpreadFilter:
    def test_no_spread_data_passes(self):
        engine = _permissive_engine({"max_spread_bps": 20.0})
        md = _market_data()
        del md["spread_bps"]
        result = engine.check_signal(_signal(), _portfolio(), md, {}, _tier())
        assert result.allowed

    def test_excessive_spread_blocks(self):
        engine = _permissive_engine({"max_spread_bps": 20.0})
        result = engine.check_signal(
            _signal(), _portfolio(), _market_data(spread_bps=25.0), {}, _tier()
        )
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.SPREAD_FILTER


class TestNewsFilter:
    def test_sell_bypasses_news_filter(self):
        engine = _permissive_engine({"entry_rules": {"news_filter": {"block_on_negative_sentiment_below": -0.3}}})
        result = engine.check_signal(
            _signal(side=OrderSide.SELL),
            _portfolio(),
            _market_data(),
            {"AAPL": -0.9},
            _tier(),
        )
        assert result.allowed

    def test_negative_sentiment_blocks_buy(self):
        engine = _permissive_engine({"entry_rules": {"news_filter": {"block_on_negative_sentiment_below": -0.5}}})
        result = engine.check_signal(
            _signal(), _portfolio(), _market_data(), {"AAPL": -0.7}, _tier()
        )
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.NEWS_EVENT_FILTER

    def test_neutral_sentiment_allows(self):
        engine = _permissive_engine({"entry_rules": {"news_filter": {"block_on_negative_sentiment_below": -0.5}}})
        result = engine.check_signal(
            _signal(), _portfolio(), _market_data(), {"AAPL": 0.1}, _tier()
        )
        assert result.allowed

    def test_no_sentiment_data_allows(self):
        engine = _permissive_engine({"entry_rules": {"news_filter": {"block_on_negative_sentiment_below": -0.5}}})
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
        engine = _permissive_engine({"min_notional": 1.0})
        result = engine.check_signal(
            _signal(qty=100), _portfolio(), _market_data(last_price=100), {}, _tier()
        )
        assert result.allowed


class TestExitSignalsBypassEntryChecks:
    def test_long_exit_bypasses_exposure_spread_and_notional_checks(self):
        engine = _engine({
            "max_symbol_exposure_pct": 0.1,
            "max_sector_exposure_pct": 0.1,
            "max_spread_bps": 0.1,
            "min_notional": 100000.0,
        })
        pos = MagicMock()
        pos.quantity = 100
        pos.is_short = False
        portfolio = _portfolio(equity=10000, positions={"AAPL": pos})
        portfolio.get_symbol_exposure.return_value = Decimal("20000")
        portfolio.get_sector_exposure.return_value = Decimal("20000")
        result = engine.check_signal(
            _signal(side=OrderSide.SELL, qty=100),
            portfolio,
            _market_data(last_price=0.01, spread_bps=1000.0),
            {},
            _tier(),
        )
        assert result.allowed


class TestCorrelatedExposure:
    def test_blocks_when_average_pairwise_correlation_too_high(self):
        engine = _permissive_engine({
            "max_avg_pairwise_correlation": 0.6,
            "min_effective_positions": 2.5,
        })
        portfolio = _portfolio(
            equity=20000,
            positions={"AAPL": MagicMock(), "MSFT": MagicMock()},
        )
        portfolio.get_symbol_exposure.side_effect = lambda symbol: {
            "AAPL": Decimal("5000"),
            "MSFT": Decimal("5000"),
        }.get(symbol, Decimal("0"))
        result = engine.check_signal(
            _signal(symbol="NVDA", qty=50),
            portfolio,
            _market_data(
                last_price=100,
                pairwise_correlations={
                    "AAPL|MSFT": 0.7,
                    "AAPL|NVDA": 0.8,
                    "MSFT|NVDA": 0.75,
                },
            ),
            {},
            _tier(),
        )
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.CORRELATED_EXPOSURE

    def test_blocks_when_effective_position_count_too_low(self):
        engine = _permissive_engine({
            "max_avg_pairwise_correlation": 0.95,
            "min_effective_positions": 2.5,
        })
        portfolio = _portfolio(
            equity=10000,
            positions={"AAPL": MagicMock(), "MSFT": MagicMock()},
        )
        portfolio.get_symbol_exposure.side_effect = lambda symbol: {
            "AAPL": Decimal("8000"),
            "MSFT": Decimal("1000"),
        }.get(symbol, Decimal("0"))
        result = engine.check_signal(
            _signal(symbol="NVDA", qty=10),
            portfolio,
            _market_data(
                last_price=100,
                pairwise_correlations={
                    "AAPL|MSFT": 0.2,
                    "AAPL|NVDA": 0.1,
                    "MSFT|NVDA": 0.15,
                },
            ),
            {},
            _tier(),
        )
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.CORRELATED_EXPOSURE

    def test_missing_correlation_data_warns_but_allows(self):
        engine = _permissive_engine({
            "max_avg_pairwise_correlation": 0.6,
            "min_effective_positions": 2.5,
        })
        portfolio = _portfolio(
            equity=20000,
            positions={"AAPL": MagicMock()},
        )
        portfolio.get_symbol_exposure.side_effect = lambda symbol: {
            "AAPL": Decimal("5000"),
        }.get(symbol, Decimal("0"))
        result = engine.check_signal(
            _signal(symbol="MSFT", qty=20),
            portfolio,
            _market_data(last_price=100),
            {},
            _tier(),
        )
        assert result.allowed
        assert any("Correlation guard skipped" in warning for warning in result.warnings)

    def test_short_cover_bypasses_entry_checks(self):
        engine = _engine({
            "max_spread_bps": 0.1,
            "min_notional": 100000.0,
        })
        pos = MagicMock()
        pos.quantity = 50
        pos.is_short = True
        portfolio = _portfolio(equity=10000, positions={"AAPL": pos})
        result = engine.check_signal(
            _signal(side=OrderSide.BUY, qty=50),
            portfolio,
            _market_data(last_price=0.01, spread_bps=1000.0),
            {"AAPL": -0.99},
            _tier(),
        )
        assert result.allowed


class TestPortfolioVarLimit:
    def test_blocks_when_projected_var_exceeds_cap(self):
        engine = _permissive_engine({
            "max_portfolio_var_95_pct": 2.0,
            "min_var_observations": 20,
        })
        history = ([-0.05] * 13) + ([0.001] * 239)
        result = engine.check_signal(
            _signal(qty=100),
            _portfolio(equity=10000),
            _market_data(last_price=100, return_history_by_symbol={"AAPL": history}),
            {},
            _tier(),
        )
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.PORTFOLIO_VAR_LIMIT

    def test_missing_return_history_warns_but_allows(self):
        engine = _permissive_engine({
            "max_portfolio_var_95_pct": 2.0,
            "min_var_observations": 20,
        })
        result = engine.check_signal(
            _signal(qty=10),
            _portfolio(equity=10000),
            _market_data(last_price=100),
            {},
            _tier(),
        )
        assert result.allowed
        assert any("VaR guard skipped" in warning for warning in result.warnings)

    def test_signed_exposure_allows_hedged_short_entry(self):
        engine = _permissive_engine({
            "max_portfolio_var_95_pct": 0.5,
            "min_var_observations": 20,
        })
        position = MagicMock()
        position.quantity = 100
        position.avg_cost = Decimal("100")
        position.is_short = False
        portfolio = _portfolio(equity=10000, positions={"AAPL": position})
        portfolio.last_prices = {"AAPL": Decimal("100")}
        shared_history = ([-0.05] * 13) + ([0.001] * 239)

        result = engine.check_signal(
            _signal(side=OrderSide.SELL, symbol="MSFT", qty=100),
            portfolio,
            _market_data(
                last_price=100,
                return_history_by_symbol={
                    "AAPL": shared_history,
                    "MSFT": shared_history,
                },
            ),
            {},
            _tier(),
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
        engine = _permissive_engine()
        result = engine.check_signal(
            _signal(), _portfolio(), _market_data(), {}, _tier()
        )
        assert result.allowed
        assert result.blocked_reason is None


def _permissive_engine(extra: dict | None = None) -> RiskEngine:
    """Engine with all blocking checks disabled — only compute_max_allowed_quantity applies."""
    cfg = {
        "max_daily_loss_pct": 100.0,
        "max_risk_per_trade_pct": 100.0,
        "max_open_positions": 999,
        "max_symbol_exposure_pct": 1000.0,
        "max_sector_exposure_pct": 1000.0,
        "max_order_volume_pct": 100.0,
        "max_spread_bps": 9999.0,
        "min_notional": 0.0,
    }
    if extra:
        cfg.update(extra)
    return RiskEngine(config=cfg, session_id="00000000-0000-0000-0000-000000000002")


class TestComputeMaxAllowedQuantity:
    """RISK-02: _compute_max_allowed_quantity enforces stop-risk and cash caps."""

    def test_quantity_unchanged_when_within_all_limits(self):
        """Small order well within all limits → no reduction."""
        # equity=$10k, risk_pct=1%, stop_loss_pct=1%, price=$100
        # per-share risk=$1 → max qty=100; signal qty=5 → no cap needed
        engine = _permissive_engine({"max_risk_per_trade_pct": 1.0})
        p = _portfolio(equity=10000)
        p.cash = Decimal("10000")
        sig = _signal(qty=5, signal_context={"position_protection": {"stop_loss_pct": 1.0}})
        result = engine.check_signal(sig, p, _market_data(last_price=100), {}, _tier())
        assert result.allowed
        assert result.adjusted_quantity is None  # no adjustment

    def test_quantity_capped_by_per_trade_risk_pct(self):
        """Order loss at stop exceeds per-trade risk cap → quantity reduced."""
        # equity=$10k, risk_pct=1%, stop_loss_pct=1%, price=$100
        # per-share risk=$1 → max qty=100; signal requests 150 → capped to 100
        engine = _permissive_engine({"max_risk_per_trade_pct": 1.0})
        p = _portfolio(equity=10000)
        p.cash = Decimal("10000")
        sig = _signal(qty=150, signal_context={"position_protection": {"stop_loss_pct": 1.0}})
        result = engine.check_signal(sig, p, _market_data(last_price=100), {}, _tier())
        assert result.allowed
        assert result.adjusted_quantity is not None
        assert float(result.adjusted_quantity) == pytest.approx(100.0, rel=0.01)

    def test_quantity_capped_by_explicit_stop_price_distance(self):
        """Explicit stop prices should drive the risk cap for ATR-style strategies."""
        # equity=$10k, risk_pct=1%, entry=$100, explicit stop=$95 -> per-share risk=$5
        # max qty=20 shares
        engine = _permissive_engine({"max_risk_per_trade_pct": 1.0})
        p = _portfolio(equity=10000)
        p.cash = Decimal("10000")
        sig = _signal(qty=50, signal_context={"sl_price": 95.0})
        result = engine.check_signal(sig, p, _market_data(last_price=100), {}, _tier())
        assert result.allowed
        assert result.adjusted_quantity is not None
        assert float(result.adjusted_quantity) == pytest.approx(20.0, rel=0.01)

    def test_quantity_capped_by_cash(self):
        """Order value exceeds available cash → quantity reduced to cash / price."""
        # cash=$500, price=$100 → max qty=5; signal asks for 10
        # max_risk_per_trade_pct=100% and stop_loss_pct=1% → stop-risk cap is non-binding
        engine = _permissive_engine({"max_risk_per_trade_pct": 100.0})
        p = _portfolio(equity=10000)
        p.cash = Decimal("500")
        sig = _signal(qty=10, signal_context={"position_protection": {"stop_loss_pct": 1.0}})
        result = engine.check_signal(sig, p, _market_data(last_price=100), {}, _tier())
        assert result.allowed
        assert result.adjusted_quantity is not None
        assert float(result.adjusted_quantity) == pytest.approx(5.0, rel=0.01)

    def test_quantity_without_stop_metadata_falls_back_to_notional_cap(self):
        """Signals without protective-stop metadata keep the conservative legacy cap."""
        engine = _permissive_engine({"max_risk_per_trade_pct": 1.0})
        p = _portfolio(equity=10000)
        p.cash = Decimal("10000")
        sig = _signal(qty=50)
        result = engine.check_signal(sig, p, _market_data(last_price=100), {}, _tier())
        assert result.allowed
        assert result.adjusted_quantity is not None
        assert float(result.adjusted_quantity) == pytest.approx(1.0, rel=0.01)

    def test_sell_signal_never_capped(self):
        """Exit signals (SELL) must not be reduced — closing a position must proceed."""
        # Use ridiculously low per-trade risk cap and zero cash — SELL must still pass
        engine = _permissive_engine({"max_risk_per_trade_pct": 0.001})
        pos = MagicMock()
        pos.quantity = 5
        p = _portfolio(equity=10000, positions={"AAPL": pos})
        p.cash = Decimal("0")
        sig = _signal(side=OrderSide.SELL, qty=5)
        result = engine.check_signal(sig, p, _market_data(last_price=1), {}, _tier())
        assert result.allowed
        assert result.adjusted_quantity is None  # not adjusted

    def test_zero_price_does_not_raise(self):
        """If last_price is 0 or missing, return original quantity safely."""
        engine = _permissive_engine({"max_risk_per_trade_pct": 1.0})
        p = _portfolio(equity=10000)
        p.cash = Decimal("10000")
        sig = _signal(qty=10)
        # price=0: _compute_max_allowed_quantity returns signal.quantity unchanged
        result = engine.check_signal(sig, p, _market_data(last_price=0), {}, _tier())
        assert result.allowed
        assert result.adjusted_quantity is None

    def test_risk_cap_config_overrides_tier(self):
        """Explicit config key takes precedence over ScalingTierConfig value."""
        # config override=5%, stop_loss_pct=5% -> per-share risk=$5
        # equity=$10k -> max loss=$500 -> max qty=100; signal qty=150 -> capped to 100
        engine = _permissive_engine({"max_risk_per_trade_pct": 5.0})
        p = _portfolio(equity=10000)
        p.cash = Decimal("10000")
        sig = _signal(qty=150, signal_context={"position_protection": {"stop_loss_pct": 5.0}})
        result = engine.check_signal(sig, p, _market_data(last_price=100), {}, _tier())
        assert result.allowed
        assert result.adjusted_quantity is not None
        assert float(result.adjusted_quantity) == pytest.approx(100.0, rel=0.01)


class TestDrawdownSchedule:
    def test_drawdown_5pct_scales_to_75pct(self):
        engine = _permissive_engine()
        engine._equity_high_water_mark = Decimal("10000")
        result = engine.check_signal(
            _signal(qty=100),
            _portfolio(equity=9500),
            _market_data(last_price=100),
            {},
            _tier(),
        )
        assert result.allowed
        assert result.adjusted_quantity == Decimal("75")
        assert any("75%" in warning for warning in result.warnings)

    def test_drawdown_10pct_scales_to_50pct(self):
        engine = _permissive_engine()
        engine._equity_high_water_mark = Decimal("10000")
        result = engine.check_signal(
            _signal(qty=100),
            _portfolio(equity=9000),
            _market_data(last_price=100),
            {},
            _tier(),
        )
        assert result.allowed
        assert result.adjusted_quantity == Decimal("50")

    def test_drawdown_15pct_scales_to_25pct(self):
        engine = _permissive_engine()
        engine._equity_high_water_mark = Decimal("10000")
        result = engine.check_signal(
            _signal(qty=100),
            _portfolio(equity=8500),
            _market_data(last_price=100),
            {},
            _tier(),
        )
        assert result.allowed
        assert result.adjusted_quantity == Decimal("25")

    def test_drawdown_20pct_blocks_new_entries(self):
        engine = _permissive_engine()
        engine._equity_high_water_mark = Decimal("10000")
        result = engine.check_signal(
            _signal(qty=100),
            _portfolio(equity=8000),
            _market_data(last_price=100),
            {},
            _tier(),
        )
        assert not result.allowed
        assert result.risk_event_type == RiskEventType.STRATEGY_DRAWDOWN

    def test_drawdown_pause_does_not_block_exit(self):
        engine = _permissive_engine()
        engine._equity_high_water_mark = Decimal("10000")
        pos = MagicMock()
        pos.quantity = 100
        portfolio = _portfolio(equity=8000, positions={"AAPL": pos})
        result = engine.check_signal(
            _signal(side=OrderSide.SELL, qty=100),
            portfolio,
            _market_data(last_price=100),
            {},
            _tier(),
        )
        assert result.allowed

    def test_high_water_mark_resets_at_new_equity_high(self):
        engine = _permissive_engine()
        engine._equity_high_water_mark = Decimal("10000")
        engine.check_signal(_signal(qty=100), _portfolio(equity=9500), _market_data(last_price=1), {}, _tier())
        assert engine._equity_high_water_mark == Decimal("10000")
        engine.check_signal(_signal(qty=100), _portfolio(equity=11000), _market_data(last_price=1), {}, _tier())
        assert engine._equity_high_water_mark == Decimal("11000")


class TestKillSwitchBrokerLiquidation:
    """RISK-04: kill switch must call broker.cancel_all_orders() and close_all_positions()."""

    def test_kill_switch_without_broker_does_not_raise(self):
        engine = _engine()
        engine.activate_kill_switch("test")  # no broker wired — must not raise
        assert engine._killed is True

    def test_kill_switch_calls_cancel_and_close_when_broker_wired(self):
        engine = _engine()
        mock_broker = MagicMock()
        engine.set_broker_connector(mock_broker)

        engine.activate_kill_switch("circuit breaker")

        mock_broker.cancel_all_orders.assert_called_once()
        mock_broker.close_all_positions.assert_called_once()

    def test_kill_switch_broker_error_does_not_mask_kill(self):
        """If broker liquidation raises, the kill flag is still set."""
        engine = _engine()
        mock_broker = MagicMock()
        mock_broker.cancel_all_orders.side_effect = RuntimeError("network error")
        engine.set_broker_connector(mock_broker)

        engine.activate_kill_switch("test")

        assert engine._killed is True
        mock_broker.cancel_all_orders.assert_called_once()

    def test_set_broker_connector_replaces_existing(self):
        engine = _engine()
        broker_a = MagicMock()
        broker_b = MagicMock()
        engine.set_broker_connector(broker_a)
        engine.set_broker_connector(broker_b)
        engine.activate_kill_switch("test")
        broker_b.cancel_all_orders.assert_called_once()
        broker_a.cancel_all_orders.assert_not_called()
