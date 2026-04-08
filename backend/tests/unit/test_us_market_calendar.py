from __future__ import annotations

from datetime import datetime, timezone

from core.us_market_calendar import (
    is_regular_us_equity_session_open,
    is_us_equity_trading_day,
    next_regular_us_equity_session_open,
)


def test_good_friday_is_not_a_trading_day() -> None:
    assert is_us_equity_trading_day(datetime(2026, 4, 3, tzinfo=timezone.utc).date()) is False


def test_juneteenth_market_is_closed() -> None:
    assert is_regular_us_equity_session_open(datetime(2026, 6, 19, 15, 0, tzinfo=timezone.utc)) is False


def test_next_open_skips_holiday_and_weekend() -> None:
    release = next_regular_us_equity_session_open(datetime(2026, 4, 3, 18, 0, tzinfo=timezone.utc))
    assert release == datetime(2026, 4, 6, 13, 30, tzinfo=timezone.utc)


def test_next_open_returns_same_day_when_before_session() -> None:
    release = next_regular_us_equity_session_open(datetime(2026, 4, 7, 12, 15, tzinfo=timezone.utc))
    assert release == datetime(2026, 4, 7, 13, 30, tzinfo=timezone.utc)
