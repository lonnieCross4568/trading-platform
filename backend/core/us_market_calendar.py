"""Helpers for regular U.S. equity market session timing."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

US_EQUITY_MARKET_TIMEZONE = ZoneInfo("America/New_York")
US_EQUITY_MARKET_OPEN = time(9, 30)
US_EQUITY_MARKET_CLOSE = time(16, 0)

# Recent special closures that do not follow the normal recurring holiday rules.
# This keeps queued-for-open behavior honest around exceptional exchange closures.
SPECIAL_US_EQUITY_CLOSURES = {
    date(2018, 12, 5),   # National Day of Mourning for President George H.W. Bush
    date(2025, 1, 9),    # National Day of Mourning for President Jimmy Carter
}


def _observed_holiday(day: date) -> date:
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def _nth_weekday_of_month(year: int, month: int, weekday: int, occurrence: int) -> date:
    candidate = date(year, month, 1)
    while candidate.weekday() != weekday:
        candidate += timedelta(days=1)
    return candidate + timedelta(weeks=occurrence - 1)


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    if month == 12:
        candidate = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        candidate = date(year, month + 1, 1) - timedelta(days=1)
    while candidate.weekday() != weekday:
        candidate -= timedelta(days=1)
    return candidate


def _easter_sunday(year: int) -> date:
    # Anonymous Gregorian algorithm
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


@lru_cache(maxsize=64)
def us_equity_market_holidays(year: int) -> set[date]:
    holidays: set[date] = set()

    for holiday in (
        _observed_holiday(date(year, 1, 1)),
        _nth_weekday_of_month(year, 1, 0, 3),   # Martin Luther King Jr. Day
        _nth_weekday_of_month(year, 2, 0, 3),   # Presidents Day
        _easter_sunday(year) - timedelta(days=2),  # Good Friday
        _last_weekday_of_month(year, 5, 0),     # Memorial Day
        _observed_holiday(date(year, 7, 4)),
        _nth_weekday_of_month(year, 9, 0, 1),   # Labor Day
        _nth_weekday_of_month(year, 11, 3, 4),  # Thanksgiving
        _observed_holiday(date(year, 12, 25)),
    ):
        if holiday.year == year:
            holidays.add(holiday)

    if year >= 2022:
        juneteenth = _observed_holiday(date(year, 6, 19))
        if juneteenth.year == year:
            holidays.add(juneteenth)

    holidays.update({closure for closure in SPECIAL_US_EQUITY_CLOSURES if closure.year == year})
    return holidays


def is_us_equity_trading_day(day: date) -> bool:
    return day.weekday() < 5 and day not in us_equity_market_holidays(day.year)


def is_regular_us_equity_session_open(now: datetime | None = None) -> bool:
    current = now or datetime.now(timezone.utc)
    eastern_now = current.astimezone(US_EQUITY_MARKET_TIMEZONE)
    if not is_us_equity_trading_day(eastern_now.date()):
        return False
    current_time = eastern_now.time()
    return US_EQUITY_MARKET_OPEN <= current_time < US_EQUITY_MARKET_CLOSE


def next_regular_us_equity_session_open(now: datetime | None = None) -> datetime:
    current = (now or datetime.now(timezone.utc)).astimezone(US_EQUITY_MARKET_TIMEZONE)
    candidate_day = current.date()

    if is_us_equity_trading_day(candidate_day) and current.time() < US_EQUITY_MARKET_OPEN:
        candidate = datetime.combine(candidate_day, US_EQUITY_MARKET_OPEN, tzinfo=US_EQUITY_MARKET_TIMEZONE)
        return candidate.astimezone(timezone.utc)

    candidate_day += timedelta(days=1)
    while not is_us_equity_trading_day(candidate_day):
        candidate_day += timedelta(days=1)

    candidate = datetime.combine(candidate_day, US_EQUITY_MARKET_OPEN, tzinfo=US_EQUITY_MARKET_TIMEZONE)
    return candidate.astimezone(timezone.utc)
