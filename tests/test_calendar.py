from datetime import date

import pandas as pd

from src.ops.calendar import MarketCalendar, next_expiry


def test_trading_days_and_holidays():
    cal = MarketCalendar()
    assert not cal.is_trading_day(date(2026, 1, 26))          # Republic Day
    assert not cal.is_trading_day(date(2026, 12, 5))          # Saturday
    assert cal.is_trading_day(date(2026, 12, 4))
    assert cal.next_trading_day(date(2026, 12, 4)) == date(2026, 12, 7)
    assert cal.prev_trading_day(date(2026, 12, 7)) == date(2026, 12, 4)


def test_session_hours():
    cal = MarketCalendar()
    ist = lambda s: pd.Timestamp(s, tz="Asia/Kolkata").to_pydatetime()
    assert cal.is_open(ist("2026-12-04 10:00"))
    assert not cal.is_open(ist("2026-12-04 09:00"))
    assert not cal.is_open(ist("2026-12-04 15:31"))
    assert not cal.is_open(ist("2026-12-05 11:00"))


def test_next_expiry_is_on_or_after():
    e = next_expiry(date(2026, 12, 7))
    assert e is not None and e >= date(2026, 12, 7) and (e - date(2026, 12, 7)).days <= 7
