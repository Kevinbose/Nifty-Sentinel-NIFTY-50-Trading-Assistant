"""NSE market calendar for the ops daemon: trading days, session times, next F&O expiry.

    .venv/Scripts/python -m src.ops.calendar --refresh     # pull NSE's published holiday list

Holidays live in data/meta/nse_holidays.csv (date, description), merged across refreshes.
NSE publishes next year's list in December; `has_year()` lets the daemon warn when it's missing.
Past sessions come from processed/calendar.parquet (built from bhavcopy), so Budget/Muhurat
special sessions are known after the fact; future special sessions come from pipeline.yaml.
"""
from __future__ import annotations

import argparse
import logging
from datetime import date, datetime, time, timedelta
from functools import lru_cache

import pandas as pd

from ..common.config import PATHS, pipeline_cfg
from ..common.market import IST, hhmm

log = logging.getLogger("calendar")
HOLIDAYS = PATHS.meta / "nse_holidays.csv"


def refresh_holidays() -> pd.DataFrame:
    """Download NSE's capital-market trading holidays and merge them into nse_holidays.csv."""
    from curl_cffi import requests as creq
    s = creq.Session(impersonate="chrome")
    s.get("https://www.nseindia.com/resources/exchange-communication-holidays", timeout=30)
    r = s.get("https://www.nseindia.com/api/holiday-master?type=trading", timeout=30)
    r.raise_for_status()
    rows = r.json().get("CM", [])
    new = pd.DataFrame({"date": pd.to_datetime([x["tradingDate"] for x in rows], format="%d-%b-%Y").date,
                        "description": [x["description"] for x in rows]})
    old = pd.read_csv(HOLIDAYS, parse_dates=["date"]) if HOLIDAYS.exists() else pd.DataFrame(columns=["date", "description"])
    if len(old):
        old["date"] = old["date"].dt.date
    df = pd.concat([old, new]).drop_duplicates("date", keep="last").sort_values("date")
    HOLIDAYS.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(HOLIDAYS, index=False)
    log.info("holidays: %d rows, years %s", len(df), sorted({d.year for d in df["date"]}))
    _holidays.cache_clear()
    return df


@lru_cache(maxsize=1)
def _holidays() -> dict[date, str]:
    if not HOLIDAYS.exists():
        return {}
    df = pd.read_csv(HOLIDAYS)
    return dict(zip(pd.to_datetime(df["date"]).dt.date, df["description"]))


class MarketCalendar:
    def __init__(self) -> None:
        sess = pipeline_cfg()["session"]
        self.open_t: time = hhmm(sess["open"])
        self.close_t: time = hhmm(sess["close"])
        self.special = {pd.Timestamp(d).date() for d in sess.get("muhurat_dates", [])}
        cal = PATHS.processed / "calendar.parquet"
        self.past = set(pd.read_parquet(cal)["date"].dt.date) if cal.exists() else set()
        self.last_known = max(self.past) if self.past else date(1900, 1, 1)

    # ----------------------------------------------------------------- days
    def holiday_name(self, d: date) -> str | None:
        return _holidays().get(d)

    def has_year(self, year: int) -> bool:
        return any(d.year == year for d in _holidays())

    def is_trading_day(self, d: date) -> bool:
        """Known history wins (bhavcopy sessions); otherwise weekday and not an NSE holiday.
        Muhurat evening sessions are not treated as regular trading days."""
        if d <= self.last_known:
            return d in self.past and d not in self.special
        return d.weekday() < 5 and d not in _holidays()

    def next_trading_day(self, d: date, include: bool = False) -> date:
        x = d if include else d + timedelta(days=1)
        while not self.is_trading_day(x):
            x += timedelta(days=1)
        return x

    def prev_trading_day(self, d: date) -> date:
        x = d - timedelta(days=1)
        while not self.is_trading_day(x):
            x -= timedelta(days=1)
        return x

    # ----------------------------------------------------------------- times
    def session_bounds(self, d: date) -> tuple[datetime, datetime]:
        o = pd.Timestamp.combine(d, self.open_t).tz_localize(IST)
        c = pd.Timestamp.combine(d, self.close_t).tz_localize(IST)
        return o.to_pydatetime(), c.to_pydatetime()

    def is_open(self, now: datetime) -> bool:
        now = pd.Timestamp(now).tz_convert(IST)
        return self.is_trading_day(now.date()) and self.open_t <= now.time() < self.close_t


def nifty_expiries(asof: date | None = None) -> list[date]:
    """NIFTY option expiries listed in the latest F&O bhavcopy on/before `asof` (weekly+monthly)."""
    f = pd.read_parquet(PATHS.processed / "fno_options_agg.parquet", columns=["date", "underlying", "XpryDt"],
                        filters=[("underlying", "==", "NIFTY")])
    if asof is not None:
        f = f[f["date"].dt.date <= asof]
    last = f[f["date"] == f["date"].max()]
    return sorted(pd.to_datetime(last["XpryDt"]).dt.date.unique())


def next_expiry(d: date) -> date | None:
    """First NIFTY expiry on/after d (from the most recent bhavcopy known by d)."""
    ex = [x for x in nifty_expiries(d) if x >= d]
    return ex[0] if ex else None


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    if a.refresh:
        refresh_holidays()
    cal = MarketCalendar()
    today = pd.Timestamp.now(tz=IST).date()
    print("today", today, "trading" if cal.is_trading_day(today) else f"closed ({cal.holiday_name(today) or 'weekend'})")
    print("next trading day", cal.next_trading_day(today), "| next NIFTY expiry", next_expiry(today))
    for y in (today.year, today.year + 1):
        print(y, "holiday list", "present" if cal.has_year(y) else "MISSING (refresh when NSE publishes it)")


if __name__ == "__main__":
    main()
