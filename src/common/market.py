"""Symbols, trading calendar and IST time helpers shared by all tracks."""
from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

from .config import PATHS, pipeline_cfg

IST = "Asia/Kolkata"


# ----------------------------------------------------------------- symbols
def nifty50() -> pd.DataFrame:
    df = pd.read_csv(PATHS.meta / "nifty50_list.csv")
    df.columns = [c.strip() for c in df.columns]
    df["Symbol"] = df["Symbol"].str.strip()
    return df.rename(columns={"Symbol": "symbol", "Industry": "industry", "Company Name": "company"})


def alias_map() -> dict[str, str]:
    """historical ticker -> canonical ticker (identity for everything else)."""
    out: dict[str, str] = {}
    for canon, olds in (pipeline_cfg().get("symbol_aliases") or {}).items():
        for o in olds:
            out[o] = canon
    return out


def canonical(sym: pd.Series) -> pd.Series:
    m = alias_map()
    s = sym.astype(str).str.strip()
    return s.map(lambda x: m.get(x, x))


# ----------------------------------------------------------------- time
def hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def at_time(dates: pd.Series | pd.DatetimeIndex, hm: str, tz: str = IST) -> pd.Series:
    """Combine calendar dates with a wall-clock time in `tz`, return tz-aware IST timestamps."""
    d = pd.to_datetime(dates if isinstance(dates, pd.Series) else pd.Series(dates))
    if d.dt.tz is not None:
        d = d.dt.tz_localize(None)
    t = hhmm(hm)
    ts = d.dt.normalize() + pd.Timedelta(hours=t.hour, minutes=t.minute)
    return ts.dt.tz_localize(tz).dt.tz_convert(IST)  # keeps the caller's index


def session_bounds() -> tuple[time, time, time]:
    s = pipeline_cfg()["session"]
    return hhmm(s["pre_open_start"]), hhmm(s["open"]), hhmm(s["close"])


# ----------------------------------------------------------------- calendar
class TradingCalendar:
    """NSE sessions = dates that have an equity bhavcopy (the exchange's own record),
    union dates seen in NSE price bars. Gives next/previous session lookups."""

    def __init__(self, sessions: pd.DatetimeIndex):
        self.sessions = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(sessions).normalize())))

    def next_session(self, dates: pd.Series) -> pd.Series:
        d = pd.to_datetime(dates).dt.normalize().values
        idx = np.searchsorted(self.sessions.values, d, side="right")
        out = np.full(len(d), np.datetime64("NaT"), dtype="datetime64[ns]")
        ok = idx < len(self.sessions)
        out[ok] = self.sessions.values[idx[ok]]
        return pd.Series(out, index=getattr(dates, "index", None))

    def prev_session(self, dates: pd.Series) -> pd.Series:
        d = pd.to_datetime(dates).dt.normalize().values
        idx = np.searchsorted(self.sessions.values, d, side="left") - 1
        out = np.full(len(d), np.datetime64("NaT"), dtype="datetime64[ns]")
        ok = idx >= 0
        out[ok] = self.sessions.values[idx[ok]]
        return pd.Series(out, index=getattr(dates, "index", None))

    def is_special(self) -> pd.Series:
        """Weekend sessions (Budget day, DR drills, Muhurat on a weekend)."""
        s = pd.Series(self.sessions)
        return s[s.dt.weekday >= 5]
