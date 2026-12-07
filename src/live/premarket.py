"""Pre-market job: freeze everything known before 09:15 IST of the next session.

    .venv/Scripts/python -m src.live.premarket [--session 2026-12-07]

Prerequisite (previous evening, after 18:30 IST, when NSE publishes the EOD files):
    .venv/Scripts/python -m src.data.download_free --years 0.05   # resumable: only new days
    .venv/Scripts/python -m src.clean.run_clean
Then this job writes data/live/<session>/: track_a_daily.parquet (rows with session_date ==
session), levels.parquet (yesterday / day-before / 5-day / pivots / CPR / Camarilla / swing
"bases" / Fibonacci prices), history_<interval>.parquet and history_1h.parquet (last N
sessions, for VWAP-independent baselines: ORB relative volume, time-of-day volume z),
ca_cum.json (cumulative corporate-action factor valid today).

Corporate actions on the session date itself (ex-date today) must be in
data/processed/corporate_actions.parquet or the `corporate_actions.overrides` config list
before this runs; NSE publishes ex-dates weeks ahead, so add them from the NSE corporate
actions page the evening before.
"""
from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from ..common.config import PATHS, features_cfg, pipeline_cfg
from ..common.io import read_table, write_table
from ..features import build as fb
from .engine import SessionContext

log = logging.getLogger("premarket")
HISTORY_SESSIONS = 25          # >= max(ORB rel-volume lookback, ToD lookback) + slack
HOURLY_HISTORY_SESSIONS = 120  # hourly RSI/ATR are Wilder EWMs: 840 bars make the start-up effect < 1 ulp


def levels_sheet(levels: pd.DataFrame, ca_cum: dict[str, float]) -> pd.DataFrame:
    """Human-readable levels in AS-TRADED prices (model tables use the forward-adjusted scale:
    adjusted = raw / ca_cum, so raw = adjusted * today's ca_cum)."""
    lv = levels.set_index("symbol")
    cols = [c for c in lv.columns if c.startswith("lvl_")]
    raw = lv[cols].mul(pd.Series(ca_cum).reindex(lv.index), axis=0).round(2)
    raw.columns = [c[4:] for c in cols]
    raw.insert(0, "atr14", (lv["atr14"] * pd.Series(ca_cum).reindex(lv.index)).round(2))
    return raw.sort_index()


def prepare_session(session: pd.Timestamp | None = None, write: bool = True) -> SessionContext:
    interval = features_cfg()["intraday"]["interval"]
    inp = fb.load_inputs(None)
    cal = fb.calendar(inp)
    if session is None:
        session = cal.sessions[-1]          # the extended "next business day" (holidays: pass --session)
    session = pd.Timestamp(session).normalize()
    ta = fb.build_track_a(inp)
    daily = ta["daily"][ta["daily"]["session_date"] == session]
    levels = ta["levels"][ta["levels"]["session_date"] == session]
    if daily.empty:
        raise RuntimeError(f"no Track A rows for session {session.date()}: is yesterday's EOD data cleaned?")

    def hist(itv: str, n: int) -> pd.DataFrame:
        b = read_table(PATHS.processed / "intraday" / f"interval={itv}.parquet")
        days = sorted(d for d in b["date"].unique() if d < session)[-n:]
        return b[b["date"].isin(days)].reset_index(drop=True)

    ev = pd.read_parquet(PATHS.processed / "corporate_actions.parquet")
    dp = inp["daily"]
    last = dp[dp["date"] < session].sort_values("date").groupby("symbol")["ca_cum"].last()
    today_f = ev[ev["date"] == session].groupby("symbol")["factor"].prod()
    ca_cum = (last * today_f.reindex(last.index).fillna(1.0)).to_dict()
    kinds = dp.drop_duplicates("symbol").set_index("symbol")["kind"].to_dict()

    ctx = SessionContext(session_date=session, track_a={"daily": daily, "levels": levels},
                         history_bars=hist(interval, HISTORY_SESSIONS),
                         history_hourly=hist("1h", HOURLY_HISTORY_SESSIONS), ca_cum=ca_cum, kinds=kinds)
    if write:
        out = PATHS.live / str(session.date())
        out.mkdir(parents=True, exist_ok=True)
        write_table(daily, out / "track_a_daily.parquet")
        write_table(levels, out / "levels.parquet")
        write_table(ctx.history_bars, out / f"history_{interval}.parquet")
        write_table(ctx.history_hourly, out / "history_1h.parquet")
        (out / "ca_cum.json").write_text(json.dumps(ca_cum, indent=1))
        levels_sheet(levels, ca_cum).to_csv(out / "levels_today.csv")
        log.info("session %s prepared: %d symbols, levels for %d, history %d bars",
                 session.date(), daily.symbol.nunique(), len(levels), len(ctx.history_bars))
    return ctx


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None)
    a = ap.parse_args()
    prepare_session(pd.Timestamp(a.session) if a.session else None)
