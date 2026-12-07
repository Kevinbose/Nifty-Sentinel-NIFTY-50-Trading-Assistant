"""Training/serving parity: replay one recorded session as ticks through the live path.

ticks -> BarAggregator -> LiveEngine (incremental, bar by bar) must reproduce the offline
Track B rows for that session bit-for-bit, and the aggregated bars must equal the source bars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.clean.sessions import tag_bars
from src.common.config import features_cfg
from src.features import build
from src.live.bar_aggregator import BarAggregator
from src.live.engine import LiveEngine, SessionContext
from src.live.premarket import HISTORY_SESSIONS, HOURLY_HISTORY_SESSIONS
from src.validation.pit import diff_columns, subset_inputs

SYMBOLS = ["RELIANCE", "HDFCBANK", "TECHM"]
STEP = {"1m": 1, "5m": 5, "15m": 15}[features_cfg()["intraday"]["interval"]]


@pytest.fixture(scope="module")
def offline():
    inp = subset_inputs(build.load_inputs(features_cfg()["intraday"]["interval"]), SYMBOLS)
    ta = build.build_track_a(inp)
    tb = build.build_track_b(inp, ta)
    return inp, ta, tb


def _raw(b: pd.DataFrame) -> pd.DataFrame:
    r = b[["symbol", "bar_start"]].copy()
    for c in ["open", "high", "low", "close", "volume"]:
        r[c] = b[f"{c}_raw"].values
    return r


def _ticks(bars: pd.DataFrame) -> list[tuple]:
    """4 ticks per bar (O, H, L, C); cumulative volume jumps by the bar volume at the close tick."""
    out = []
    for sym, g in bars.sort_values("bar_start").groupby("symbol"):
        d0 = g["bar_start"].iloc[0].normalize()
        out.append((d0 + pd.Timedelta("09:05:00"), sym, g["open"].iloc[0], 0.0))   # pre-open baseline
        cum = 0.0
        for r in g.itertuples():
            t = r.bar_start
            for k, px in enumerate([r.open, r.high, r.low]):
                out.append((t + pd.Timedelta(seconds=k + 1), sym, px, cum))
            cum += r.volume
            out.append((t + pd.Timedelta(seconds=4), sym, r.close, cum))
    return sorted(out, key=lambda x: (x[0], x[1]))


def test_live_matches_offline(offline):
    inp, ta, tb = offline
    days = sorted(tb["date"].unique())
    day = pd.Timestamp(days[-10])
    bars = inp["intraday_bars"]
    hourly = inp["hourly_bars"]
    prev_days = sorted(d for d in bars["date"].unique() if d < day)[-HISTORY_SESSIONS:]
    prev_h = sorted(d for d in hourly["date"].unique() if d < day)[-HOURLY_HISTORY_SESSIONS:]
    today = bars[(bars["date"] == day) & bars["symbol"].isin(SYMBOLS)]
    today_h = hourly[(hourly["date"] == day) & hourly["symbol"].isin(SYMBOLS)]
    ctx = SessionContext(
        session_date=day,
        track_a={"daily": ta["daily"][ta["daily"]["session_date"] == day],
                 "levels": ta["levels"][ta["levels"]["session_date"] == day]},
        history_bars=bars[bars["date"].isin(prev_days)].reset_index(drop=True),
        history_hourly=hourly[hourly["date"].isin(prev_h)].reset_index(drop=True),
        ca_cum=today.groupby("symbol")["ca_cum"].first().to_dict(),
        kinds={s: "stock" for s in SYMBOLS})
    eng = LiveEngine(ctx)
    agg = BarAggregator(STEP)

    raw_h = tag_bars(_raw(today_h), 60).sort_values("available_at")
    emitted, rows = [], []

    def push(new):
        if not new:
            return
        f = agg.to_frame(new)
        t = f["available_at"].max()
        due = raw_h[(raw_h["available_at"] <= t) & ~raw_h.index.isin(push.done)]
        if len(due):
            eng.on_bars(due, kind="hourly")
            push.done.extend(due.index)
        emitted.append(f)
        rows.append(eng.on_bars(f))
    push.done = []

    for ts, sym, px, cum in _ticks(_raw(today)):
        push(agg.on_tick(sym, int(ts.value // 1_000_000), float(px), float(cum)))
    push(agg.flush(day.tz_localize("Asia/Kolkata") + pd.Timedelta("16:00:00")))

    got_bars = pd.concat(emitted).sort_values(["symbol", "bar_start"]).reset_index(drop=True)
    want = _raw(today).sort_values(["symbol", "bar_start"]).reset_index(drop=True)
    for c in ["open", "high", "low", "close", "volume"]:
        np.testing.assert_array_equal(got_bars[c].to_numpy(float), want[c].to_numpy(float), err_msg=c)

    live = pd.concat(rows).sort_values(["symbol", "bar_start"]).reset_index(drop=True)
    off = tb[tb["date"] == day].sort_values(["symbol", "bar_start"]).reset_index(drop=True)
    assert len(live) == len(off)
    bad = diff_columns(live[off.columns], off)
    assert not bad, f"live != offline in columns {bad}"
