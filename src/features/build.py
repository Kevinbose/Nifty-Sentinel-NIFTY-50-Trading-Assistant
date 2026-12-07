"""Assemble Track A (daily/hourly production context) and Track B (intraday prototype).

    .venv/Scripts/python -m src.features.build            # both tracks
    .venv/Scripts/python -m src.features.build --track a

Time keys
  Track A daily row = (symbol, asof_date). `session_date` = the NEXT NSE session; that is the
  session these features may be used in (strict 1-EOD lag). Macro features are keyed by
  session_date and use only data that closed before session_date 09:15 IST.
  Track A hourly row = (symbol, available_at = hourly bar end).
  Track B row = (symbol, available_at = bar end). Daily context joins on session_date == bar
  date; hourly context joins via merge_asof(backward) on available_at.
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from ..common.config import PATHS, features_cfg, pipeline_cfg
from ..common.io import read_table, write_table
from ..common.market import IST, TradingCalendar, at_time, nifty50
from . import bhav as g2
from . import daily as g1
from . import fno as g3
from . import hourly as g5
from . import intraday as g6
from . import levels as g7
from . import macro as g4
from ._util import g_shift, g_wilder, true_range

log = logging.getLogger("features")

INDEX_FNO_COLS = ["pcr_oi", "pcr_oi_chg_1d", "pcr_oi_chg_5d", "pcr_vol", "fut_basis_ann",
                  "oi_buildup_code", "fut_oi_pct_chg", "dist_call_wall_atr", "dist_put_wall_atr"]


# ----------------------------------------------------------------- inputs
def load_inputs(intraday_interval: str | None = None) -> dict:
    p = PATHS.processed
    inp = {
        "daily": read_table(p / "daily_prices.parquet"),
        "bhav": pd.read_parquet(p / "bhavcopy_eq"),
        "fno": {"futures": read_table(p / "fno_futures.parquet"),
                "options_agg": read_table(p / "fno_options_agg.parquet")},
        "hourly_bars": read_table(p / "intraday" / "interval=1h.parquet"),
    }
    if (p / "fno_options_strikes").exists():
        inp["fno"]["options_strikes"] = pd.read_parquet(p / "fno_options_strikes")
    if intraday_interval:
        inp["intraday_bars"] = read_table(p / "intraday" / f"interval={intraday_interval}.parquet")
    inp["bhav"]["date"] = pd.to_datetime(inp["bhav"]["date"])
    return inp


def calendar(inp: dict) -> TradingCalendar:
    bench = pipeline_cfg()["benchmark"]
    d = inp["daily"]
    nse_days = pd.DatetimeIndex(d.loc[d["symbol"] == bench, "date"])
    cal = TradingCalendar(pd.DatetimeIndex(inp["bhav"]["date"].unique()).union(nse_days))
    # extend one business day so the latest as-of date has a session_date (the next live session)
    nxt = cal.sessions[-1] + pd.offsets.BDay(1)
    return TradingCalendar(cal.sessions.append(pd.DatetimeIndex([nxt])))


def _index_atr(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for und, idx in pipeline_cfg()["fno_index_map"].items():
        s = daily[daily["symbol"] == idx].sort_values("date")
        if s.empty:
            continue
        tr = true_range(s["high"], s["low"], s["close"].shift())
        rows.append(pd.DataFrame({"underlying": und, "date": s["date"].values,
                                  "atr14": tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["underlying", "date", "atr14"])


# ----------------------------------------------------------------- Track A
def build_track_a(inp: dict) -> dict[str, pd.DataFrame]:
    pcfg = pipeline_cfg()
    symbols = nifty50()["symbol"].tolist()
    cal = calendar(inp)
    daily, bh = inp["daily"], inp["bhav"]

    f1 = g1.build(daily)
    f1 = f1[f1["symbol"].isin(symbols)]
    lv = g7.build(f1)
    mkt = g1.market_block(daily)
    br = g2.breadth(bh)
    dl = g2.delivery(bh, symbols)
    atr = pd.concat([f1[["symbol", "date", "atr14"]].rename(columns={"symbol": "underlying"}), _index_atr(daily)])
    fn = g3.build(inp["fno"], atr)
    stock_fn = fn[fn["underlying"].isin(symbols)].rename(columns={"underlying": "symbol"})
    idx_parts = []
    for und, pref in [("NIFTY", "nifty"), ("BANKNIFTY", "bnf")]:
        x = fn.loc[fn["underlying"] == und, ["date"] + [c for c in INDEX_FNO_COLS if c in fn]]
        idx_parts.append(x.rename(columns={c: f"{pref}_{c}" for c in x.columns if c != "date"}).set_index("date"))
    idx_fn = pd.concat(idx_parts, axis=1).reset_index()

    level_prices = lv[["symbol", "date"] + [c for c in lv.columns if c.startswith("lvl_")]]
    lv_model = lv.drop(columns=[c for c in lv.columns if c.startswith("lvl_")])

    raw_cols = ["open", "high", "low", "volume", "ema20", "ema50", "ema200"]
    ta = (f1.drop(columns=raw_cols)
            .merge(lv_model, on=["symbol", "date"], how="left")
            .merge(mkt, on="date", how="left")
            .merge(br, on="date", how="left")
            .merge(dl, on=["symbol", "date"], how="left")
            .merge(stock_fn.drop(columns=["call_wall", "put_wall", "wall_spot", "fut_spot"], errors="ignore"),
                   on=["symbol", "date"], how="left")
            .merge(idx_fn, on="date", how="left"))
    ta = ta.rename(columns={"date": "asof_date"})
    ta["session_date"] = cal.next_session(ta["asof_date"]).values
    sessions = pd.DatetimeIndex(sorted(ta["session_date"].dropna().unique()))
    ta = ta.merge(g4.build(daily, sessions), on="session_date", how="left")
    ta["available_at"] = at_time(ta["asof_date"], pcfg["availability"]["bhavcopy"])
    start = bh["date"].min()
    ta = ta[ta["asof_date"] >= start].sort_values(["symbol", "asof_date"]).reset_index(drop=True)

    lvl = level_prices.merge(f1[["symbol", "date", "atr14", "close"]], on=["symbol", "date"])
    lvl = lvl.rename(columns={"date": "asof_date"})
    lvl["session_date"] = cal.next_session(lvl["asof_date"]).values
    lvl = lvl[lvl["asof_date"] >= start].reset_index(drop=True)

    hourly = g5.build(inp["hourly_bars"])
    hourly = hourly[hourly["symbol"].isin(symbols)].reset_index(drop=True)
    # market-wide context over the FULL index history (Track N / pre-market kit): Nifty trend,
    # VIX, breadth (bhavcopy era), Nifty/BankNifty F&O incl. OI-wall prices (F&O era)
    walls = fn.loc[fn["underlying"] == "NIFTY", ["date", "call_wall", "put_wall"]].rename(
        columns={"call_wall": "nifty_call_wall", "put_wall": "nifty_put_wall"})
    market = mkt.merge(br, on="date", how="left").merge(idx_fn, on="date", how="left").merge(walls, on="date", how="left")
    return {"daily": ta, "levels": lvl, "hourly": hourly, "market": market}


# ----------------------------------------------------------------- Track B
def build_track_b(inp: dict, ta: dict[str, pd.DataFrame]) -> pd.DataFrame:
    symbols = nifty50()["symbol"].tolist()
    bars = inp["intraday_bars"]
    bars = bars[bars["symbol"].isin(symbols)]
    prev = ta["levels"].drop(columns=["asof_date"])
    tb = g6.build(bars, prev)
    # hourly context: latest completed hourly bar at or before this bar's close
    h = ta["hourly"].drop(columns=["date", "bar_start", "bar_end"]).rename(columns={"available_at": "h_available_at"})
    tb = pd.merge_asof(tb.sort_values("available_at"), h.sort_values("h_available_at"),
                       left_on="available_at", right_on="h_available_at", by="symbol",
                       direction="backward", allow_exact_matches=True)
    # daily context from the previous session (session_date == today)
    dcols = ["symbol", "session_date", "atr_pct", "vol_yz_20", "ret_5d", "rs_21d", "dist_ema50",
             "ema20_50_state", "deliv_pct_z20", "pcr_oi", "oi_buildup_code", "breadth_pct_above_sma50",
             "breadth_mcclellan", "vix", "vix_pct_252", "SP500_ret", "us_overnight_mean", "USDINR_ret",
             "BRENT_ret", "nifty_pcr_oi", "fib20_pos", "fib60_pos", "swing_res_touches", "swing_sup_touches"]
    d = ta["daily"][[c for c in dcols if c in ta["daily"].columns]].rename(columns={"session_date": "date"})
    d = d.rename(columns={c: f"ctx_{c}" for c in d.columns if c not in ("symbol", "date")})
    tb = tb.merge(d, on=["symbol", "date"], how="left")
    return tb.sort_values(["symbol", "available_at"]).reset_index(drop=True)


def main(track: str) -> None:
    fcfg = features_cfg()["intraday"]
    inp = load_inputs(fcfg["interval"] if track in ("ab", "b") else None)
    ta = build_track_a(inp)
    out = PATHS.features
    write_table(ta["daily"], out / "track_a_daily.parquet")
    write_table(ta["levels"], out / "levels_daily.parquet")
    write_table(ta["hourly"], out / "track_a_hourly.parquet")
    log.info("track A daily %s, hourly %s", ta["daily"].shape, ta["hourly"].shape)
    if track in ("ab", "b"):
        build_track_b_chunked(inp, ta, out / f"track_b_{fcfg['interval']}")


WARMUP_SESSIONS = 40   # > ORB / time-of-day lookbacks (20) so chunk edges are bit-identical


def build_track_b_chunked(inp: dict, ta: dict[str, pd.DataFrame], out_dir) -> None:
    """Track B one calendar year at a time (multi-year 5m data does not fit comfortably in
    RAM as one 99-column frame). Each chunk gets WARMUP_SESSIONS earlier sessions so rolling
    baselines are identical to a single pass; only the chunk's own rows are written to
    <out_dir>/year=YYYY/part.parquet."""
    import shutil
    bars = inp["intraday_bars"]
    days = pd.DatetimeIndex(sorted(bars["date"].unique()))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    legacy = out_dir.with_suffix(".parquet")
    if legacy.exists():
        legacy.unlink()
    total = 0
    for year in sorted(days.year.unique()):
        yd = days[days.year == year]
        i0 = max(0, days.get_loc(yd[0]) - WARMUP_SESSIONS)
        chunk = {**inp, "intraday_bars": bars[(bars["date"] >= days[i0]) & (bars["date"] <= yd[-1])]}
        tb = build_track_b(chunk, ta)
        tb = tb[tb["date"].dt.year == year]
        if tb.empty:                       # index-only years (stocks start later): nothing to write
            log.info("track B %s: no stock bars, skipped", year)
            continue
        (out_dir / f"year={year}").mkdir(parents=True, exist_ok=True)
        tb.to_parquet(out_dir / f"year={year}" / "part.parquet", compression="snappy", index=False)
        total += len(tb)
        log.info("track B %s: %d rows", year, len(tb))
    log.info("track B total %d rows -> %s", total, out_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["a", "b", "ab"], default="ab")
    main(ap.parse_args().track)
