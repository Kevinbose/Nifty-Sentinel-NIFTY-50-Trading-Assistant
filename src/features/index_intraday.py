"""Track N: 5-minute feature rows for the NIFTY 50 INDEX itself (the trader's instrument).

    .venv/Scripts/python -m src.features.index_intraday        # -> data/features/track_n_5m/

Index bars carry no volume, so the 50 constituents stand in for it:
  * nx_turnover  summed rupee turnover of the constituents in the same 5-min slot (crore).
                 Replaces the index bar's volume, so the existing Group-6 code (session VWAP,
                 ORB, time-of-day volume ratio) works on the index unchanged.
  * nx_above_vwap_pct, nx_up_pct, nx_heavy_ret, nx_dispersion, nx_n: intraday breadth.
Plus VIX and BankNifty moves since the open, and the index's own previous-session levels
(pivots, CPR, Camarilla, prev H/L, swing S/R, Fibonacci) from the long Yahoo daily history.

Every value at a bar uses bars that closed at or before it, and `constituent_proxy` is the
same function the live engine calls on today's bars (tests/test_track_n.py checks both).
"""
from __future__ import annotations

import logging
import shutil

import numpy as np
import pandas as pd

from ..common.config import PATHS, features_cfg, load_yaml
from ..common.market import nifty50
from . import intraday as g6
from . import levels as g7
from . import macro as g4
from ._util import g_ema, g_shift, g_wilder, true_range

log = logging.getLogger("features")
INDEX = "NIFTY50"
CTX_MARKET = ["mkt_ret_1d", "mkt_ret_5d", "mkt_ret_21d", "mkt_dist_ema50", "mkt_rvol_20", "vix", "vix_chg_1d",
              "vix_pct_252", "banknifty_rs_5d", "breadth_pct_above_sma50", "breadth_ad_ratio",
              "breadth_mcclellan", "nifty_pcr_oi", "nifty_pcr_oi_chg_1d", "nifty_fut_basis_ann",
              "nifty_oi_buildup_code", "nifty_fut_oi_pct_chg", "nifty_dist_call_wall_atr",
              "nifty_dist_put_wall_atr", "nifty_call_wall", "nifty_put_wall"]
CTX_MACRO = ["SP500_ret", "NASDAQ_ret", "us_overnight_mean", "USDINR_ret", "BRENT_ret", "DXY_ret",
             "US10Y_ret", "NIKKEI_ret", "HANGSENG_ret", "corr_gap_sp500_20d"]
CTX_INDEX = ["atr14", "atr_pct", "ret_1d", "ret_5d", "dist_ema20", "dist_ema50", "cpr_width_pct",
             "fib20_pos", "fib60_pos", "swing_res_touches", "swing_sup_touches", "gap_hist_atr"]


def proxy_cfg() -> dict:
    return load_yaml("index.yaml")["proxy"]


# ----------------------------------------------------------------- daily (index)
def index_daily(daily: pd.DataFrame, symbol: str = INDEX) -> pd.DataFrame:
    """Daily OHLC + ATR/trend for one index from daily_prices (Yahoo, back to 2007)."""
    d = daily[daily["symbol"] == symbol].sort_values("date").reset_index(drop=True)
    by = d["symbol"]
    out = d[["symbol", "date", "open", "high", "low", "close"]].copy()
    tr = true_range(d["high"], d["low"], g_shift(d["close"], by))
    out["atr14"] = g_wilder(tr, by, features_cfg()["daily"]["atr_window"])
    out["atr_pct"] = out["atr14"] / d["close"]
    lc = np.log(d["close"])
    out["ret_1d"], out["ret_5d"] = lc - g_shift(lc, by), lc - g_shift(lc, by, 5)
    for w in (20, 50):
        out[f"dist_ema{w}"] = d["close"] / g_ema(d["close"], by, w) - 1
    # typical opening gap size, in ATR, over the last 20 sessions (to judge today's gap)
    gap = (d["open"] - g_shift(d["close"], by)).abs() / g_shift(out["atr14"], by)
    out["gap_hist_atr"] = gap.rolling(20, min_periods=10).mean()
    return out


def index_levels(daily: pd.DataFrame, cal, symbol: str = INDEX) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(prev_levels for Group 6 keyed session_date, index context keyed session_date)."""
    f = index_daily(daily, symbol)
    lv = g7.build(f)
    prev = lv[["symbol", "date"] + [c for c in lv.columns if c.startswith("lvl_")]].merge(
        f[["symbol", "date", "atr14", "close"]], on=["symbol", "date"])
    prev["session_date"] = cal.next_session(prev["date"]).values
    ctx = f.merge(lv[["symbol", "date", "cpr_width_pct", "fib20_pos", "fib60_pos", "swing_res_touches",
                      "swing_sup_touches"]], on=["symbol", "date"])
    ctx["session_date"] = cal.next_session(ctx["date"]).values
    return prev.drop(columns=["date"]), ctx[["session_date"] + CTX_INDEX]


def track_n_daily(inp: dict, ta: dict, cal) -> pd.DataFrame:
    """One row per session: everything known before that session's 09:15 (strict 1-EOD lag)."""
    daily = inp["daily"]
    _, ictx = index_levels(daily, cal)
    m = ta["market"].copy()
    m["session_date"] = cal.next_session(m["date"]).values
    m = m.sort_values("date")[["session_date"] + [c for c in CTX_MARKET if c in m.columns]]
    m = m.dropna(subset=["session_date"]).drop_duplicates("session_date", keep="last")   # weekend specials
    sessions = pd.DatetimeIndex(sorted(ictx["session_date"].dropna().unique()))
    mac = g4.build(daily, sessions)
    mac = mac[["session_date"] + [c for c in CTX_MACRO if c in mac.columns]].drop_duplicates("session_date", keep="last")
    out = ictx.merge(m, on="session_date", how="left").merge(mac, on="session_date", how="left")
    # weekly/monthly expiry: days from the session to the next NIFTY expiry listed in the last bhavcopy
    oa = inp["fno"]["options_agg"]
    oa = oa[oa["underlying"] == "NIFTY"][["date", "XpryDt"]].drop_duplicates()
    oa["XpryDt"] = pd.to_datetime(oa["XpryDt"])
    exp_by_day = oa.groupby("date")["XpryDt"].apply(lambda s: np.sort(s.unique()))
    known = pd.DataFrame({"bhav_date": exp_by_day.index}).sort_values("bhav_date")
    out = out.dropna(subset=["session_date"]).sort_values("session_date")
    j = pd.merge_asof(out[["session_date"]].assign(k=out["session_date"] - pd.Timedelta(days=1)).sort_values("k"),
                      known, left_on="k", right_on="bhav_date", direction="backward")
    dte = []
    for sd, bd in zip(j["session_date"], j["bhav_date"]):
        if pd.isna(bd):
            dte.append(np.nan)
            continue
        ex = [e for e in exp_by_day[bd] if e >= sd]
        dte.append((pd.Timestamp(ex[0]) - sd).days if ex else np.nan)
    out = out.merge(pd.DataFrame({"session_date": j["session_date"], "days_to_expiry": dte}),
                                           on="session_date", how="left")
    out["is_expiry_day"] = (out["days_to_expiry"] == 0).astype(float).where(out["days_to_expiry"].notna())
    assert not out["session_date"].duplicated().any(), "track_n_daily: duplicate session_date"
    return out.reset_index(drop=True)


# ----------------------------------------------------------------- intraday proxy
def constituent_proxy(bars: pd.DataFrame, symbols: list[str] | None = None,
                      heavy: list[str] | None = None, unit: float | None = None) -> pd.DataFrame:
    """Per 5-min slot of the 50 stocks' bars -> one row (date, bar_start) of index proxies.
    Within-day cumulative only, so a slot's value never depends on later bars."""
    pc = proxy_cfg()
    symbols = symbols or nifty50()["symbol"].tolist()
    heavy = heavy or pc["heavyweights"]
    unit = unit or pc["turnover_unit"]
    b = bars[bars["symbol"].isin(symbols) & (bars["session_tag"] == "regular")]
    b = b.sort_values(["symbol", "bar_start"]).reset_index(drop=True)
    day = [b["symbol"], b["date"]]
    ok = b["usable"].astype(bool)
    v = b["volume"].where(ok & ~b["flag_open_auction"].astype(bool), 0.0).astype(float)
    tp = (b["high"] + b["low"] + b["close"]) / 3
    cv = v.groupby(day).cumsum()
    vwap = (tp * v).groupby(day).cumsum() / cv.replace(0, np.nan)
    r_open = np.log(b["close"] / b.groupby(day)["open"].transform("first"))
    x = pd.DataFrame({"date": b["date"], "bar_start": b["bar_start"],
                      "turn": (b["close"] * b["volume"]).where(ok, 0.0) / unit,
                      "above": (b["close"] > vwap).astype(float).where(vwap.notna()),
                      "up": (r_open > 0).astype(float), "r": r_open,
                      "heavy_r": r_open.where(b["symbol"].isin(heavy))})
    g = x.groupby(["date", "bar_start"], sort=True)
    out = pd.DataFrame({"nx_turnover": g["turn"].sum(), "nx_n": g["r"].count(),
                        "nx_above_vwap_pct": g["above"].mean(), "nx_up_pct": g["up"].mean(),
                        "nx_heavy_ret": g["heavy_r"].mean(), "nx_dispersion": g["r"].std()})
    return out.reset_index()


def vix_units(s: pd.DataFrame) -> pd.DataFrame:
    """The 5-min India VIX history stores some days as a fraction (0.15) instead of a percentage (15):
    Jan-Sep 2016 and 1 Mar 2021 (171 days; the daily series is fine). A day whose highest value is below 2
    cannot be a real VIX (all-time low ~8), so it is scaled by 100. Without this the option price on
    those days is ~0 and a stopped-out sold option 'loses' only the brokerage."""
    s = s.copy()
    frac = s.groupby("date")["high"].transform("max") < 2
    for c in ("open", "high", "low", "close"):
        s.loc[frac, c] = s.loc[frac, c] * 100
    return s


def _since_open(bars: pd.DataFrame, symbol: str, name: str) -> pd.DataFrame:
    s = bars[(bars["symbol"] == symbol) & (bars["session_tag"] == "regular")].sort_values("bar_start")
    if symbol == "INDIAVIX":
        s = vix_units(s)
    first = s.groupby("date")["open"].transform("first")
    return pd.DataFrame({"date": s["date"], "bar_start": s["bar_start"],      # keep tz (IST)
                         f"nx_{name}": s["close"],
                         f"nx_{name}_ret_open": np.log(s["close"] / first)}).reset_index(drop=True)


# ----------------------------------------------------------------- Track N
def build_track_n(bars: pd.DataFrame, prev_levels: pd.DataFrame, ndaily: pd.DataFrame) -> pd.DataFrame:
    """bars: processed 5m bars containing NIFTY50, INDIAVIX, BANKNIFTY and the constituents."""
    nb = bars[(bars["symbol"] == INDEX) & (bars["session_tag"] == "regular")].copy()
    px = constituent_proxy(bars)
    nb = nb.merge(px, on=["date", "bar_start"], how="left")
    # Days without constituent bars (index history before the stock backfill starts): equal weight
    # per bar, i.e. session VWAP becomes a time-weighted average, and every volume-ratio feature is
    # blanked so the model never compares crore turnover with the dummy weight.
    ok_day = nb.groupby("date")["nx_n"].transform(lambda s: (s.fillna(0) >= 40).mean() > 0.8)
    nb["volume"] = np.where(ok_day, nb["nx_turnover"].fillna(0.0), 1.0)
    tb = g6.build(nb.drop(columns=[c for c in px.columns if c not in ("date", "bar_start")]), prev_levels)
    tb = tb.merge(px, on=["date", "bar_start"], how="left")
    day_ok = tb[["date"]].merge(nb[["date"]].assign(ok=ok_day.values).drop_duplicates("date"), on="date", how="left")["ok"]
    days = pd.Series(sorted(tb["date"].unique()))
    good = days[days.isin(tb.loc[day_ok.fillna(False).values, "date"].unique())]
    warm = set(good.iloc[:25]) if len(good) else set()          # time-of-day baselines need 20+ proxy days
    proxy_ok = day_ok.fillna(False).values & ~tb["date"].isin(warm).values
    tb["nx_proxy_ok"] = proxy_ok.astype(float)
    vol_cols = ["vol_tod_ratio", "flow_imbalance"] + [c for c in tb.columns if c.endswith("_rel_volume")]
    tb.loc[~proxy_ok, vol_cols] = np.nan
    for sym, name in (("INDIAVIX", "vix"), ("BANKNIFTY", "bnf")):
        tb = tb.merge(_since_open(bars, sym, name), on=["date", "bar_start"], how="left")
    tb["nx_bnf_rel"] = tb["nx_bnf_ret_open"] - tb["ret_since_open"]
    tb = tb.drop(columns=["nx_bnf"])
    d = ndaily.rename(columns={"session_date": "date"})
    d = d.rename(columns={c: f"ctx_{c}" for c in d.columns if c != "date"})
    tb = tb.merge(d, on="date", how="left")
    tb["ca_cum"] = 1.0
    return tb.sort_values("available_at").reset_index(drop=True)


WARMUP_SESSIONS = 40


def build_track_n_chunked(inp: dict, ta: dict, cal, out_dir) -> pd.DataFrame:
    """Year by year with 40 warm-up sessions (same as Track B), written to <out_dir>/year=YYYY/.
    Returns the daily context table (also written next to it for the pre-market kit)."""
    bars = inp["intraday_bars"]
    prev, _ = index_levels(inp["daily"], cal)
    nd = track_n_daily(inp, ta, cal)
    nd.to_parquet(PATHS.features / "track_n_daily.parquet", index=False)
    days = pd.DatetimeIndex(sorted(bars.loc[bars["symbol"] == INDEX, "date"].unique()))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    total = 0
    for year in sorted(days.year.unique()):
        yd = days[days.year == year]
        i0 = max(0, days.get_loc(yd[0]) - WARMUP_SESSIONS)
        chunk = bars[(bars["date"] >= days[i0]) & (bars["date"] <= yd[-1])]
        tn = build_track_n(chunk, prev, nd)
        tn = tn[tn["date"].dt.year == year]
        (out_dir / f"year={year}").mkdir(parents=True, exist_ok=True)
        tn.to_parquet(out_dir / f"year={year}" / "part.parquet", compression="snappy", index=False)
        total += len(tn)
        log.info("track N %s: %d rows", year, len(tn))
    log.info("track N total %d rows -> %s", total, out_dir)
    return nd


def main() -> None:
    from .build import build_track_a, calendar, load_inputs
    inp = load_inputs(features_cfg()["intraday"]["interval"])
    ta = build_track_a(inp)
    build_track_n_chunked(inp, ta, calendar(inp), PATHS.features / "track_n_5m")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    main()
