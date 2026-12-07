"""Group 6 (Track B): session-anchored VWAP, Opening Range Breakout, microstructure,
and distance to the previous-session levels from Group 7.

Interval-agnostic: works on any bar size in configs/features.yaml (`intraday.interval`).
Every value at a bar is computed from bars whose `available_at` <= that bar's
`available_at`. ORB values are NaN until the opening window has fully closed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.config import features_cfg, pipeline_cfg
from ..common.market import at_time
from ._util import g_roll_exact


def build(bars: pd.DataFrame, prev_levels: pd.DataFrame | None = None) -> pd.DataFrame:
    """bars: cleaned intraday bars (one interval). prev_levels: Track A rows keyed
    (symbol, session_date) holding `atr14`, `close` and `lvl_*` price columns of the
    previous session (strict 1-session lag)."""
    cfg, pcfg = features_cfg()["intraday"], pipeline_cfg()
    b = bars[bars["session_tag"] == "regular"].sort_values(["symbol", "bar_start"]).reset_index(drop=True)
    day = [b["symbol"], b["date"]]
    out = b[["symbol", "date", "bar_start", "bar_end", "available_at", "open", "high", "low", "close", "volume"]].copy()
    t_open = at_time(b["date"], pcfg["session"]["open"])
    out["minutes_since_open"] = (b["bar_end"] - t_open).dt.total_seconds() / 60

    # ---- session VWAP (+/- 1, 2 sigma), anomalies excluded from the accumulation
    v = b["volume"].where(b["usable"] & ~b["flag_open_auction"], 0.0).astype(float)
    tp = (b["high"] + b["low"] + b["close"]) / 3
    cv = v.groupby(day).cumsum()
    vwap = (tp * v).groupby(day).cumsum() / cv.replace(0, np.nan)
    var = (tp * tp * v).groupby(day).cumsum() / cv.replace(0, np.nan) - vwap ** 2
    sd = np.sqrt(var.clip(lower=0))
    out["vwap"] = vwap
    for k in (1, 2):
        out[f"vwap_up{k}"], out[f"vwap_dn{k}"] = vwap + k * sd, vwap - k * sd
    out["vwap_z"] = (b["close"] - vwap) / sd.replace(0, np.nan)
    out["vwap_dist_pct"] = b["close"] / vwap - 1
    out["vwap_slope"] = vwap / vwap.groupby(day).shift(cfg["vwap_slope_bars"]) - 1

    # ---- Opening range (known only once the window has closed)
    prev = None
    if prev_levels is not None and len(prev_levels):
        prev = out[["symbol", "date"]].merge(
            prev_levels.rename(columns={"session_date": "date"}), on=["symbol", "date"], how="left")
        atr = prev["atr14"].values
    else:
        atr = np.full(len(out), np.nan)
    lb = cfg["tod_volume_lookback_days"]
    for m in cfg["orb_minutes"]:
        win_end = t_open + pd.Timedelta(minutes=m)
        in_win = b["bar_start"] < win_end
        hi = b["high"].where(in_win).groupby(day).transform("max")
        lo = b["low"].where(in_win).groupby(day).transform("min")
        # auction bar excluded: its volume differs by vendor (Yahoo 0, live feed = auction print)
        vol_win = b["volume"].where(in_win & ~b["flag_open_auction"], 0.0).groupby(day).transform("sum")
        known = b["bar_end"] >= win_end
        hi, lo = hi.where(known), lo.where(known)
        out[f"orb{m}_high"], out[f"orb{m}_low"] = hi, lo
        out[f"orb{m}_mid"] = (hi + lo) / 2
        out[f"orb{m}_width_atr"] = (hi - lo) / atr
        out[f"orb{m}_dist_high_atr"] = (b["close"] - hi) / atr
        out[f"orb{m}_dist_low_atr"] = (b["close"] - lo) / atr
        out[f"orb{m}_state"] = np.select([b["close"] > hi, b["close"] < lo], [1.0, -1.0], 0.0)
        out.loc[~known, f"orb{m}_state"] = np.nan
        # opening-window volume vs the previous `lb` sessions' opening windows
        dv = pd.DataFrame({"symbol": b["symbol"], "date": b["date"], "v": vol_win}).drop_duplicates(["symbol", "date"])
        # window-local mean (bit-identical whatever history precedes it: chunked / live builds)
        dv["avg_prev"] = g_roll_exact(dv.groupby("symbol")["v"].shift(1), dv["symbol"], lb, "mean", min_periods=5)
        rel = out[["symbol", "date"]].merge(dv, on=["symbol", "date"], how="left")
        out[f"orb{m}_rel_volume"] = (rel["v"] / rel["avg_prev"]).where(known.values).values

    # ---- microstructure
    rng = (b["high"] - b["low"]).replace(0, np.nan)
    clv = ((b["close"] - b["low"]) / rng).fillna(0.5)
    out["clv"] = clv
    flow = (2 * clv - 1) * v
    w = cfg["flow_window_bars"]
    num = flow.groupby(day).transform(lambda x: x.rolling(w, min_periods=1).sum())
    den = v.groupby(day).transform(lambda x: x.rolling(w, min_periods=1).sum())
    out["flow_imbalance"] = num / den.replace(0, np.nan)
    out["bar_ret"] = np.log(b["close"]).groupby(day).diff()
    out["ret_since_open"] = np.log(b["close"] / b.groupby(day)["open"].transform("first"))

    # ---- bar volume vs the same clock slot over the previous `lb` sessions (volume-spike rules)
    slot = b["bar_start"].dt.strftime("%H:%M")
    vq = b["volume"].where(b["usable"] & ~b["flag_open_auction"]).astype(float)
    key = [b["symbol"], slot]
    base = g_roll_exact(vq.groupby(key).shift(1), b["symbol"] + "|" + slot, lb, "mean", min_periods=5)
    out["vol_tod_ratio"] = (vq / base.where(base > 0)).values
    # previous-session daily ATR (price units, same adjusted scale) and the raw-price factor
    out["atr_d"] = atr
    out["ca_cum"] = b["ca_cum"].values if "ca_cum" in b else 1.0

    # ---- distance to previous-session levels (pivots, CPR, 2-day range, swings, Fibonacci)
    if prev is not None:
        lvl_cols = [c for c in prev.columns if c.startswith("lvl_")]
        for c in lvl_cols:
            out[f"i_d_{c[4:]}_atr"] = (b["close"].values - prev[c].values) / atr
        out["gap_from_prev_close_atr"] = (b["close"].values - prev["close"].values) / atr
    out["usable"] = b["usable"].values
    return out
