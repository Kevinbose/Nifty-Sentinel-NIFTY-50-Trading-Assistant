"""Group 4: global macro & overnight lead features, keyed by the NSE session they feed.

For NSE session D we take, per global series, the latest daily bar whose `available_at`
(exchange close converted to IST) is strictly before D 09:15 IST. US closes of D-1 (~01:30-
02:30 IST on D) qualify; Nikkei/Hang Seng of D do not (they close after NSE opens).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.config import features_cfg, pipeline_cfg
from ..common.market import at_time


def build(daily: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    cfg, pcfg = features_cfg()["macro"], pipeline_cfg()
    w = cfg["vol_shock_window"]
    sess = pd.DataFrame({"session_date": sessions})
    sess["t_open"] = at_time(sess["session_date"], pcfg["session"]["open"])
    out = sess.copy()
    for name, meta in pcfg["global_series"].items():
        g = daily[daily["symbol"] == name].sort_values("date")
        if g.empty:
            continue
        x = g["close"]
        lx = np.log(x.where(x > 0))  # WTI settled negative on 2020-04-20: no log return there
        ret = x.diff() if meta.get("level_series") else lx.diff()
        f = pd.DataFrame({"available_at": g["available_at"].reset_index(drop=True),
                          f"{name}_ret": ret.values,
                          f"{name}_ret_5d": (x.diff(5) if meta.get("level_series") else lx.diff(5)).values})
        sd = pd.Series(ret.values).rolling(w).std()
        f[f"{name}_shock"] = (pd.Series(ret.values).abs() / sd).values
        f = f.dropna(subset=[f"{name}_ret"]).sort_values("available_at")
        out = pd.merge_asof(out.sort_values("t_open"), f, left_on="t_open", right_on="available_at",
                            direction="backward", allow_exact_matches=False).drop(columns="available_at")
    # Nifty opening gap vs S&P overnight return: correlation uses sessions <= D-1 only
    n = daily[daily["symbol"] == pcfg["benchmark"]].set_index("date").sort_index()
    gap = np.log(n["open"] / n["close"].shift())
    out["nifty_gap"] = out["session_date"].map(gap)
    if "SP500_ret" in out:
        c = out["nifty_gap"].rolling(cfg["corr_window"], min_periods=15).corr(out["SP500_ret"])
        out["corr_gap_sp500_20d"] = c.shift(1)
    us = [c for c in ["SP500_ret", "NASDAQ_ret", "DOW_ret"] if c in out]
    out["us_overnight_mean"] = out[us].mean(axis=1) if us else np.nan
    return out.drop(columns=["t_open", "nifty_gap"]).sort_values("session_date").reset_index(drop=True)
