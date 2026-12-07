"""Group 2: NSE market breadth (all EQ/BE stocks) and delivery conviction (Nifty 50).

Inputs: cleaned bhavcopy (forward-adjusted, canonical symbols). Values are as-of the EOD
session `date` (published ~18:00 IST); Track A applies the 1-session lag via `session_date`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.config import features_cfg
from ._util import g_roll, safe_div, zscore


def breadth(bhav: pd.DataFrame) -> pd.DataFrame:
    cfg = features_cfg()["breadth"]
    b = bhav.sort_values(["symbol", "date"])
    by = b["symbol"]
    r = b["ret_1d"]
    day = pd.DataFrame({"date": b["date"], "adv": (r > 0).astype(int), "dec": (r < 0).astype(int),
                        "upvol": b["turnover_lacs"].where(r > 0, 0.0),
                        "dnvol": b["turnover_lacs"].where(r < 0, 0.0)})
    for w in cfg["sma_windows"]:
        sma = g_roll(b["close_adj"], by, w)
        day[f"above_sma{w}"] = (b["close_adj"] > sma).astype(float).where(sma.notna())
    hi20 = g_roll(b["high_adj"], by, 20, "max")
    lo20 = g_roll(b["low_adj"], by, 20, "min")
    day["new_high20"] = (b["high_adj"] >= hi20).astype(float).where(hi20.notna())
    day["new_low20"] = (b["low_adj"] <= lo20).astype(float).where(lo20.notna())
    g = day.groupby("date")
    out = pd.DataFrame({
        "breadth_adv": g["adv"].sum(), "breadth_dec": g["dec"].sum(),
        "breadth_pct_above_sma20": g["above_sma20"].mean(), "breadth_pct_above_sma50": g["above_sma50"].mean(),
        "breadth_upvol_dnvol": g["upvol"].sum() / g["dnvol"].sum().replace(0, np.nan),
        "breadth_new_high_low": (g["new_high20"].sum() - g["new_low20"].sum()) / g["new_high20"].count(),
    }).sort_index()
    out["breadth_ad_ratio"] = out["breadth_adv"] / out["breadth_dec"].replace(0, np.nan)
    net = (out["breadth_adv"] - out["breadth_dec"]) / (out["breadth_adv"] + out["breadth_dec"])
    out["breadth_net_adv"] = net
    out["breadth_mcclellan"] = (net.ewm(span=cfg["mcclellan_fast"], adjust=False).mean()
                                - net.ewm(span=cfg["mcclellan_slow"], adjust=False).mean())
    out["breadth_mcclellan_sum"] = out["breadth_mcclellan"].cumsum()
    return out.drop(columns=["breadth_adv", "breadth_dec"]).reset_index()


def delivery(bhav: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    cfg = features_cfg()["delivery"]
    w, band = cfg["z_window"], cfg["accumulation_return_band"]
    d = bhav[bhav["symbol"].isin(symbols) & (bhav["series"] == "EQ")].sort_values(["symbol", "date"]).copy()
    by = d["symbol"]
    out = d[["symbol", "date"]].copy()
    out["deliv_pct"] = d["deliv_pct"]
    out["deliv_missing"] = d["deliv_pct"].isna().astype(int)
    out["deliv_qty_z20"] = zscore(d["deliv_qty_adj"], by, w)
    out["deliv_pct_z20"] = zscore(d["deliv_pct"], by, w)
    out["deliv_pct_vs_median20"] = d["deliv_pct"] - g_roll(d["deliv_pct"], by, w, "median")
    ret_z = zscore(d["ret_1d"], by, w)
    out["price_delivery_divergence"] = out["deliv_pct_z20"] - ret_z
    high = out["deliv_pct_z20"] > 1
    # high delivery on flat/up day = absorption/accumulation; on a down day = distribution
    out["deliv_accumulation"] = (high & (d["ret_1d"] >= -band)).astype(int)
    out["deliv_distribution"] = (high & (d["ret_1d"] < -band)).astype(int)
    out["deliv_spike_2sd"] = (out["deliv_pct_z20"] > 2).astype(int)
    out["trades_z20"] = zscore(d["trades"].astype(float), by, w)
    avg_trade = safe_div(d["volume_adj"], d["trades"].astype(float))
    out["avg_trade_size_z20"] = zscore(avg_trade, by, w)  # institutional participation proxy
    out["turnover_z20"] = zscore(d["turnover_lacs"], by, w)
    return out
