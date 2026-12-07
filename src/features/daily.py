"""Group 1: daily price, volatility, trend (incl. EMA 50) and cross-sectional alpha.

Input: cleaned daily prices (Yahoo, reconciled with NSE). Output keyed (symbol, date) where
`date` is the as-of session: every value uses bars <= date only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.config import features_cfg, pipeline_cfg
from ..common.market import nifty50
from ._util import (LN2, g_ema, g_roll, g_shift, g_wilder, safe_div, true_range, xs_rank)


def _vol_estimators(df: pd.DataFrame, by: pd.Series, w: int) -> dict[str, pd.Series]:
    o, h, l, c = (np.log(df[x]) for x in ["open", "high", "low", "close"])
    pc = g_shift(c, by)
    hl = h - l
    park = np.sqrt(g_roll(hl ** 2, by, w) / (4 * LN2))
    gk_term = 0.5 * hl ** 2 - (2 * LN2 - 1) * (c - o) ** 2
    gk = np.sqrt(g_roll(gk_term, by, w).clip(lower=0))
    on = o - pc
    oc = c - o
    rs = (h - c) * (h - o) + (l - c) * (l - o)
    k = 0.34 / (1.34 + (w + 1) / (w - 1))
    yz = np.sqrt((g_roll(on, by, w, "var") + k * g_roll(oc, by, w, "var") + (1 - k) * g_roll(rs, by, w)).clip(lower=0))
    ann = np.sqrt(252)
    return {f"vol_park_{w}": park * ann, f"vol_gk_{w}": gk * ann, f"vol_yz_{w}": yz * ann}


def build(daily: pd.DataFrame) -> pd.DataFrame:
    cfg, pcfg = features_cfg()["daily"], pipeline_cfg()
    bench = pcfg["benchmark"]
    st = daily[daily["kind"] == "stock"].sort_values(["symbol", "date"]).reset_index(drop=True)
    by = st["symbol"]
    out = st[["symbol", "date", "open", "high", "low", "close", "volume"]].copy()
    lc = np.log(st["close"])

    for hz in cfg["return_horizons"]:
        out[f"ret_{hz}d"] = lc - g_shift(lc, by, hz)
    out["ret_gap"] = np.log(st["open"]) - g_shift(lc, by)
    out["ret_intraday"] = lc - np.log(st["open"])

    for w in cfg["vol_windows"]:
        for k, v in _vol_estimators(st, by, w).items():
            out[k] = v
    out["vol_of_vol"] = g_roll(out["vol_yz_20"], by, cfg["vol_of_vol_window"], "std")

    tr = true_range(st["high"], st["low"], g_shift(st["close"], by))
    out["atr14"] = g_wilder(tr, by, cfg["atr_window"])
    out["atr_pct"] = out["atr14"] / st["close"]

    # Trend / EMAs (EMA 50 explicitly requested: distance, slope, regime, cross age)
    for w in cfg["ema_windows"]:
        ema = g_ema(st["close"], by, w)
        out[f"ema{w}"] = ema
        out[f"dist_ema{w}"] = st["close"] / ema - 1
    out["ema50_slope_5d"] = out["ema50"] / g_shift(out["ema50"], by, 5) - 1
    out["above_ema50"] = (st["close"] > out["ema50"]).astype(float).where(out["ema50"].notna())
    cross = np.sign(out["ema20"] - out["ema50"])
    flip = (cross != g_shift(cross, by)).astype(int)
    out["ema20_50_state"] = cross
    out["days_since_ema20_50_cross"] = flip.groupby([by, flip.groupby(by).cumsum()]).cumcount()
    out.loc[out["ema50"].isna(), "days_since_ema20_50_cross"] = np.nan

    w52 = cfg["high_52w_window"]
    out["dist_52w_high"] = st["close"] / g_roll(st["high"], by, w52, "max", min_periods=120) - 1
    out["dist_52w_low"] = st["close"] / g_roll(st["low"], by, w52, "min", min_periods=120) - 1

    # Relative strength & beta-adjusted alpha vs benchmark (beta from window ending t-1)
    b = daily[daily["symbol"] == bench].set_index("date")["close"].sort_index()
    bret = np.log(b).diff()
    out["bench_ret_1d"] = out["date"].map(bret)
    for hz in (21, 63):
        out[f"rs_{hz}d"] = out[f"ret_{hz}d"] - out["date"].map(np.log(b).diff(hz))
    # pairwise-complete: weekend special sessions exist for stocks (bhavcopy) but not in
    # Yahoo's index series, so a strict window would blank 60 days after each one
    ok = out["ret_1d"].notna() & out["bench_ret_1d"].notna()
    r, rb = out["ret_1d"].where(ok), out["bench_ret_1d"].where(ok)
    bw, aw = cfg["beta_window"], cfg["alpha_window"]
    mp = int(0.8 * bw)
    cov = g_roll(r * rb, by, bw, min_periods=mp) - g_roll(r, by, bw, min_periods=mp) * g_roll(rb, by, bw, min_periods=mp)
    var = g_roll(rb * rb, by, bw, min_periods=mp) - g_roll(rb, by, bw, min_periods=mp) ** 2
    out["beta_60d"] = safe_div(cov, var)
    resid = r - g_shift(out["beta_60d"], by) * rb
    out["alpha_20d"] = g_roll(resid, by, aw, "sum", min_periods=int(0.8 * aw))

    # Sector context (industry -> sector index from config)
    ind = nifty50().set_index("symbol")["industry"]
    smap = pcfg.get("sector_index_map", {})
    sec_ret = {}
    for idx in set(smap.values()):
        s = daily[daily["symbol"] == idx].set_index("date")["close"].sort_index()
        if len(s):
            sec_ret[idx] = np.log(s).diff(5)
    sector = out["symbol"].map(ind).map(smap)
    out["sector_ret_5d"] = [sec_ret[s].get(d, np.nan) if s in sec_ret else np.nan
                            for s, d in zip(sector, out["date"])]
    out["rs_sector_5d"] = out["ret_5d"] - out["sector_ret_5d"]

    # Volume
    out["volume_z20"] = safe_div(st["volume"] - g_roll(st["volume"], by, 20), g_roll(st["volume"], by, 20, "std"))

    for col in ["ret_1d", "ret_5d", "ret_21d", "ret_63d", "rs_21d", "alpha_20d", "dist_ema50",
                "dist_52w_high", "vol_yz_20", "volume_z20"]:
        out[f"{col}_xrank"] = xs_rank(out, col)
    return out


def market_block(daily: pd.DataFrame) -> pd.DataFrame:
    """Market-wide daily context keyed by date: Nifty trend, India VIX regime."""
    pcfg = pipeline_cfg()
    piv = daily[daily["kind"] == "index"].pivot(index="date", columns="symbol", values="close").sort_index()
    out = pd.DataFrame(index=piv.index)
    n = np.log(piv[pcfg["benchmark"]])
    out["mkt_ret_1d"], out["mkt_ret_5d"], out["mkt_ret_21d"] = n.diff(), n.diff(5), n.diff(21)
    out["mkt_dist_ema50"] = piv[pcfg["benchmark"]] / piv[pcfg["benchmark"]].ewm(span=50, adjust=False, min_periods=50).mean() - 1
    out["mkt_rvol_20"] = n.diff().rolling(20).std() * np.sqrt(252)
    if "INDIAVIX" in piv:
        v = piv["INDIAVIX"]
        out["vix"] = v
        out["vix_chg_1d"] = np.log(v).diff()
        out["vix_pct_252"] = v.rolling(252, min_periods=120).rank(pct=True)
    if "BANKNIFTY" in piv:
        out["banknifty_rs_5d"] = np.log(piv["BANKNIFTY"]).diff(5) - out["mkt_ret_5d"]
    return out.reset_index()
