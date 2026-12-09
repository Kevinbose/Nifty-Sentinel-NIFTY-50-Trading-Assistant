"""Candlestick patterns on 5-minute bars, as model FEATURES (never as triggers).

Each pattern column is +1 (bullish), -1 (bearish) or 0. Multi-bar patterns only look at earlier
bars of the SAME session, so the first bars of a day cannot borrow yesterday's candles. Pure pandas
(no TA-Lib install needed); definitions follow the common textbook versions (Nison; TA-Lib docs).

Research note: candlestick patterns alone show little or no edge after costs (Marshall, Young &
Rose 2006; Duvinage et al. 2013, 5-min DJIA). They are inputs the model may use or ignore.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PATTERNS = ["c_doji", "c_pin", "c_engulf", "c_inside", "c_outside", "c_star", "c_three", "c_marubozu",
            "c_harami", "c_pierce", "c_tweezer"]


def _sh(s: pd.Series, day: pd.Series, n: int = 1) -> pd.Series:
    return s.groupby(day).shift(n)


def candle_features(b: pd.DataFrame) -> pd.DataFrame:
    """b: one symbol's bars sorted by bar_start with open/high/low/close/date. Returns a frame
    aligned to b.index with shape fractions + pattern flags + `c_bull_score` / `c_bear_score`."""
    o, h, l, c, day = b["open"], b["high"], b["low"], b["close"], b["date"]
    rng = (h - l).where(h > l, np.nan)
    body = c - o
    ab = body.abs()
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    up, dn = body > 0, body < 0
    avg_rng = rng.groupby(day).transform(lambda s: s.rolling(12, min_periods=3).mean().shift(1))
    big = ab > 0.5 * rng
    out = pd.DataFrame(index=b.index)
    out["c_body_frac"] = (body / rng).fillna(0.0)
    out["c_upper_frac"] = (upper / rng).fillna(0.0)
    out["c_lower_frac"] = (lower / rng).fillna(0.0)
    out["c_range_rel"] = (rng / avg_rng).replace([np.inf, -np.inf], np.nan)

    p = {k: _sh(v, day) for k, v in {"o": o, "h": h, "l": l, "c": c, "body": body, "rng": rng}.items()}
    pab, pup, pdn = p["body"].abs(), p["body"] > 0, p["body"] < 0
    prior_fall = c.shift(1) < c.shift(4)                        # short-term context for hammer / star
    prior_rise = c.shift(1) > c.shift(4)

    flag = {}
    flag["c_doji"] = (ab <= 0.1 * rng).astype(float)
    hammer = (lower >= 2 * ab) & (upper <= 0.25 * rng) & prior_fall
    shooting = (upper >= 2 * ab) & (lower <= 0.25 * rng) & prior_rise
    flag["c_pin"] = hammer.astype(float) - shooting.astype(float)
    bull_eng = pdn & up & (o <= p["c"]) & (c >= p["o"]) & (ab > pab)
    bear_eng = pup & dn & (o >= p["c"]) & (c <= p["o"]) & (ab > pab)
    flag["c_engulf"] = bull_eng.astype(float) - bear_eng.astype(float)
    flag["c_inside"] = ((h < p["h"]) & (l > p["l"])).astype(float)
    outside = (h > p["h"]) & (l < p["l"])
    flag["c_outside"] = np.where(outside, np.sign(body), 0.0)
    b2 = {k: _sh(v, day, 2) for k, v in {"o": o, "c": c, "body": body, "rng": rng}.items()}
    small1 = pab < 0.3 * p["rng"]
    morning = (b2["body"] < 0) & (b2["body"].abs() > 0.5 * b2["rng"]) & small1 & up & (c > (b2["o"] + b2["c"]) / 2)
    evening = (b2["body"] > 0) & (b2["body"].abs() > 0.5 * b2["rng"]) & small1 & dn & (c < (b2["o"] + b2["c"]) / 2)
    flag["c_star"] = morning.astype(float) - evening.astype(float)
    big1, big2 = pab > 0.5 * p["rng"], b2["body"].abs() > 0.5 * b2["rng"]
    soldiers = up & pup & (b2["body"] > 0) & (c > p["c"]) & (p["c"] > b2["c"]) & big & big1 & big2
    crows = dn & pdn & (b2["body"] < 0) & (c < p["c"]) & (p["c"] < b2["c"]) & big & big1 & big2
    flag["c_three"] = soldiers.astype(float) - crows.astype(float)
    flag["c_marubozu"] = np.where(ab >= 0.9 * rng, np.sign(body), 0.0)
    inside_body = (np.maximum(o, c) < np.maximum(p["o"], p["c"])) & (np.minimum(o, c) > np.minimum(p["o"], p["c"]))
    flag["c_harami"] = ((pdn & big1 & up & inside_body).astype(float)
                        - (pup & big1 & dn & inside_body).astype(float))
    mid = (p["o"] + p["c"]) / 2
    pierce = pdn & up & (o < p["l"]) & (c > mid) & (c < p["o"])
    cloud = pup & dn & (o > p["h"]) & (c < mid) & (c > p["o"])
    flag["c_pierce"] = pierce.astype(float) - cloud.astype(float)
    tol = 0.05 * avg_rng
    flag["c_tweezer"] = ((pdn & up & ((l - p["l"]).abs() <= tol)).astype(float)
                         - (pup & dn & ((h - p["h"]).abs() <= tol)).astype(float))
    for k in PATTERNS:
        out[k] = pd.Series(flag[k], index=b.index).fillna(0.0).astype(float)
    directional = [k for k in PATTERNS if k not in ("c_doji", "c_inside")]
    sig = out[directional]
    out["c_bull_score"] = (sig > 0).sum(axis=1).astype(float)
    out["c_bear_score"] = (sig < 0).sum(axis=1).astype(float)
    return out


def at_level(tb: pd.DataFrame, cand: pd.DataFrame, tol_atr: float = 0.10) -> pd.Series:
    """Net bullish (+) / bearish (-) pattern count on bars that sit within `tol_atr` daily ATR of
    session VWAP or a key prior-day level (a reversal candle at a level is what chart readers look for)."""
    lvl = [c for c in ("i_d_prev_high_atr", "i_d_prev_low_atr", "i_d_prev_close_atr", "i_d_pivot_atr",
                       "i_d_r1_atr", "i_d_s1_atr", "i_d_cam_h3_atr", "i_d_cam_l3_atr",
                       "i_d_swing_res_atr", "i_d_swing_sup_atr") if c in tb]
    d = tb[lvl].abs().min(axis=1) if lvl else pd.Series(np.inf, index=tb.index)
    if {"vwap", "atr_d"} <= set(tb.columns):
        d = np.minimum(d, ((tb["close"] - tb["vwap"]) / tb["atr_d"]).abs())
    near = (d <= tol_atr).fillna(False)
    return ((cand["c_bull_score"] - cand["c_bear_score"]) * near).astype(float)
