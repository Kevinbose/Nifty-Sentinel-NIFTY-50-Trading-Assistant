"""Group 7: support/resistance "bases", pivots, CPR, Fibonacci retracements.

Answers the "yesterday and day-before levels" requirement: every level is computed from
sessions <= the as-of date and stored as a PRICE, so Track B (and the live engine) can
measure the distance of the current intraday price to it. Track A additionally stores
ATR-normalised distances from the as-of close (stationary, model-ready).

Swing points use a k-bar fractal. A swing high at bar i needs k bars AFTER i to be
confirmed, so it only becomes usable at i+k. This is the classic look-ahead trap in S/R
code; here a swing is never visible before its confirmation bar.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from ..common.config import features_cfg

REDUNDANT_AT_CLOSE = {"r2", "s2", "cpr_bc", "cpr_tc", "cam_l3", "prev_close"}


def _pivots(h: pd.Series, l: pd.Series, c: pd.Series) -> dict[str, pd.Series]:
    p = (h + l + c) / 3
    rng = h - l
    bc = (h + l) / 2
    tc = 2 * p - bc
    return {"pivot": p, "r1": 2 * p - l, "s1": 2 * p - h, "r2": p + rng, "s2": p - rng,
            "cpr_bc": np.minimum(bc, tc), "cpr_tc": np.maximum(bc, tc),
            "cam_h3": c + rng * 1.1 / 4, "cam_l3": c - rng * 1.1 / 4}


def _swing_levels(h: np.ndarray, l: np.ndarray, c: np.ndarray, atr: np.ndarray, k: int,
                  lookback: int, zone: float) -> np.ndarray:
    """For each bar t: nearest confirmed swing resistance above / support below close[t],
    and the number of swing touches inside each zone (base strength)."""
    n = len(c)
    res = np.full((n, 4), np.nan)  # resistance, res_touches, support, sup_touches
    swings: deque[tuple[int, float]] = deque()   # (bar index, price) of confirmed swings
    for t in range(n):
        i = t - k                      # candidate confirmed at t (needs k bars after it)
        if i - k >= 0:
            if h[i] == h[i - k:t + 1].max():
                swings.append((i, h[i]))
            if l[i] == l[i - k:t + 1].min():
                swings.append((i, l[i]))
        while swings and swings[0][0] < t - lookback:
            swings.popleft()
        if np.isnan(atr[t]) or not swings:
            continue
        pts = np.fromiter((p for _, p in swings), float)
        if pts.size == 0:
            continue
        above, below = pts[pts > c[t]], pts[pts < c[t]]
        z = zone * atr[t]
        if above.size:
            r = above.min()
            res[t, 0], res[t, 1] = r, np.sum(np.abs(pts - r) <= z)
        if below.size:
            s = below.max()
            res[t, 2], res[t, 3] = s, np.sum(np.abs(pts - s) <= z)
    return res


def build(g1: pd.DataFrame) -> pd.DataFrame:
    """g1: Group-1 output (needs symbol, date, open/high/low/close, atr14)."""
    cfg = features_cfg()["levels"]
    d = g1.sort_values(["symbol", "date"]).reset_index(drop=True)
    by = d["symbol"]
    out = d[["symbol", "date"]].copy()
    h, l, c, atr = d["high"], d["low"], d["close"], d["atr14"]

    # yesterday (= as-of day) and day-before levels, weekly range
    out["lvl_prev_high"], out["lvl_prev_low"], out["lvl_prev_close"] = h, l, c
    out["lvl_2d_high"] = h.groupby(by).transform(lambda x: x.rolling(2).max())
    out["lvl_2d_low"] = l.groupby(by).transform(lambda x: x.rolling(2).min())
    out["lvl_5d_high"] = h.groupby(by).transform(lambda x: x.rolling(5).max())
    out["lvl_5d_low"] = l.groupby(by).transform(lambda x: x.rolling(5).min())
    for k, v in _pivots(h, l, c).items():
        out[f"lvl_{k}"] = v
    out["cpr_width_pct"] = (out["lvl_cpr_tc"] - out["lvl_cpr_bc"]) / out["lvl_pivot"]

    # swing-based support/resistance + base strength
    parts = []
    for _, g in d.groupby("symbol", sort=False):
        parts.append(_swing_levels(g["high"].values, g["low"].values, g["close"].values, g["atr14"].values,
                                   cfg["swing_k"], cfg["swing_lookback"], cfg["zone_atr_mult"]))
    sw = np.vstack(parts)
    out["lvl_swing_res"], out["swing_res_touches"] = sw[:, 0], sw[:, 1]
    out["lvl_swing_sup"], out["swing_sup_touches"] = sw[:, 2], sw[:, 3]

    # Fibonacci retracements of the trailing swing (no future bars)
    for lb in cfg["fib_lookbacks"]:
        hi = h.groupby(by).transform(lambda x: x.rolling(lb).max())
        lo = l.groupby(by).transform(lambda x: x.rolling(lb).min())
        pos_hi = h.groupby(by).transform(lambda x: x.rolling(lb).apply(np.argmax, raw=True))
        pos_lo = l.groupby(by).transform(lambda x: x.rolling(lb).apply(np.argmin, raw=True))
        up = pos_hi > pos_lo                      # swing low came first -> upswing, retrace down from high
        rng = hi - lo
        out[f"fib{lb}_dir"] = np.where(hi.isna(), np.nan, np.where(up, 1.0, -1.0))
        out[f"fib{lb}_pos"] = (c - lo) / rng.replace(0, np.nan)   # 0 = swing low, 1 = swing high
        dists = []
        for r in cfg["fib_ratios"]:
            lvl = np.where(up, hi - r * rng, lo + r * rng)
            out[f"lvl_fib{lb}_{int(r * 1000)}"] = lvl
            dists.append((c - lvl) / atr)
        dmat = np.column_stack(dists)
        nearest = np.nanargmin(np.where(np.isnan(dmat), np.inf, np.abs(dmat)), axis=1)
        out[f"fib{lb}_nearest_dist_atr"] = dmat[np.arange(len(dmat)), nearest]
        out[f"fib{lb}_nearest_ratio"] = np.array(cfg["fib_ratios"])[nearest]
        out.loc[hi.isna() | atr.isna(), [f"fib{lb}_nearest_dist_atr", f"fib{lb}_nearest_ratio"]] = np.nan

    # ATR-normalised distances of the as-of close to every level (model-ready, stationary).
    # Measured from the SAME close the levels are built from, several are exact linear copies:
    # R2-C = 2(R1-C), S2-C = 2(S1-C), CPR bands = 1.5x pivot distance, Cam L3 = -H3, prev_close = 0.
    # They are informative intraday (Track B / live, price has moved) but redundant here.
    for col in [x for x in out.columns if x.startswith("lvl_")]:
        if col[4:] in REDUNDANT_AT_CLOSE:
            continue
        out[f"d_{col[4:]}_atr"] = (c - out[col]) / atr
    return out
