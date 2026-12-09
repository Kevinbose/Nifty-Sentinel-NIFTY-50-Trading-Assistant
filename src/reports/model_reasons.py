"""Plain-English "Why" lines for a model signal (fixed templates, no AI-written text).

The model's TreeSHAP contributions say WHICH inputs pushed this bar's probability up or down; the
templates below say WHAT each input currently shows ("15-min trend up", "38 of 50 stocks above their
VWAP"). Supporting inputs get ✅, the strongest opposing one gets ⚠️. Note: these explain what the
model used, not what will cause the move.
"""
from __future__ import annotations

import numpy as np

from .signal_card import reasons_cfg

TF = {"m_": ("5-min", 5), "t15_": ("15-min", 15), "t60_": ("1-hour", 60)}
PATTERN = {"c_pin": ("hammer (buyers rejected the low)", "shooting star (sellers rejected the high)"),
           "c_engulf": ("bullish engulfing candle", "bearish engulfing candle"),
           "c_outside": ("bullish outside bar", "bearish outside bar"),
           "c_star": ("morning star (3-candle reversal up)", "evening star (3-candle reversal down)"),
           "c_three": ("three rising candles in a row", "three falling candles in a row"),
           "c_marubozu": ("strong full-body green candle", "strong full-body red candle"),
           "c_harami": ("bullish harami (selling paused)", "bearish harami (buying paused)"),
           "c_pierce": ("piercing candle (buyers took back half the drop)", "dark-cloud candle (sellers took back half the rise)"),
           "c_tweezer": ("tweezer bottom (same low held twice)", "tweezer top (same high held twice)"),
           "c_at_level": ("reversal-up candle right at a key level", "reversal-down candle right at a key level")}
LEVEL = {"prev_high": "yesterday's high", "prev_low": "yesterday's low", "prev_close": "yesterday's close",
         "2d_high": "the 2-day high", "2d_low": "the 2-day low", "5d_high": "the 5-day high", "5d_low": "the 5-day low",
         "pivot": "today's pivot", "r1": "R1", "s1": "S1", "r2": "R2", "s2": "S2", "cpr_bc": "the CPR bottom",
         "cpr_tc": "the CPR top", "cam_h3": "Camarilla H3", "cam_l3": "Camarilla L3", "swing_res": "swing resistance",
         "swing_sup": "swing support"}


def describe(name: str, v: float, f: dict) -> str | None:
    """Sentence for feature `name` at value v (None = not worth saying, e.g. an absent pattern)."""
    if v is None or not np.isfinite(v):
        return None
    atr = f.get("atr_d") or np.nan
    pts = v * atr if np.isfinite(atr) else np.nan
    rc = reasons_cfg()
    for c in rc["context"]:
        if c["feature"] == name:
            hi = v >= (c["hi"] + c["lo"]) / 2
            bull = (not hi) if c.get("invert") else hi
            val = f"{abs(v) * 100:.1f}%" if c["fmt"] == "pct" else f"{abs(v):,.0f}"
            return (c["bull"] if bull else c["bear"]).format(v=val)
    for pre, (lab, mins) in TF.items():
        if not name.startswith(pre):
            continue
        k = name[len(pre):]
        if k.startswith("ret_"):
            n = int(k[4:]) * mins
            span = f"{n} min" if n < 60 else f"{n // 60} h"
            return f"Nifty {'rose' if v > 0 else 'fell'} {abs(pts):,.0f} pts over the last {span}"
        if k == "rsi14":
            return (f"{lab} momentum strong (RSI {v:.0f})" if v >= 60 else f"{lab} momentum weak (RSI {v:.0f})"
                    if v <= 40 else f"{lab} momentum neutral (RSI {v:.0f})")
        if k == "ema9_21":
            return f"{lab} trend {'up' if v > 0 else 'down'} (fast average {'above' if v > 0 else 'below'} slow)"
        if k in ("ema9_dist", "ema21_dist"):
            return f"Price {abs(pts):,.0f} pts {'above' if v > 0 else 'below'} its {lab} {k[3:5]}-bar average"
        if k == "ema9_slope":
            return f"{lab} average {'rising' if v > 0 else 'falling'}"
        if k == "adx14":
            return f"{lab} trend {'strong' if v >= 25 else 'weak / choppy'} (ADX {v:.0f})"
        if k == "di_diff":
            return f"{'Buyers' if v > 0 else 'Sellers'} in control on the {lab} chart"
        if k in ("hh6", "ll6"):
            return f"{v:.0f} of the last 6 {lab} candles made {'higher highs' if k == 'hh6' else 'lower lows'}"
        if k == "pos12":
            return f"Price in the {'top' if v >= 0.5 else 'bottom'} {abs(v - (1 if v >= .5 else 0)) * 100:.0f}% of its recent {lab} range"
        if k == "day_pos":
            return f"Nifty in the {'upper' if v >= .5 else 'lower'} part of today's range ({v * 100:.0f}%)"
        if k == "dist_day_high":
            return f"{pts:,.0f} pts below today's high"
        if k == "dist_day_low":
            return f"{pts:,.0f} pts above today's low"
        if k == "day_range":
            return f"Today's range so far {pts:,.0f} pts"
        if k == "first30_ret":
            return f"First 30 minutes were {'up' if v > 0 else 'down'} {abs(pts):,.0f} pts"
        if k == "rv12":
            return f"Short-term volatility {'high' if v > 1 else 'low'}"
        if k == "ret_24":
            return f"Nifty {'rose' if v > 0 else 'fell'} {abs(pts):,.0f} pts over the last 2 h"
    if name in PATTERN:
        if v == 0:
            return None
        return PATTERN[name][0 if v > 0 else 1].capitalize()
    if name.startswith("pat_"):
        if v == 0:
            return None
        rule = rc["rule_names"].get(name[4:], name[4:])
        return f"{rule} setup ({'up' if v > 0 else 'down'})"
    if name.startswith("i_d_") and name.endswith("_atr"):
        lv = name[4:-4]
        return f"Price {abs(pts):,.0f} pts {'above' if v > 0 else 'below'} {LEVEL.get(lv, lv.replace('_', ' '))}"
    if name == "vwap_z":
        return f"Price {'above' if v > 0 else 'below'} the day's average price (VWAP), {abs(v):.1f} bands away"
    if name.startswith("b_"):
        what = {"up": "share of stocks up", "above": "share of stocks above their VWAP", "heavy": "heavyweights",
                "vix": "VIX"}[name.split("_")[1]]
        mins = 5 if name.endswith("1") else 15
        return f"{what.capitalize()} {'rising' if v > 0 else 'falling'} over the last {mins} min"
    if name in ("ctx_vix", "nx_vix"):
        return f"VIX at {v:.1f}"
    if name == "ctx_days_to_expiry":
        return "Expiry day" if v == 0 else f"{v:.0f} days to expiry"
    if name in ("minutes_since_open", "k_min_to_close"):
        m = int(9 * 60 + 15 + v) if name == "minutes_since_open" else int(15 * 60 + 30 - v)
        return f"Time of day ({m // 60:02d}:{m % 60:02d})"
    if name == "k_dow":
        return "Day of the week"
    if name.startswith("orb") and "state" in name:
        return f"Price {'above' if v > 0 else 'below' if v < 0 else 'inside'} the opening range"
    return None


def model_reasons(contrib: dict[str, float], feats: dict, k: int = 3) -> list[str]:
    """contrib: feature -> SHAP log-odds for THIS side's model. Top supporting + 1 opposing."""
    items = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))
    sup, opp, seen = [], [], set()
    for name, c in items:
        t = describe(name, feats.get(name), feats)
        if not t or t in seen:
            continue
        seen.add(t)
        (sup if c > 0 else opp).append(t)
        if len(sup) >= k and opp:
            break
    out = ["✅ " + t for t in sup[:k]]
    if opp:
        out.append("⚠️ " + opp[0])
    return out


def patterns_seen(feats: dict, side: int) -> list[str]:
    """Active candle / setup flags pointing the same way as the signal."""
    out = []
    for name, (bull, bear) in PATTERN.items():
        v = feats.get(name)
        if v is not None and np.isfinite(v) and v != 0 and np.sign(v) == side:
            out.append(bull if side > 0 else bear)
    names = reasons_cfg()["rule_names"]
    for k, v in feats.items():
        if k.startswith("pat_") and v is not None and np.isfinite(v) and np.sign(v) == side:
            out.append(names.get(k[4:], k[4:]))
    return out
