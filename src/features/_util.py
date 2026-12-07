"""Vectorised, strictly backward-looking helpers. Nothing here may look at row t+1.

All rolling ops are trailing windows (`min_periods` = window unless stated), EMAs are
recursive (adjust=False), and grouped ops never cross symbol (or session) boundaries.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LN2 = np.log(2.0)


def g_roll(s: pd.Series, by: pd.Series | list, window: int, fn: str = "mean",
           min_periods: int | None = None) -> pd.Series:
    mp = window if min_periods is None else min_periods
    return s.groupby(by).transform(lambda x: getattr(x.rolling(window, min_periods=mp), fn)())


def g_shift(s: pd.Series, by, n: int = 1) -> pd.Series:
    return s.groupby(by).shift(n)


def g_ema(s: pd.Series, by, span: int) -> pd.Series:
    return s.groupby(by).transform(lambda x: x.ewm(span=span, adjust=False, min_periods=span).mean())


def g_wilder(s: pd.Series, by, n: int) -> pd.Series:
    return s.groupby(by).transform(lambda x: x.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean())


def true_range(h: pd.Series, l: pd.Series, prev_c: pd.Series) -> pd.Series:
    return pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)


def rsi(close: pd.Series, by, n: int) -> pd.Series:
    d = close.groupby(by).diff()
    up = g_wilder(d.clip(lower=0), by, n)
    dn = g_wilder((-d).clip(lower=0), by, n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def zscore(s: pd.Series, by, window: int) -> pd.Series:
    m = g_roll(s, by, window, "mean")
    sd = g_roll(s, by, window, "std")
    return (s - m) / sd.replace(0, np.nan)


def xs_rank(df: pd.DataFrame, col: str, by: str = "date") -> pd.Series:
    """Cross-sectional percentile rank within the same timestamp (no time leakage)."""
    return df.groupby(by)[col].rank(pct=True)


def safe_div(a, b):
    b = b.replace(0, np.nan) if isinstance(b, pd.Series) else (np.nan if b == 0 else b)
    return a / b


def efficiency_ratio(close: pd.Series, by, n: int) -> pd.Series:
    change = (close - g_shift(close, by, n)).abs()
    path = g_roll(close.groupby(by).diff().abs(), by, n, "sum")
    return safe_div(change, path)


def g_roll_exact(s: pd.Series, by, window: int, fn: str = "mean", min_periods: int = 1) -> pd.Series:
    """Rolling mean/std computed from each window's own values only (two-pass, ddof=1).

    pandas' rolling var/std uses an add/remove accumulator, so the last digits depend on how
    much history precedes the window; live (short history) and offline (full history) would
    then differ by ~1e-15. Used where training/serving bit-parity matters."""
    def one(x: pd.Series) -> pd.Series:
        v = x.to_numpy(dtype=float)
        out = np.full(len(v), np.nan)
        for t in range(len(v)):
            w = v[max(0, t - window + 1):t + 1]
            w = w[~np.isnan(w)]
            if len(w) >= max(min_periods, 2 if fn == "std" else 1):
                out[t] = w.mean() if fn == "mean" else w.std(ddof=1)
        return pd.Series(out, index=x.index)
    return s.groupby(by, group_keys=False).apply(one)
