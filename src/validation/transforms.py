"""Point-in-time normalisations recommended by the audit (all windows end at t, no full-sample stats).

rolling_z      (x_t - mean_{t-w+1..t}) / std_{t-w+1..t}, per symbol
rolling_winsor clip x_t to the [q_lo, q_hi] quantiles of x over the PREVIOUS w rows (t excluded)
"""
from __future__ import annotations

import pandas as pd


def rolling_z(s: pd.Series, by: pd.Series, window: int = 252, min_periods: int = 60) -> pd.Series:
    g = s.groupby(by)
    mu = g.transform(lambda x: x.rolling(window, min_periods=min_periods).mean())
    sd = g.transform(lambda x: x.rolling(window, min_periods=min_periods).std())
    return (s - mu) / sd.where(sd > 0)


def rolling_winsor(s: pd.Series, by: pd.Series, window: int = 252, lo: float = 0.01, hi: float = 0.99,
                   min_periods: int = 60) -> pd.Series:
    g = s.groupby(by)
    ql = g.transform(lambda x: x.rolling(window, min_periods=min_periods).quantile(lo).shift())
    qh = g.transform(lambda x: x.rolling(window, min_periods=min_periods).quantile(hi).shift())
    return s.clip(lower=ql, upper=qh)
