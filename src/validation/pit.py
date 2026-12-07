"""Point-in-time (leakage) harness used by tests/test_pit_leakage.py.

Idea: every input row carries `available_at` (the IST instant the value became knowable).
If we scramble every value that became available AFTER a decision instant, every feature row
whose own decision instant is at/before it must stay bit-identical. Any difference is a leak
(rolling window looking forward, full-sample normalisation, bad join, etc.).

Decision instants
  Track A daily row (asof T, session S): used at S 09:15 IST -> may see available_at < S 09:15.
  Track A hourly row / Track B row: used at its own available_at (bar end).
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

KEY_LIKE = {"year", "exp_rank", "dte", "StrkPric", "interval", "weekday", "NewBrdLotQty"}


def _perturb_frame(df: pd.DataFrame, cutoff: pd.Timestamp, rng: np.random.Generator,
                   time_col: str = "available_at") -> pd.DataFrame:
    df = df.copy()
    fut = (df[time_col] >= cutoff).to_numpy()
    if not fut.any():
        return df
    for c in df.columns:
        if c in KEY_LIKE or c == time_col or not pd.api.types.is_numeric_dtype(df[c]) or df[c].dtype == bool:
            continue
        x = df[c].to_numpy(dtype=float, copy=True)
        noise = np.exp(rng.normal(0.0, 0.3, size=fut.sum()))
        x[fut] = x[fut] * noise + rng.normal(0.0, 1.0, size=fut.sum())
        df[c] = x
    return df


def perturb_after(inp: dict, cutoff: pd.Timestamp, seed: int = 7) -> dict:
    """Return a deep copy of the builder inputs with every value known at/after `cutoff` scrambled."""
    rng = np.random.default_rng(seed)
    out = copy.copy(inp)
    for k in ("daily", "bhav", "hourly_bars", "intraday_bars"):
        if k in inp:
            out[k] = _perturb_frame(inp[k], cutoff, rng)
    out["fno"] = {k: _perturb_frame(v, cutoff, rng) for k, v in inp["fno"].items()}
    return out


def subset_inputs(inp: dict, symbols: list[str], n_breadth: int = 300, seed: int = 0) -> dict:
    """Shrink inputs for a fast test: a few stocks (+ all indices/global series) and a random
    breadth sample. Builders are called unchanged on the subset."""
    rng = np.random.default_rng(seed)
    d = inp["daily"]
    keep_daily = (d["kind"] != "stock") | d["symbol"].isin(symbols)
    others = [s for s in inp["bhav"]["symbol"].unique() if s not in symbols]
    sample = set(rng.choice(others, size=min(n_breadth, len(others)), replace=False)) | set(symbols)
    idx_und = {"NIFTY", "BANKNIFTY", "FINNIFTY"}
    out = {"daily": d[keep_daily].reset_index(drop=True),
           "bhav": inp["bhav"][inp["bhav"]["symbol"].isin(sample)].reset_index(drop=True),
           "fno": {k: v[v["underlying"].isin(set(symbols) | idx_und)].reset_index(drop=True)
                   for k, v in inp["fno"].items()}}
    for k in ("hourly_bars", "intraday_bars"):
        if k in inp:
            b = inp[k]
            out[k] = b[b["symbol"].isin(symbols) | (b["kind"] != "stock")].reset_index(drop=True)
    return out


def diff_columns(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, int]:
    """Columns whose values differ (NaN == NaN), with the count of differing rows."""
    assert list(a.columns) == list(b.columns), "column sets differ"
    assert len(a) == len(b), f"row counts differ: {len(a)} vs {len(b)}"
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    bad = {}
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_float_dtype(x) or pd.api.types.is_float_dtype(y):
            xv, yv = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
            neq = ~((xv == yv) | (np.isnan(xv) & np.isnan(yv)))
        else:
            neq = ~((x == y) | (x.isna() & y.isna())).to_numpy()
        if neq.any():
            bad[c] = int(neq.sum())
    return bad
