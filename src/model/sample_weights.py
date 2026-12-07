"""Sample weights for overlapping labels (AFML ch. 4).

Concurrency c_t = number of labelled trades (all symbols) open during bar slot t, where a trade
occupies the bar slots from its entry bar to its exit bar inclusive. Average uniqueness of event i
    u_i = mean_{t in [t0_i, t1_i]} 1 / c_t.
Optional: x clipped |net return| (return attribution) and a linear time decay so the oldest
event weighs `time_decay_c` relative to the newest. `normalize` rescales a fold to mean 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _slots(ts: pd.Series, step_ns: int) -> np.ndarray:
    return (ts.astype("int64").to_numpy() // step_ns).astype(np.int64)


def average_uniqueness(events: pd.DataFrame, step: str = "5min") -> np.ndarray:
    step_ns = int(pd.Timedelta(step).value)
    s0 = _slots(events["entry_time"], step_ns)                 # entry bar slot (bar_start)
    s1 = _slots(events["exit_time"], step_ns) - 1               # exit bar slot (bar_end - 1 step)
    s1 = np.maximum(s1, s0)
    base = s0.min()
    a0, a1 = s0 - base, s1 - base
    size = int(a1.max()) + 2
    diff = np.zeros(size, dtype=np.int64)
    np.add.at(diff, a0, 1)
    np.add.at(diff, a1 + 1, -1)
    conc = np.cumsum(diff)[:-1]
    inv = np.where(conc > 0, 1.0 / np.maximum(conc, 1), 0.0)
    cs = np.concatenate([[0.0], np.cumsum(inv)])
    return (cs[a1 + 1] - cs[a0]) / (a1 - a0 + 1)


def concurrency(events: pd.DataFrame, step: str = "5min") -> pd.Series:
    """c_t on every occupied slot (for reports)."""
    step_ns = int(pd.Timedelta(step).value)
    s0 = _slots(events["entry_time"], step_ns)
    s1 = np.maximum(_slots(events["exit_time"], step_ns) - 1, s0)
    c = pd.Series(0, index=np.arange(s0.min(), s1.max() + 1))
    for a, b in zip(s0, s1):
        c.loc[a:b] += 1
    return c


def sample_weights(events: pd.DataFrame, wcfg: dict, step: str = "5min") -> np.ndarray:
    w = average_uniqueness(events, step) if wcfg.get("uniqueness", True) else np.ones(len(events))
    if wcfg.get("return_attribution"):
        r = events["net_ret"].abs().to_numpy()
        w = w * np.minimum(r, np.nanquantile(r, wcfg.get("return_clip_q", 0.95)))
    c = wcfg.get("time_decay_c", 1.0)
    if c != 1.0 and len(events) > 1:
        t = events["entry_time"].astype("int64").to_numpy().astype(float)
        x = (t - t.min()) / max(t.max() - t.min(), 1.0)
        w = w * (c + (1 - c) * x)
    return w


def normalize(w: np.ndarray) -> np.ndarray:
    m = np.mean(w)
    return w / m if m > 0 else np.ones_like(w)
