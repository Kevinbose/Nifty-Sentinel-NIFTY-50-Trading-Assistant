"""Leak-free validation splits over labelled events (AFML ch. 7, 12).

Everything is split on TRADING DAYS, never on rows, so all symbols of a session move together.
    holdout_split   last `holdout_frac` of days -> locked vault (never seen by any fitting step)
    walk_forward    expanding train window, contiguous test blocks after `min_train_days`
    cpcv            N day-groups, every C(N, k) choice of k test groups -> phi = k/N * C(N,k) paths
    purge           drop training events whose [entry_time, exit_time] overlaps a test block's span
    embargo         drop training events starting within `embargo_days` sessions AFTER a test block
                    (daily context features of day d+1 already contain day d's move)
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd


@dataclass
class Split:
    train: np.ndarray          # positional indices into the events frame
    test: np.ndarray
    test_groups: tuple = ()


def trading_days(events: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(pd.to_datetime(events["date"]).unique()))


def holdout_split(events: pd.DataFrame, frac: float) -> tuple[np.ndarray, np.ndarray]:
    days = trading_days(events)
    n_hold = int(np.floor(len(days) * frac))
    cut = days[len(days) - n_hold] if n_hold > 0 else days[-1] + pd.Timedelta(days=1)
    d = pd.to_datetime(events["date"]).to_numpy()
    return np.flatnonzero(d < cut), np.flatnonzero(d >= cut)


def _blocks(days: pd.DatetimeIndex, test_days: pd.DatetimeIndex) -> list[pd.DatetimeIndex]:
    """Contiguous runs (in trading-day order) of the test days."""
    pos = np.sort(days.get_indexer(test_days))
    runs = np.split(pos, np.flatnonzero(np.diff(pos) > 1) + 1)
    return [days[r] for r in runs if len(r)]


def purge_embargo(events: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray,
                  embargo_days: int, days: pd.DatetimeIndex | None = None) -> np.ndarray:
    days = trading_days(events) if days is None else days
    d = pd.to_datetime(events["date"]).to_numpy()
    t0 = events["entry_time"].astype("int64").to_numpy()
    t1 = events["exit_time"].astype("int64").to_numpy()
    keep = np.ones(len(train_idx), dtype=bool)
    tr_d, tr_t0, tr_t1 = d[train_idx], t0[train_idx], t1[train_idx]
    test_days = pd.DatetimeIndex(np.unique(d[test_idx]))
    for blk in _blocks(days, test_days):
        in_blk = np.isin(d[test_idx], blk.to_numpy())
        lo, hi = t0[test_idx][in_blk].min(), t1[test_idx][in_blk].max()
        keep &= ~((tr_t1 >= lo) & (tr_t0 <= hi))                       # purge overlap
        if embargo_days > 0:
            j = days.get_loc(blk[-1])
            emb = days[j + 1:j + 1 + embargo_days]
            keep &= ~np.isin(tr_d, emb.to_numpy())                     # embargo after the block
    return train_idx[keep]


def walk_forward(events: pd.DataFrame, n_folds: int, min_train_days: int, embargo_days: int = 0) -> list[Split]:
    days = trading_days(events)
    d = pd.to_datetime(events["date"]).to_numpy()
    rest = days[min_train_days:]
    if len(rest) < n_folds:
        raise ValueError(f"only {len(days)} days: cannot make {n_folds} walk-forward folds after {min_train_days} train days")
    out = []
    for blk in np.array_split(rest, n_folds):
        test = np.flatnonzero(np.isin(d, blk.to_numpy()))
        train = np.flatnonzero(d < blk[0].to_datetime64())
        out.append(Split(purge_embargo(events, train, test, embargo_days, days), test))
    return out


def cpcv(events: pd.DataFrame, n_groups: int, k_test: int, embargo_days: int) -> tuple[list[Split], list[list[int]]]:
    """Returns the C(N,k) splits and, for each of the phi backtest paths, the split index that
    supplies each group's predictions (path p uses the p-th split in which group g is a test group)."""
    days = trading_days(events)
    d = pd.to_datetime(events["date"]).to_numpy()
    groups = np.array_split(days, n_groups)
    splits = []
    for combo in combinations(range(n_groups), k_test):
        test_days = np.concatenate([groups[g].to_numpy() for g in combo])
        test = np.flatnonzero(np.isin(d, test_days))
        train = np.flatnonzero(~np.isin(d, test_days))
        splits.append(Split(purge_embargo(events, train, test, embargo_days, days), test, combo))
    n_paths = k_test * len(splits) // n_groups
    seen = {g: [] for g in range(n_groups)}
    for i, s in enumerate(splits):
        for g in s.test_groups:
            seen[g].append(i)
    paths = [[seen[g][p] for g in range(n_groups)] for p in range(n_paths)]
    return splits, paths


def group_of_day(events: pd.DataFrame, n_groups: int) -> np.ndarray:
    days = trading_days(events)
    gid = np.zeros(len(days), dtype=int)
    for g, idx in enumerate(np.array_split(np.arange(len(days)), n_groups)):
        gid[idx] = g
    m = pd.Series(gid, index=days)
    return m.reindex(pd.to_datetime(events["date"])).to_numpy()
