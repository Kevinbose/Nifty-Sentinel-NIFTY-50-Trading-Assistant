"""Purging and embargo: no training label interval may overlap a test label interval, and no
training event may start inside the embargo window after a test block."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.model import purged_cv as CV

EMB = 3


@pytest.fixture(scope="module")
def events() -> pd.DataFrame:
    """40 sessions x 30 events; some labels run into the next session so purging has work to do."""
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2026-01-05", periods=40)
    rows = []
    for d in days:
        for k in range(30):
            t0 = d.tz_localize("Asia/Kolkata") + pd.Timedelta("09:30:00") + pd.Timedelta(minutes=5 * int(rng.integers(0, 60)))
            hold = pd.Timedelta(minutes=5 * int(rng.integers(1, 40)))
            if k == 0:
                hold = pd.Timedelta(days=1, hours=1)          # overnight label (worst case for purging)
            rows.append({"date": d, "entry_time": t0, "exit_time": t0 + hold})
    return pd.DataFrame(rows).sort_values("entry_time").reset_index(drop=True)


def _no_overlap(ev, sp):
    t0 = ev["entry_time"].astype("int64").to_numpy()
    t1 = ev["exit_time"].astype("int64").to_numpy()
    tr, te = sp.train, sp.test
    # sort test intervals and check every train interval against all of them
    a0, a1 = t0[te], t1[te]
    for i in tr:
        assert not np.any((t0[i] <= a1) & (t1[i] >= a0)), "train interval overlaps a test interval"


def _embargo_ok(ev, sp, emb):
    days = CV.trading_days(ev)
    d = pd.to_datetime(ev["date"])
    test_days = pd.DatetimeIndex(sorted(d.iloc[sp.test].unique()))
    tr_days = set(d.iloc[sp.train])
    for blk in CV._blocks(days, test_days):
        j = days.get_loc(blk[-1])
        for e in days[j + 1:j + 1 + emb]:
            if e not in test_days:
                assert e not in tr_days, f"training event inside embargo day {e.date()}"


def test_walk_forward(events):
    splits = CV.walk_forward(events, n_folds=4, min_train_days=10, embargo_days=EMB)
    assert len(splits) == 4
    for sp in splits:
        assert len(sp.train) and len(sp.test)
        assert events["entry_time"].iloc[sp.train].max() < events["entry_time"].iloc[sp.test].min()
        _no_overlap(events, sp)


def test_cpcv_purge_embargo_and_paths(events):
    splits, paths = CV.cpcv(events, n_groups=6, k_test=2, embargo_days=EMB)
    assert len(splits) == 15 and len(paths) == 5
    for sp in splits:
        _no_overlap(events, sp)
        _embargo_ok(events, sp, EMB)
        assert not set(sp.train) & set(sp.test)
    # every path uses each group exactly once, each from a split where that group is a test group
    for path in paths:
        assert len(path) == 6
        for g, si in enumerate(path):
            assert g in splits[si].test_groups
    # each split serves exactly k=2 path slots in total
    used = pd.Series([si for p in paths for si in p]).value_counts()
    assert (used == 2).all()


def test_holdout_is_last_days(events):
    dev, hold = CV.holdout_split(events, 0.2)
    assert pd.to_datetime(events["date"]).iloc[dev].max() < pd.to_datetime(events["date"]).iloc[hold].min()
    assert len(CV.trading_days(events.iloc[hold])) == 8
