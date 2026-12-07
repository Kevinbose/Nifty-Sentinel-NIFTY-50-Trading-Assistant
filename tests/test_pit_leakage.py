"""Point-in-time leakage tests (Phase 4).

    .venv/Scripts/python -m pytest tests/test_pit_leakage.py -q

Scramble every input value whose `available_at` is at/after a decision instant, rebuild the
features with the same pure builders, and require bit-identical rows up to that instant.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src.common.config import features_cfg, pipeline_cfg
from src.common.market import IST, at_time
from src.features import build
from src.validation.pit import diff_columns, perturb_after, subset_inputs

SYMBOLS = ["RELIANCE", "HDFCBANK", "TECHM", "TMPV", "BAJFINANCE", "ITC"]  # include split/demerger names


@pytest.fixture(scope="module")
def inputs():
    full = build.load_inputs(features_cfg()["intraday"]["interval"])
    return subset_inputs(full, SYMBOLS)


@pytest.fixture(scope="module")
def baseline(inputs):
    ta = build.build_track_a(inputs)
    tb = build.build_track_b(inputs, ta)
    return ta, tb


def _decision_cutoff_daily(inputs, asof: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    cal = build.calendar(inputs)
    s = cal.next_session(pd.Series([pd.Timestamp(asof)])).iloc[0]
    return pd.Timestamp(s), at_time(pd.Series([pd.Timestamp(s)]), pipeline_cfg()["session"]["open"]).iloc[0]


@pytest.mark.parametrize("asof", ["2025-08-22", "2026-06-03"])  # before HDFCBANK bonus / TRENT bonus
def test_track_a_daily_point_in_time(inputs, baseline, asof):
    session, cutoff = _decision_cutoff_daily(inputs, asof)
    pert = perturb_after(inputs, cutoff)
    ta2 = build.build_track_a(pert)
    for name, key in [("daily", "session_date"), ("levels", "session_date")]:
        a, b = baseline[0][name], ta2[name]
        ma, mb = a[key] <= session, b[key] <= session
        assert ma.sum() > 0
        bad = diff_columns(a[ma], b[mb])
        assert not bad, f"Track A {name} leaks future data into columns: {bad}"
    # hourly rows known before the cutoff
    a, b = baseline[0]["hourly"], ta2["hourly"]
    bad = diff_columns(a[a.available_at < cutoff], b[b.available_at < cutoff])
    assert not bad, f"Track A hourly leaks: {bad}"
    # the perturbation must actually change the future (otherwise the test is vacuous)
    after = baseline[0]["daily"][key] > session
    assert diff_columns(baseline[0]["daily"][after], ta2["daily"][ta2["daily"][key] > session])


def test_track_b_intraday_point_in_time(inputs, baseline):
    tb = baseline[1]
    days = sorted(tb["date"].unique())
    day = pd.Timestamp(days[len(days) // 2])
    cutoff = pd.Timestamp(f"{day.date()} 11:00").tz_localize(IST)
    pert = perturb_after(inputs, cutoff + pd.Timedelta(seconds=1))  # values known strictly after 11:00
    ta2 = build.build_track_a(pert)
    tb2 = build.build_track_b(pert, ta2)
    a, b = tb[tb.available_at <= cutoff], tb2[tb2.available_at <= cutoff]
    bad = diff_columns(a, b)
    assert not bad, f"Track B leaks future bars into columns: {bad}"
    later = tb.available_at > cutoff
    assert diff_columns(tb[later], tb2[tb2.available_at > cutoff]), "perturbation did not reach the future"


def test_track_b_uses_previous_session_context(baseline):
    """Daily context on an intraday bar must come from asof < bar date (strict 1-EOD lag)."""
    ta, tb = baseline
    d = ta["daily"][["symbol", "asof_date", "session_date"]]
    assert (d["session_date"] > d["asof_date"]).all()
    lv = ta["levels"]
    assert (lv["session_date"] > lv["asof_date"]).all()
