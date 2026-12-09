"""Track M (bar features): no look-ahead, higher timeframes only use COMPLETED bars, candle flags."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.bar_features import add_bar_features
from src.features.candles import candle_features
from src.strategy import model_cfg

TN = Path("data/features/track_n_5m/year=2025")


@pytest.mark.skipif(not TN.exists(), reason="Track N features not built")
def test_track_m_point_in_time():
    """Features at bar t are identical whether or not later bars exist (live = offline)."""
    cfg = model_cfg("index.yaml")
    tn = pd.read_parquet(TN)
    days = sorted(tn["date"].unique())[20:24]
    sub = tn[tn["date"].isin(days)].sort_values("bar_start").reset_index(drop=True)
    full = add_bar_features(sub, cfg)
    last_day = sub[sub["date"] == days[-1]]
    for cut in (5, 17, 40):                            # 09:40, 10:40, 12:35 on the last day
        keep = pd.concat([sub[sub["date"] < days[-1]], last_day.iloc[:cut]])
        part = add_bar_features(keep, cfg)
        a = part[part["date"] == days[-1]].iloc[:cut].reset_index(drop=True)
        b = full[full["date"] == days[-1]].iloc[:cut].reset_index(drop=True)
        new = [c for c in a.columns if c not in sub.columns]
        pd.testing.assert_frame_equal(a[new], b[new], check_exact=False, rtol=1e-9, atol=1e-12)


@pytest.mark.skipif(not TN.exists(), reason="Track N features not built")
def test_live_history_window_matches_full_history():
    """40 history days (what the live session keeps) give the same features as years of history."""
    cfg = model_cfg("index.yaml")
    tn = pd.read_parquet(TN).sort_values("bar_start")
    days = sorted(tn["date"].unique())
    target = days[100]
    full = add_bar_features(tn[tn["date"] <= target], cfg)
    short = add_bar_features(tn[(tn["date"] <= target) & (tn["date"] >= days[60])], cfg)
    a = full[full["date"] == target].reset_index(drop=True)
    b = short[short["date"] == target].reset_index(drop=True)
    new = [c for c in a.columns if c not in tn.columns]
    diff = (a[new] - b[new]).abs().max()
    assert diff.max() < 1e-6, diff.sort_values().tail()


def test_higher_tf_uses_completed_bars_only():
    cfg = model_cfg("index.yaml")
    t0 = pd.Timestamp("2026-01-05 09:15", tz="Asia/Kolkata")
    n = 30
    bs = pd.Series([t0 + pd.Timedelta(minutes=5 * i) for i in range(n)])
    c = 100 + np.arange(n, dtype=float)
    tb = pd.DataFrame({"symbol": "NIFTY50", "date": pd.Timestamp("2026-01-05"), "bar_start": bs,
                       "bar_end": bs + pd.Timedelta(minutes=5), "available_at": bs + pd.Timedelta(minutes=5),
                       "open": c - 0.5, "high": c + 1, "low": c - 1, "close": c, "atr_d": 10.0, "usable": True})
    from src.features.bar_features import higher_tf
    f = higher_tf(tb, 15, "t15_")
    # rows inside the first 15-min bar cannot see it until its last 5-min bar (09:25-09:30) has closed
    assert f["t15_ret_1"].iloc[:3].isna().all()
    # from 09:30 on, a row only changes its 15-min values when a new 15-min bar completes
    vals = f["t15_ema9_dist"].iloc[2:].to_numpy()
    assert np.allclose(vals[0:3], vals[0]) and np.allclose(vals[3:6], vals[3]) and vals[3] != vals[0]
    assert f.index.equals(tb.index)


def test_candle_patterns():
    # bearish bar then a bigger bullish bar that engulfs it, after a fall -> bullish engulfing
    b = pd.DataFrame({"date": pd.Timestamp("2026-01-05"),
                      "open": [110, 108, 106, 104.5, 101.0], "high": [111, 109, 107, 105, 106.5],
                      "low": [107, 105, 103, 101.5, 100.5], "close": [108, 106, 104, 102, 106.0]})
    f = candle_features(b)
    assert f["c_engulf"].iloc[-1] == 1
    # hammer: long lower wick after a fall
    h = pd.DataFrame({"date": pd.Timestamp("2026-01-05"),
                      "open": [110, 108, 106, 104, 101.6], "high": [111, 109, 107, 105, 102.0],
                      "low": [107, 105, 103, 101, 97.0], "close": [108, 106, 104, 102, 101.9]})
    assert candle_features(h)["c_pin"].iloc[-1] == 1
