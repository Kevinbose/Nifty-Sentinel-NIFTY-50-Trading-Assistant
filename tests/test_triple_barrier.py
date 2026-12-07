"""Triple-barrier labelling on hand-built 5m paths (plus a check on the real event file)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.labels.triple_barrier import label_events
from src.strategy import model_cfg

CFG = model_cfg()
DAY = pd.Timestamp("2026-10-05")


def make_bars(closes, highs=None, lows=None, opens=None) -> pd.DataFrame:
    """One symbol, one session of 5m bars from 09:15; 15:15+ bars flagged unusable like the cleaner."""
    n = len(closes)
    start = DAY.tz_localize("Asia/Kolkata") + pd.Timedelta("09:15:00")
    bs = pd.DatetimeIndex([start + pd.Timedelta(minutes=5 * i) for i in range(n)])
    c = np.asarray(closes, dtype=float)
    o = np.asarray(opens if opens is not None else np.r_[c[0], c[:-1]], dtype=float)
    h = np.asarray(highs if highs is not None else np.maximum(o, c) + 0.05, dtype=float)
    lo = np.asarray(lows if lows is not None else np.minimum(o, c) - 0.05, dtype=float)
    be = bs + pd.Timedelta(minutes=5)
    return pd.DataFrame({"symbol": "TEST", "date": DAY, "bar_start": bs, "bar_end": be, "open": o, "high": h,
                         "low": lo, "close": c, "usable": be.strftime("%H:%M") <= "15:15",
                         "ca_cum": 1.0, "atr_d": 10.0})


def signal(bars: pd.DataFrame, i: int, side: int, stop: float) -> pd.DataFrame:
    r = bars.iloc[i]
    return pd.DataFrame({"symbol": ["TEST"], "date": [DAY], "bar_start": [r["bar_start"]],
                         "signal_time": [r["bar_end"]], "strategy_id": ["t"], "side": [side],
                         "ref_entry_price": [r["close"]], "stop_price": [stop], "atr_d": [10.0], "ca_cum": [1.0]})


def flat(n=75, px=100.0):
    return [px] * n


def test_entry_is_next_open_not_signal_close():
    c = flat()
    o = list(c)
    o[11] = 100.7                                   # next bar opens away from the signal close
    b = make_bars(c, opens=o)
    ev = label_events(signal(b, 10, 1, 99.0), b, CFG)
    assert len(ev) == 1
    assert ev["entry_price"].iloc[0] == pytest.approx(100.7)
    assert ev["entry_price"].iloc[0] != b["close"].iloc[10]
    assert ev["entry_time"].iloc[0] == b["bar_start"].iloc[11]
    assert ev["entry_time"].iloc[0] >= ev["signal_time"].iloc[0]


def test_same_bar_tp_and_sl_resolves_to_stop():
    c = flat()
    h, lo = [x + 0.05 for x in c], [x - 0.05 for x in c]
    h[15], lo[15] = 105.0, 95.0                      # one bar spans both barriers
    b = make_bars(c, highs=h, lows=lo)
    ev = label_events(signal(b, 10, 1, 99.0), b, CFG)   # risk 1.0 -> target 101.5
    assert ev["exit_reason"].iloc[0] == "sl"
    assert ev["exit_price"].iloc[0] == pytest.approx(99.0)
    assert ev["y"].iloc[0] == 0


def test_short_same_bar_rule_and_target():
    c = flat()
    h, lo = [x + 0.05 for x in c], [x - 0.05 for x in c]
    lo[20] = 98.0                                    # target 100 - 1.5 = 98.5 only
    b = make_bars(c, highs=h, lows=lo)
    ev = label_events(signal(b, 10, -1, 101.0), b, CFG)
    assert ev["exit_reason"].iloc[0] == "tp"
    assert ev["exit_price"].iloc[0] == pytest.approx(98.5)
    assert ev["gross_ret"].iloc[0] > 0


def test_gap_through_stop_fills_at_open():
    c = flat()
    o = list(c)
    o[30], c[30] = 97.0, 97.0                        # bar opens below the 99 stop
    b = make_bars(c, opens=o)
    ev = label_events(signal(b, 10, 1, 99.0), b, CFG)
    assert ev["exit_reason"].iloc[0] == "sl"
    assert ev["exit_price"].iloc[0] == pytest.approx(97.0)


def test_entry_gap_through_stop_is_dropped():
    c = flat()
    o = list(c)
    o[11] = 98.5                                     # next open already below the stop
    b = make_bars(c, opens=o)
    assert len(label_events(signal(b, 10, 1, 99.0), b, CFG)) == 0


def test_vertical_barrier_at_1510():
    b = make_bars(flat())
    ev = label_events(signal(b, 10, 1, 99.0), b, CFG)
    assert ev["exit_reason"].iloc[0] == "vertical"
    assert ev["exit_time"].iloc[0].strftime("%H:%M") <= "15:10"
    assert ev["exit_time"].iloc[0].strftime("%H:%M") == CFG["barriers"]["vertical"]
    # exit price = close of the bar ending 15:10
    want = b.loc[b["bar_end"].dt.strftime("%H:%M") == "15:10", "close"].iloc[0]
    assert ev["exit_price"].iloc[0] == pytest.approx(want)


def test_late_signal_dropped():
    b = make_bars(flat())
    i = int(np.flatnonzero(b["bar_start"].dt.strftime("%H:%M") == CFG["barriers"]["entry_cutoff"])[0]) - 1
    assert len(label_events(signal(b, i, 1, 99.0), b, CFG)) == 0     # entry bar would start at the cutoff


def test_perturbing_after_exit_and_before_signal_changes_nothing():
    rng = np.random.default_rng(1)
    c = list(100 + np.cumsum(rng.normal(0, 0.2, 75)))
    b = make_bars(c)
    sig = signal(b, 12, 1, b["close"].iloc[12] - 0.6)
    base = label_events(sig, b, CFG)
    t1 = base["exit_time"].iloc[0]
    p = b.copy()
    after = p["bar_start"] >= t1
    before = p["bar_start"] < b["bar_start"].iloc[12]
    p.loc[after, ["open", "high", "low", "close"]] *= 1.5             # future after exit
    p.loc[before, ["open", "high", "low", "close"]] *= 0.7            # history before the signal bar
    again = label_events(sig, p, CFG)
    cols = ["entry_price", "exit_price", "exit_reason", "exit_time", "net_ret", "y"]
    pd.testing.assert_frame_equal(base[cols], again[cols])


def test_real_events_enter_at_next_bar_open():
    from src.model.dataset import events_path, track_b_dir
    p = events_path(CFG)
    if not p.exists():
        pytest.skip("events file not built")
    ev = pd.read_parquet(p).sample(300, random_state=0)
    tb = pd.read_parquet(track_b_dir(CFG), columns=["symbol", "bar_start", "open"])
    m = ev.merge(tb.rename(columns={"bar_start": "entry_time", "open": "next_open"}), on=["symbol", "entry_time"])
    assert len(m) == len(ev)
    np.testing.assert_allclose(m["entry_price"], m["next_open"], rtol=0, atol=1e-9)
    assert (m["entry_time"] >= m["signal_time"]).all()
    assert (m["exit_time"].dt.strftime("%H:%M") <= CFG["barriers"]["vertical"]).all()
