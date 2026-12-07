import numpy as np
import pandas as pd
import pytest

from src.common.config import PATHS
from src.ops import monitors as mon
from src.ops.tracker import TradeTracker
from src.reports.signal_card import build_card
from src.strategy import model_cfg

EV = PATHS.features.parent / "model" / "events_index_5m.parquet"
TN = PATHS.features / "track_n_5m"
pytestmark = pytest.mark.skipif(not (EV.exists() and TN.exists()), reason="index data not built")


@pytest.fixture(scope="module")
def data():
    ev = pd.read_parquet(EV)
    ev = ev[ev["path_ok"] & (ev["date"] >= "2026-06-01")]
    tn = pd.read_parquet(TN, filters=[("date", ">=", pd.Timestamp("2026-06-01"))])
    return ev, tn.sort_values("bar_start").reset_index(drop=True)


def test_tracker_matches_labeller(data):
    ev, tn = data
    cfg = model_cfg("index.yaml")
    for _, s in ev.sample(min(60, len(ev)), random_state=0).iterrows():
        day = tn[(tn["date"] == s["date"]) & (tn["bar_start"] > s["bar_start"])]
        tr = TradeTracker("x", int(s["side"]), float(s["stop_price"]), 1.0, cfg["barriers"]["vertical"])
        evs = []
        for b in day.to_dict("records"):
            evs += tr.on_bar(b)
            if tr.done:
                break
        assert evs[0].kind == "entry" and evs[0].price == pytest.approx(s["entry_price"])
        assert tr.done
        assert evs[-1].price == pytest.approx(s["p1_exit_price"]), (s["bar_start"], evs[-1])
        assert {"sl": "stop", "tp": "target", "vertical": "time_exit"}[s["p1_reason"]] == evs[-1].kind


def test_monitors_fire_once(data):
    _, tn = data
    d = tn["date"].iloc[-1]
    day = tn[tn["date"] == d].to_dict("records")
    st = mon.DayState(str(d.date()), atr=float(day[0]["ctx_atr14"]), prev_close=day[0]["open"] - 400,
                      levels={"prev_high": day[0]["open"] + 5, "prev_low": day[0]["open"] - 500})
    c = {**mon.mcfg(), "sharp_move_atr": 0.0}          # every bar "sharp" -> must still de-dup by key
    alerts = [a for b in day for a in mon.on_bar(st, b, c)]
    kinds = [a.kind for a in alerts]
    assert kinds[0] == "gap"                              # 400 pts gap > 0.5 ATR
    keys = [a.key for a in alerts]
    assert len(keys) == len(set(keys))
    assert all(len(a.text) < 4096 for a in alerts)


def test_level_break_needs_buffer():
    st = mon.DayState("2026-01-01", atr=300, prev_close=100.0, levels={"prev_high": 1000.0})
    c = {**mon.mcfg(), "key_levels": ["prev_high"], "level_buffer_atr": 0.05}   # buffer 15 pts
    t = pd.Timestamp("2026-01-01 09:15", tz="Asia/Kolkata")
    bar = lambda cl: {"open": cl, "high": cl, "low": cl, "close": cl, "bar_start": t}
    assert mon.on_bar(st, bar(990)) == [] or all(a.kind != "level" for a in mon.on_bar(st, bar(990), c))
    assert not [a for a in mon.level_breaks(st, bar(1010), c)]            # inside the buffer
    assert [a.kind for a in mon.level_breaks(st, bar(1020), c)] == ["level"]
    assert not mon.level_breaks(st, bar(1030), c)                         # already above


def test_signal_card_under_limit(data):
    ev, _ = data
    cfg = model_cfg("index.yaml")
    for r in ev.tail(20).to_dict("records"):
        text, pl = build_card(r, r, cfg, gate={"paper": True})
        assert len(text) < 4096 and "PAPER" in text
        assert pl["side"] * (pl["t1"] - pl["entry"]) > 0 and pl["side"] * (pl["entry"] - pl["stop"]) > 0
