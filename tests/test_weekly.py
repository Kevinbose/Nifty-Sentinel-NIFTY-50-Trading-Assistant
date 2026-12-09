import json

import pytest

import pandas as pd

from src.reports import weekly as W


def test_wilson_range():
    lo, hi = W.wilson(5, 10)
    assert 20 < lo < 30 and 70 < hi < 80


def test_weekly_scorecard(tmp_path, monkeypatch):
    rows = []
    for i, (side, entry, exit_, oc) in enumerate([(1, 25000, 25060, "target"), (1, 25000, 24950, "stop"),
                                                  (-1, 25100, 25000, "target"), (-1, 25100, 25140, "stop")]):
        rows.append({"signal_id": f"s{i}", "date": "2026-12-0%d" % (7 + i % 2), "rule": "orb15", "side": side,
                     "signal_time": "x", "sent": True, "entry": entry, "exit": exit_, "outcome": oc,
                     "pts": side * (exit_ - entry), "skip_reason": None})
    pd.DataFrame(rows).astype({"date": str}).to_parquet(tmp_path / "journal.parquet")
    live = tmp_path / "live" / "2026-12-07"
    live.mkdir(parents=True)
    (live / "feedback.jsonl").write_text(json.dumps({"signal_id": "s0", "action": "took", "ts": "1"}) + "\n")
    monkeypatch.setattr(W, "gate_status", lambda: {"status": "NO_GO"})
    r = W.build_weekly(pd.Timestamp("2026-12-11"), 7, base=tmp_path, live_base=tmp_path / "live")
    w = r["week"]
    assert w["trades"] == 4 and w["wins"] == 2
    assert w["gross_pts"] == 60 - 50 + 100 - 40
    assert w["net_pts"] < w["gross_pts"] - 4 * 10              # ~15 pts cost per trade
    assert r["trader"]["took"]["n"] == 1 and r["trader"]["no_answer"] == 3
    assert "PAPER" in r["text"] and len(r["text"]) < 4096


def test_weekly_scores_model_signals_on_the_tested_option():
    import numpy as np
    import pandas as pd
    from src.labels.profiles import FnoCosts
    from src.reports.weekly import add_costs
    from src.strategy import model_cfg
    cfg = model_cfg("index.yaml")
    cfg = {**cfg, "instrument": {**cfg["instrument"], "option_dir": "sell"}}
    j = pd.DataFrame([
        {"rule": "model", "side": -1, "entry": 24500.0, "exit": 24400.0, "vix": 14.0, "dte": 3.0, "vix_exit": 13.5,
         "entry_time": "2026-11-06 09:25:00+05:30", "exit_time": "2026-11-06 11:55:00+05:30"},
        {"rule": "model", "side": -1, "entry": 24500.0, "exit": 24400.0, "vix": np.nan, "dte": np.nan,
         "vix_exit": np.nan, "entry_time": "2026-11-06 09:25:00+05:30", "exit_time": "2026-11-06 11:55:00+05:30"}])
    out = add_costs(j, cfg)
    fc = FnoCosts(cfg)
    want = fc.option(-1, 24500.0, 24400.0, 14.0, 3.0, 155.0, vix_exit=13.5, minute_entry=10.0)["net_rs"] / fc.lot
    assert out["net_pts"].iloc[0] == pytest.approx(want)
    assert out["net_pts"].iloc[1] == pytest.approx(fc.futures(-1, 24500.0, 24400.0)["net_rs"] / fc.lot)
