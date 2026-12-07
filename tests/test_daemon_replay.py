"""End-to-end: a past day through kit -> live engine -> trackers -> close -> EOD, dry notifier.
Live signals must equal the offline events for that day, and a second run must send nothing new."""
import json
from datetime import date

import pandas as pd
import pytest

from src.common.config import PATHS

EV = PATHS.features.parent / "model" / "events_index_5m.parquet"
pytestmark = pytest.mark.skipif(not EV.exists(), reason="index events not built")
DAY = date(2026, 12, 4)


def test_replay_day(tmp_path):
    from src.ops.daemon import replay
    r1 = replay(DAY, "dry", base=tmp_path)
    assert r1["jobs"] == {"morning": "done", "kit": "done", "stream": "done", "close": "done", "eod": "done"}
    out = tmp_path / str(DAY)
    recs = [json.loads(x) for x in (out / "outbox.jsonl").read_text(encoding="utf-8").splitlines()]
    types = [r["type"] for r in recs if r["type"] != "digest"]
    assert types[0] == "kit" and types[-1] == "eod"
    assert recs[0]["ts"] < f"{DAY}T09:15"                       # kit before the open
    sig = pd.read_parquet(out / "signals_all.parquet")[["strategy_id", "side", "bar_start"]]
    ev = pd.read_parquet(EV)
    ev = ev[ev["date"] == pd.Timestamp(DAY)][["strategy_id", "side", "bar_start"]]
    key = lambda d: set(map(tuple, d.astype(str).to_numpy()))
    assert key(sig) == key(ev)                                  # live == offline
    journal = json.loads((out / "journal.json").read_text())
    eod = json.loads((out / "eod.json").read_text())
    assert {j["signal_id"] for j in journal} == {s["signal_id"] for s in eod["signals"]}
    assert all(len(r["text"]) < 4096 or r["type"] == "eod" for r in recs)
    r2 = replay(DAY, "dry", base=tmp_path)                      # idempotent: nothing re-sent
    assert r2["messages"] == r1["messages"]
