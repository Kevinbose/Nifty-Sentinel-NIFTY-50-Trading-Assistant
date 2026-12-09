"""End-to-end: a past day through kit -> live engine -> trackers -> close -> EOD, dry notifier.
Live signals must equal the offline events for that day, and a second run must send nothing new."""
import json
from datetime import date

import pandas as pd
import pytest

from src.common.config import PATHS

EV = PATHS.features / "track_n_5m"
pytestmark = pytest.mark.skipif(not EV.exists(), reason="index features not built")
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
    from tests.offline_picks import offline_picks, pick_keys
    off = offline_picks(DAY)
    if off is not None:                                         # live == offline (same model, same picks)
        f = out / "signals_all.parquet"
        live = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["side", "bar_start"])
        assert pick_keys(live) == pick_keys(off)
    journal = json.loads((out / "journal.json").read_text())
    assert all(j["rule"] == "model" for j in journal)
    assert (out / "trader_book.json").exists()
    sent = [j for j in journal if j["sent"]]
    assert all(j["decision"].startswith("No tap") for j in sent[:-1])     # no taps in a plain replay
    eod = json.loads((out / "eod.json").read_text())
    assert {j["signal_id"] for j in journal} == {s["signal_id"] for s in eod["signals"]}
    assert all(len(r["text"]) < 4096 or r["type"] == "eod" for r in recs)
    r2 = replay(DAY, "dry", base=tmp_path)                      # idempotent: nothing re-sent
    assert r2["messages"] == r1["messages"]


class StubScorer:
    """Fires BUY at 09:40, SELL at 10:30 and BUY at 12:00 (signal-bar END times) so the trader-book
    logic runs on a real replayed day whatever the trained model would do."""
    prof = {"k": 0.15, "rr": 1.0}
    bm = {"max_hold_bars": 36}
    hold = 36                     # bars a trade may stay open (BarScorer: the profile's hold)
    one_position = False          # BarScorer: True only for a frequency-study (rate) bundle
    FIRE = {"09:40": 1, "10:30": -1, "12:00": 1}

    def __init__(self, *a):
        pass

    def scores(self, tm, eligible):
        r = tm[eligible]
        return pd.DataFrame({"t": r["bar_end"].dt.strftime("%H:%M")}, index=r.index)

    TESTED = 4                    # BarScorer: the bundle's max_signals_per_day

    def picks(self, sc, cap=None):
        rows = [(i, self.FIRE[t], 0.7) for i, t in sc["t"].items() if t in self.FIRE]
        return pd.DataFrame(rows[:max(cap or 0, self.TESTED)], columns=["row", "side", "p"])

    def explain(self, row, side):
        return {"vwap_z": 0.2}

    def breakeven(self, side):
        return 0.6

    def display_p(self, side, p):
        return p

    def history(self, side, p):
        return {}


def test_replay_follows_trader_taps(tmp_path, monkeypatch):
    """Took it on the first card -> later signals are held until that trade closes; the trader then
    gets 'your trade hit ...'. No tap on a card counts as Skipped when the next one arrives."""
    import src.ops.live_index as li
    from src.notify.notifier import DryRunNotifier
    monkeypatch.setattr(li, "latest_bundle", lambda: {"stub": True})
    monkeypatch.setattr(li, "BarScorer", StubScorer)
    probe = li.replay_day(DAY, DryRunNotifier(base=tmp_path / "probe"))
    j = probe.journal
    assert [x["sent"] for x in j] == [True, True, True]               # no taps: each new card frees the slot
    assert probe.book.decision[j[0]["signal_id"]] == "no_tap"
    first = j[0]
    ts = (pd.Timestamp(first["signal_time"]) + pd.Timedelta(seconds=30)).isoformat()
    fb = tmp_path / "feedback.jsonl"
    fb.write_text(json.dumps({"signal_id": first["signal_id"], "action": "took", "ts": ts}) + chr(10))
    s = li.replay_day(DAY, DryRunNotifier(base=tmp_path / "taps"), feedback_file=fb)
    assert s.book.decision[first["signal_id"]] == "took"
    j1 = next(x for x in s.journal if x["signal_id"] == first["signal_id"])
    exit_t = pd.Timestamp(j1["exit_time"]) + pd.Timedelta(minutes=5)       # exit bar end
    for x in s.journal[1:]:
        if pd.Timestamp(x["signal_time"]) <= exit_t:
            assert not x["sent"] and "in a trade" in x["skip_reason"]
        else:
            assert x["sent"]
    ob = next((tmp_path / "taps").rglob("outbox.jsonl"))         # filed under the notifier clock's date
    recs = [json.loads(r) for r in ob.read_text(encoding="utf-8").splitlines()]
    assert any(r["type"] == f"trade_{j1['outcome']}" and "Your trade" in r["text"] for r in recs)
    # the paper book still tracked every signal, sent or held
    assert all(x.get("outcome") for x in s.journal)


class OnePositionStub(StubScorer):
    """Tested bundle behaviour: the system book holds one open trade at a time; signals 15 min apart with
    a 36-bar hold, so the system's first trade is usually still open when the next two fire."""
    one_position = True
    FIRE = {"09:40": 1, "09:55": -1, "10:10": 1}


def test_two_books_skip_frees_trader_slot_but_not_system_book(tmp_path, monkeypatch):
    """Skipped / no tap frees the TRADER's slot (next card is sent), while the system's tested book stays
    one-trade-at-a-time and keeps following its own trade; extra cards are marked system=False."""
    import src.ops.live_index as li
    from src.notify.notifier import DryRunNotifier
    monkeypatch.setattr(li, "latest_bundle", lambda: {"stub": True})
    monkeypatch.setattr(li, "BarScorer", OnePositionStub)
    s = li.replay_day(DAY, DryRunNotifier(base=tmp_path / "p"))
    j = s.journal
    assert j[0]["system"] and j[0]["sent"]
    assert all(x["sent"] for x in j)                                   # no taps: every card reaches the trader
    first_exit = pd.Timestamp(j[0]["exit_time"]) + pd.Timedelta(minutes=5)
    for x in j[1:]:
        open_then = pd.Timestamp(x["signal_time"]) < first_exit
        assert x["system"] == (not open_then)                          # system book: one open trade at a time
    assert all(x.get("outcome") for x in j)                            # every journaled signal is followed


class TenPicksStub(StubScorer):
    """Ten picks in a day, 30 min apart (09:40 .. 14:10), short holds so each trade closes."""
    one_position = True
    hold = 6
    TESTED = 4
    FIRE = {f"{h:02d}:{m:02d}": (1 if k % 2 == 0 else -1) for k, (h, m) in enumerate(
        divmod(9 * 60 + 40 + 30 * i, 60) for i in range(10))}


def test_trader_feed_uses_every_pick_and_labels_late_ones(tmp_path, monkeypatch):
    """First 4 picks = tested list (system book); picks 5-8 'beyond', 9+ 'late' (lost money in testing).
    The trader's limit is 8 TAKEN trades, so with no taps every card is sent; none of 5+ is in the system book."""
    import src.ops.live_index as li
    from src.notify.notifier import DryRunNotifier
    monkeypatch.setattr(li, "latest_bundle", lambda: {"stub": True})
    monkeypatch.setattr(li, "BarScorer", TenPicksStub)
    s = li.replay_day(DAY, DryRunNotifier(base=tmp_path / "p"))
    assert s.trader_cap == 99 and s.book.max_taken == 8 and s.book.max_sent is None
    j = sorted(s.journal, key=lambda x: x["signal_time"])
    assert len(j) == 10 and all(x["sent"] for x in j)                 # no taps: nothing used the 8
    assert all(x["extra"] in (None, "open") for x in j[:4])
    assert [x["extra"] for x in j[4:]] == ["beyond"] * 4 + ["late"] * 2
    assert not any(x["system"] for x in j[4:])
    assert len(s.sent_signals) == 10
