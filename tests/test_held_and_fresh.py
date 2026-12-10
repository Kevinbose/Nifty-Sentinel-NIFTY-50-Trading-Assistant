"""Fixes from 10 Dec 2026:
- a late tick must not re-emit a closed 5-min bar, and the live session drops any repeated bar;
- picks held from the trader are journaled, followed on paper, and announced as a note (not a card);
- daily global bars still trading are never saved as closes; the kit says which day's closes it used;
- the end-of-day report lists held picks and counts each 5-min slot once."""
import json
from datetime import date

import pandas as pd
import pytest

from src.common.config import PATHS
from src.common.market import IST


def _ms(hm: str, s: int = 0) -> int:
    return int(pd.Timestamp(f"2026-12-10 {hm}:{s:02d}", tz=IST).value // 10**6)


def test_late_tick_does_not_reemit_a_closed_bar():
    from src.live.bar_aggregator import BarAggregator
    agg = BarAggregator(5)
    out = []
    out += agg.on_tick("NIFTY50", _ms("13:50", 10), 25793.0, 0)
    out += agg.on_tick("NIFTY50", _ms("13:54", 59), 25778.0, 0)
    out += agg.flush(pd.Timestamp(_ms("13:55", 3), unit="ms", tz="UTC"))       # timer closes 13:50
    out += agg.on_tick("NIFTY50", _ms("13:54", 58), 25777.2, 0)                 # arrives late
    out += agg.on_tick("NIFTY50", _ms("13:55", 20), 25770.0, 0)
    out += agg.on_tick("NIFTY50", _ms("13:52", 0), 25999.0, 0)                  # older than the open bar
    out += agg.on_tick("NIFTY50", _ms("14:00", 1), 25760.0, 0)                  # closes 13:55
    starts = [b["bar_start"].strftime("%H:%M") for b in out]
    assert starts == ["13:50", "13:55"]
    b55 = out[1]
    assert b55["high"] == 25770.0 and b55["close"] == 25770.0                   # stale tick ignored
    assert agg.late_ticks == 2


EV = PATHS.features / "track_n_5m"
needs_data = pytest.mark.skipif(not EV.exists(), reason="index features not built")
DAY = date(2026, 12, 4)


@needs_data
def test_session_drops_a_repeated_bar(tmp_path, monkeypatch):
    import src.ops.live_index as li
    from src.notify.notifier import DryRunNotifier
    monkeypatch.setattr(li, "latest_bundle", lambda: None)
    s = li.replay_day(DAY, DryRunNotifier(base=tmp_path / "p"))
    bars = pd.concat(s.today, ignore_index=True)
    n0 = sum(len(x) for x in s.today)
    slot = bars[bars["bar_start"] == bars["bar_start"].min()]
    assert s.on_bars(slot) == []
    assert sum(len(x) for x in s.today) == n0
    assert not s.track_n()["bar_start"].duplicated().any()


class HoldStub:
    """BUY 09:40, SELL 09:55, BUY 10:10, one trade at a time, long hold: after the trader takes the
    first card, the next two are held from him AND outside the system's book (its trade is open)."""
    prof = {"k": 0.15, "rr": 1.0}
    bm = {"max_hold_bars": 36}
    hold = 36
    one_position = True
    TESTED = 4
    FIRE = {"09:40": 1, "09:55": -1, "10:10": 1}

    def __init__(self, *a):
        pass

    def scores(self, tm, eligible):
        r = tm[eligible]
        return pd.DataFrame({"t": r["bar_end"].dt.strftime("%H:%M")}, index=r.index)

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


@needs_data
def test_held_picks_are_journaled_followed_and_announced_as_notes(tmp_path, monkeypatch):
    import src.ops.live_index as li
    from src.notify.notifier import DryRunNotifier
    monkeypatch.setattr(li, "latest_bundle", lambda: {"stub": True})
    monkeypatch.setattr(li, "BarScorer", HoldStub)
    probe = li.replay_day(DAY, DryRunNotifier(base=tmp_path / "probe"))
    first = sorted(probe.journal, key=lambda x: x["signal_time"])[0]
    ts = (pd.Timestamp(first["signal_time"]) + pd.Timedelta(seconds=30)).isoformat()
    fb = tmp_path / "feedback.jsonl"
    fb.write_text(json.dumps({"signal_id": first["signal_id"], "action": "took", "ts": ts}) + "\n")
    s = li.replay_day(DAY, DryRunNotifier(base=tmp_path / "taps"), feedback_file=fb)
    j = sorted(s.journal, key=lambda x: x["signal_time"])
    assert len(j) == 3                                          # held picks are in the journal now
    assert j[0]["sent"] and not j[0]["held"]
    free_at = pd.Timestamp(j[0]["exit_time"]) + pd.Timedelta(minutes=5)       # his trade's exit bar end
    held = [x for x in j[1:] if pd.Timestamp(x["signal_time"]) <= free_at]
    assert held, "the stub must fire at least once while his trade is open"
    for x in held:
        assert x["held"] and not x["sent"] and not x["system"]
        assert "in a trade" in x["skip_reason"]
        assert x.get("outcome")                                 # followed on paper
    for x in j[1:]:
        if x not in held:
            assert x["sent"] and not x["held"]                  # free again: a normal card
    recs = [json.loads(r) for r in next((tmp_path / "taps").rglob("outbox.jsonl")).read_text(
        encoding="utf-8").splitlines()]
    notes = [r for r in recs if r["type"] == "held"]
    assert len(notes) == len(held)
    assert all("not a signal" in r["text"] and not r.get("buttons") for r in notes)
    assert sum(r["type"] == "signal" for r in recs) == 3 - len(held)          # held ones were never cards


def test_still_trading_daily_bars_are_not_saved():
    from src.data.download_free import complete_only
    idx = ["2026-12-08 00:00:00-05:00", "2026-12-09 00:00:00-05:00"]
    df = pd.DataFrame({"Close": [90.75, 88.6]}, index=idx)
    at_1900 = pd.Timestamp("2026-12-09 19:00", tz=IST)          # NY session of 9 Dec still running
    assert list(complete_only(df, "BRENT", at_1900)["Close"]) == [90.75]
    next_day = pd.Timestamp("2026-12-10 08:15", tz=IST)         # 9 Dec settled at 03:30 IST
    assert len(complete_only(df, "BRENT", next_day)) == 2
    nk = pd.DataFrame({"Close": [1.0, 2.0]}, index=["2026-12-09 00:00:00+09:00", "2026-12-10 00:00:00+09:00"])
    assert list(complete_only(nk, "NIKKEI", next_day)["Close"]) == [1.0]   # Tokyo still open at 08:15 IST


def test_kit_names_the_close_dates_and_flags_stale_ones():
    from src.reports.premarket import global_asof
    daily = pd.DataFrame({"symbol": ["SP500", "SP500", "BRENT", "NIKKEI"],
                          "date": pd.to_datetime(["2026-12-03", "2026-12-04", "2026-12-04", "2026-12-03"]),
                          "available_at": pd.to_datetime(["2026-12-04 02:30", "2026-12-05 02:30",
                                                          "2026-12-05 03:30", "2026-12-03 12:00"]).tz_localize(IST)})
    g = global_asof(daily, pd.Timestamp("2026-12-07"))          # Monday: wants Friday 4 Dec closes
    assert g["US"] == {"date": "2026-12-04", "old": False}
    assert g["Asia"] == {"date": "2026-12-03", "old": True}     # Friday's Nikkei missing -> flagged


def test_eod_lists_held_picks():
    from src.reports.eod import render
    base = {"rule": "model", "p": 0.57, "why": []}
    sigs = [{**base, "signal_id": "a", "side": 1, "signal_time": "2026-12-10 09:45:00+05:30", "sent": True,
             "system": True, "held": False, "decision": "Took it", "outcome": "stop", "pts": -168.0},
            {**base, "signal_id": "b", "side": -1, "signal_time": "2026-12-10 09:50:00+05:30", "sent": False,
             "system": False, "held": True, "skip_reason": "you're in a trade (tapped Took it)",
             "outcome": "time_exit", "pts": 165.0}]
    r = {"date": "2026-12-10", "prev_close": 25963.0, "alerts": {}, "signals": sigs,
         "day": {"open": 25891, "high": 26008, "low": 25704, "close": 25723, "range": 304, "range_atr": 0.9,
                 "type": "trend day down", "bars": 75}}
    txt = render(r, {})
    assert "Held from you</b>: 1 pick(s)" in txt and "+165 pts" in txt
    assert "System's paper trades</b>: 1 signal(s)" in txt
    assert "Data: 75 of 75" in txt
