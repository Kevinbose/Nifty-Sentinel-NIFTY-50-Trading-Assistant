"""Late start: today's finished candles are fetched once and cut at a 5-min boundary that the
live feed covers in full; signals on those bars go to the system's paper book only."""
import pandas as pd

import src.live.smartapi_feed as feed

IST = "Asia/Kolkata"


class FakeApi:
    def __init__(self, fail_first: int = 0):
        self.calls, self.fail_first = 0, fail_first

    def getCandleData(self, params):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise RuntimeError("Access denied because of exceeding access rate")
        day = pd.Timestamp.now(tz=IST).normalize() + pd.Timedelta(hours=9, minutes=15)
        rows = [[(day + pd.Timedelta(minutes=5 * i)).isoformat(), 100, 101, 99, 100.5, 10] for i in range(80)]
        return {"status": True, "data": rows}


def test_today_bars_keeps_only_bars_before_the_cut_and_retries(monkeypatch):
    api = FakeApi(fail_first=2)
    monkeypatch.setattr(feed, "login", lambda: (api, {}))
    monkeypatch.setattr(feed, "token_map", lambda syms: {s: str(i) for i, s in enumerate(syms)})
    monkeypatch.setattr(feed.time, "sleep", lambda s: None)
    now = pd.Timestamp.now(tz=IST)
    eleven = now.normalize() + pd.Timedelta(hours=10, minutes=58)
    bars, cut = feed.today_bars(["NIFTY50", "INFY"], margin_s=(eleven - now).total_seconds())
    assert cut == now.normalize() + pd.Timedelta(hours=11)
    assert len(bars) == 2 * 21                  # 09:15 .. 10:55 for each symbol
    assert bars and all(b["bar_start"] < cut for b in bars)
    assert {b["symbol"] for b in bars} == {"NIFTY50", "INFY"}
    assert api.calls == 4                       # 2 throttled + 1 per symbol


def test_signals_before_the_late_start_are_system_book_only():
    from src.ops.live_index import IndexSession
    assert hasattr(IndexSession, "_model_signals")
    src = open(feed.__file__.replace("live\\smartapi_feed.py", "ops\\live_index.py")
               .replace("live/smartapi_feed.py", "ops/live_index.py"), encoding="utf-8").read()
    assert "before the system was started" in src and "late_until" in src


def test_weekly_retrain_never_overwrites_another_models_gate(tmp_path):
    import json

    from src.model.index_train import write_gate
    live = tmp_path / "gate_status.json"
    live.write_text(json.dumps({"status": "GO_MODEL", "paper": False, "source": "bar_model_frequency"}))
    assert write_gate({"status": "NO_GO", "paper": True}, tmp_path) is False
    assert json.loads(live.read_text())["status"] == "GO_MODEL"
    assert json.loads((tmp_path / "gate_status_index_train.json").read_text())["status"] == "NO_GO"
    live.write_text(json.dumps({"status": "NO_GO", "paper": True, "source": "index_train"}))
    assert write_gate({"status": "GO", "paper": False}, tmp_path) is True     # its own gate: updated
    assert json.loads(live.read_text())["status"] == "GO"


def test_unreadable_heartbeat_does_not_kill_a_healthy_stream(tmp_path, monkeypatch):
    """Windows: reading heartbeat.json while the stream replaces it can fail. The supervisor must use the
    last good reading, not treat the feed as silent (2026-12-09: a healthy feed was restarted at 13:39)."""
    import json
    from datetime import date

    import src.ops.daemon as dm
    monkeypatch.setattr(dm, "day_dir", lambda d: tmp_path)

    class Proc:
        killed = False

        def poll(self):
            return None

        def kill(self):
            Proc.killed = True

    class Notifier:
        sent = []

        def send(self, *a, **k):
            Notifier.sent.append(a)

    dmn = dm.Daemon.__new__(dm.Daemon)
    dmn.cfg = {"supervisor": {"max_stream_restarts": 5, "heartbeat_max_age_s": 60}}
    dmn.notifier, dmn.stream_proc, dmn.stream_restarts, dmn.hb_last = Notifier(), Proc(), 0, None
    t0 = pd.Timestamp("2026-12-09 10:00", tz=IST).to_pydatetime()
    dmn.stream_started = t0
    hb = tmp_path / "heartbeat.json"
    hb.write_text(json.dumps({"written": (t0 + pd.Timedelta(seconds=290)).isoformat()}))
    dmn.supervise_stream(date(2026, 12, 9), t0 + pd.Timedelta(seconds=300))
    hb.write_text("{")                                      # half-written / locked this instant
    dmn.supervise_stream(date(2026, 12, 9), t0 + pd.Timedelta(seconds=310))
    assert not Proc.killed and not Notifier.sent
    dmn.supervise_stream(date(2026, 12, 9), t0 + pd.Timedelta(seconds=400))   # truly silent for 110 s
    assert Proc.killed


def test_stuck_stream_is_stopped_after_the_session_so_close_and_eod_run(monkeypatch):
    """2026-12-09: the feed hung after 15:31, so close/EOD never ran. 10 min after stream_stop the daemon
    stops it, then close and EOD are due."""
    from datetime import date

    import src.ops.daemon as dm

    class Proc:
        alive = True

        def poll(self):
            return None if Proc.alive else -9

        def kill(self):
            Proc.alive = False

        def wait(self, t):
            return -9

    ran = []
    dmn = dm.Daemon.__new__(dm.Daemon)
    dmn.cfg = {"schedule": {"kit": "08:15", "morning": "08:15", "stream": "09:05", "stream_stop": "15:31",
                            "close": "15:35", "eod": "15:45", "nightly": "18:45", "nightly_until": "21:30",
                            "weekly": {"weekday": 5, "time": "10:00"}},
               "supervisor": {"nightly_retry_min": 30}}
    dmn.cal = type("Cal", (), {"is_trading_day": lambda self, d: True})()
    dmn.lock = type("L", (), {"beat": lambda self: None})()
    dmn.stream_proc = Proc()
    monkeypatch.setattr(dmn, "due", lambda d, now, job, hm: job in ("close", "eod") and now >= dm._at(d, hm))
    monkeypatch.setattr(dmn, "_safe", lambda job, d: ran.append(job))
    d = date(2026, 12, 9)
    dmn.tick(dm._at(d, "15:36"))
    assert Proc.alive and ran == []                     # still within the grace period: wait
    dmn.tick(dm._at(d, "15:46"))
    assert not Proc.alive and ran == ["close", "eod"]


def test_day_state_does_not_undo_another_processes_jobs(tmp_path):
    from datetime import date

    from src.ops.state import DayState
    d = date(2026, 12, 9)
    daemon_view = DayState(d, tmp_path)
    daemon_view.set("nightly", "running")
    other = DayState(d, tmp_path)                  # e.g. a manual `job eod` run meanwhile
    other.set("eod", "done", result="2 signals reported")
    daemon_view.set("nightly", "done")             # the daemon's older copy must not erase it
    assert DayState(d, tmp_path).status("eod") == "done"
    assert DayState(d, tmp_path).status("nightly") == "done"
