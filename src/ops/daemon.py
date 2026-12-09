"""One command for the trader's assistant.

    .venv/Scripts/python -m src.ops.daemon run                       # runs all day, every day
    .venv/Scripts/python -m src.ops.daemon job eod --date 2026-12-04 # one job (Task Scheduler / cron)
    .venv/Scripts/python -m src.ops.daemon replay --date 2026-12-04  # re-play a past day, dry notifier
    .venv/Scripts/python -m src.ops.daemon status                    # today's job states

`run` follows configs/ops.yaml: morning kit 08:15 (sent 09:05) -> live stream 09:05-15:31 ->
close 15:35 -> EOD report 15:45 -> nightly data 18:45 (retries until 21:30) -> Saturday model
check. Each job is recorded in data/ops/state/<date>.json, so a restart never repeats a finished
job and messages are de-duplicated by the notifier's outbox. Only one daemon runs at a time
(data/ops/daemon.lock). The stream runs as a child process; if its heartbeat goes quiet for 60 s
in market hours you get a CRITICAL message and it is restarted.

`replay` writes to data/replay/<date>/ and never touches the live folders.
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from ..common.config import ROOT
from ..notify import get_notifier
from .calendar import IST, MarketCalendar
from .jobs import JOBS, day_dir, ops_cfg
from .state import DayState, Lock

log = logging.getLogger("daemon")
PY = sys.executable


def _at(d: date, hm: str) -> datetime:
    return pd.Timestamp(f"{d} {hm}").tz_localize(IST).to_pydatetime()


def run_job(name: str, d: date, notifier=None, base: Path | None = None, state_base: Path | None = None) -> str:
    st = DayState(d, state_base)
    st.set(name, "running")
    try:
        res = JOBS[name](d, notifier, base)
        st.set(name, "done", result=res)
        log.info("job %s %s: %s", name, d, res)
        return res
    except Exception as exc:
        st.set(name, "failed", error=f"{type(exc).__name__}: {exc}"[:500])
        log.exception("job %s %s failed", name, d)
        raise


# ------------------------------------------------------------------ replay
def replay(d: date, mode: str = "dry", base: Path | None = None) -> dict:
    """Morning kit -> every 5-min bar of day d -> close -> EOD, on a replay clock."""
    from ..notify.notifier import DryRunNotifier
    from .clock import ReplayClock
    from .live_index import replay_day
    base = base or ROOT / "data" / "replay"
    clk = ReplayClock(_at(d, ops_cfg()["schedule"]["kit"]))
    notifier = DryRunNotifier(clock=clk, base=base) if mode == "dry" else get_notifier(mode, clock=clk, base=base)
    sbase = base / "_state"
    run_job("morning", d, notifier, base, sbase)
    run_job("kit", d, notifier, base, sbase)
    sess = replay_day(d, notifier, clock=clk)
    sess.close(day_dir(d, base))
    DayState(d, sbase).set("stream", "done", result=f"replayed {len(sess.seen_bars)} bars")
    clk.set(_at(d, ops_cfg()["schedule"]["close"]))
    run_job("close", d, notifier, base, sbase)
    clk.set(_at(d, ops_cfg()["schedule"]["eod"]))
    run_job("eod", d, notifier, base, sbase)
    recs = notifier.outbox(clk()).records()
    return {"messages": len(recs), "by_type": pd.Series([r["type"] for r in recs]).value_counts().to_dict(),
            "signals": len(sess.sent_signals), "bars": len(sess.seen_bars), "dir": str(day_dir(d, base)),
            "jobs": {k: v["status"] for k, v in DayState(d, sbase).data.items()}}


# ------------------------------------------------------------------ the daemon loop
class Daemon:
    def __init__(self):
        self.cfg = ops_cfg()
        self.cal = MarketCalendar()
        self.notifier = get_notifier()
        self.lock = Lock()
        self.stream_proc: subprocess.Popen | None = None
        self.stream_restarts = 0
        self.hb_last = None          # 'written' time of the last heartbeat read from the current stream

    def due(self, d: date, now: datetime, job: str, hm: str) -> bool:
        return now >= _at(d, hm) and DayState(d).status(job) in ("pending", "failed") \
            and DayState(d).get(job).get("attempts", 0) < 3

    def tick(self, now: datetime) -> None:
        d, s = now.date(), self.cfg["schedule"]
        self.lock.beat()
        if self.cal.is_trading_day(d):
            for job in ("morning", "kit"):
                if self.due(d, now, job, s[job]) and now < _at(d, s["stream_stop"]):
                    self._safe(job, d)
            if _at(d, s["stream"]) <= now < _at(d, s["stream_stop"]):
                self.supervise_stream(d, now)
            elif self.stream_proc is not None and self.stream_proc.poll() is not None:
                self.stream_proc = None
            elif (self.stream_proc is not None and now >= _at(d, s["stream_stop"]) + pd.Timedelta(minutes=10)):
                # the feed should have exited at stream_stop; a stuck one would block close/EOD forever
                log.warning("stream process still running 10 min after %s: stopping it", s["stream_stop"])
                self.stream_proc.kill()
                self.stream_proc.wait(30)
                self.stream_proc = None
            if now >= _at(d, s["stream_stop"]) and (self.stream_proc is None or self.stream_proc.poll() is not None):
                for job in ("close", "eod"):
                    if self.due(d, now, job, s[job]):
                        self._safe(job, d)
            if self.due(d, now, "nightly", s["nightly"]) and now < _at(d, s["nightly_until"]):
                last = DayState(d).get("nightly").get("at")
                wait = self.cfg["supervisor"]["nightly_retry_min"] * 60
                if last is None or (now - pd.Timestamp(last).to_pydatetime()).total_seconds() >= wait:
                    self._safe("nightly", d)
        w = s["weekly"]
        if now.weekday() == w["weekday"] and self.due(d, now, "weekly", w["time"]):
            self._safe("weekly", d)

    def _safe(self, job: str, d: date) -> None:
        try:
            run_job(job, d, self.notifier)
        except Exception as exc:
            self.notifier.send("job_failed", f"⚠️ Job <b>{job}</b> failed for {d}: {type(exc).__name__}. "
                               "It will retry; check data/ops/daemon.log.", "WARN",
                               dedup_key=f"jobfail:{d}:{job}", audience="admin")

    def supervise_stream(self, d: date, now: datetime) -> None:
        sup = self.cfg["supervisor"]
        if self.stream_proc is None or self.stream_proc.poll() is not None:
            if DayState(d).status("stream") == "done":
                return
            if self.stream_restarts > sup["max_stream_restarts"]:
                return
            if self.stream_proc is not None:
                self.stream_restarts += 1
                self.notifier.send("feed", f"🛑 Live feed process stopped (exit {self.stream_proc.returncode}); "
                                   f"restarting ({self.stream_restarts}/{sup['max_stream_restarts']}).",
                                   "CRITICAL", dedup_key=f"streamexit:{d}:{self.stream_restarts}", audience="admin")
            log.info("starting stream process")
            self.stream_proc = subprocess.Popen([PY, "-m", "src.ops.daemon", "job", "stream", "--date", str(d)],
                                                cwd=ROOT)
            self.stream_started = now
            self.hb_last = None
            return
        hb = day_dir(d) / "heartbeat.json"
        if hb.exists():
            try:
                w = pd.Timestamp(json.loads(hb.read_text())["written"]).to_pydatetime()
                if w >= self.stream_started:                 # a heartbeat from THIS stream process
                    self.hb_last = w
            except (ValueError, KeyError, OSError):
                pass                 # Windows: file being replaced this instant -> keep the last good reading
        age = None if self.hb_last is None else (now - self.hb_last).total_seconds()
        started_for = (now - self.stream_started).total_seconds()
        if (age is None and started_for > 180) or (age is not None and age > sup["heartbeat_max_age_s"]):
            self.notifier.send("feed", f"🛑 Live feed silent for {age or started_for:.0f}s: restarting it.",
                               "CRITICAL", dedup_key=f"hb:{d}:{now:%H%M}", audience="admin")
            self.stream_proc.kill()
            self.stream_proc = None
            self.stream_restarts += 1

    def run(self) -> None:
        if not self.lock.acquire():
            raise SystemExit("another daemon is already running (data/ops/daemon.lock)")
        self.notifier.send("daemon", "✅ Trading assistant started.", "INFO",
                           dedup_key=f"start:{pd.Timestamp.now(tz=IST).to_pydatetime():%Y%m%d%H%M}", audience="admin")
        try:
            while True:
                now = pd.Timestamp.now(tz=IST).to_pydatetime()
                try:
                    self.tick(now)
                    self.notifier.resend_pending()
                except Exception:
                    log.exception("tick failed")
                time.sleep(20)
        finally:
            if self.stream_proc is not None and self.stream_proc.poll() is None:
                self.stream_proc.terminate()
            self.lock.release()


def main() -> None:
    logf = ROOT / "data" / "ops" / "daemon.log"
    logf.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(logf, encoding="utf-8")])
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run")
    j = sub.add_parser("job")
    j.add_argument("name", choices=list(JOBS))
    j.add_argument("--date", default=None)
    r = sub.add_parser("replay")
    r.add_argument("--date", required=True)
    r.add_argument("--notify", default="dry", choices=["dry", "live"])
    sub.add_parser("status")
    a = ap.parse_args()
    today = pd.Timestamp.now(tz=IST).to_pydatetime().date()
    if a.cmd == "run":
        Daemon().run()
    elif a.cmd == "job":
        print(run_job(a.name, date.fromisoformat(a.date) if a.date else today))
    elif a.cmd == "replay":
        print(json.dumps(replay(date.fromisoformat(a.date), a.notify), indent=1, default=str))
    else:
        print(json.dumps(DayState(today).data, indent=1))


if __name__ == "__main__":
    main()
