"""The daemon's jobs. Each is idempotent for its date and can be run alone:

    .venv/Scripts/python -m src.ops.daemon job <morning|kit|stream|close|eod|nightly|weekly> [--date D]

Network/broker access happens only inside `stream` (SmartAPI market data, read-only) and
`nightly` (public downloads + SmartAPI candles). No job places orders.
"""
from __future__ import annotations

import json
import logging
import subprocess
import threading
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from ..common.config import PATHS, load_yaml
from ..notify import get_notifier
from .calendar import IST
from .state import OPS

log = logging.getLogger("jobs")
PY = sys.executable
SETTLE_S = 3          # wait this long after a 5-min bar ends before scoring it (late stock bars)


def ops_cfg() -> dict:
    return load_yaml("ops.yaml")


def day_dir(d: date, base: Path | None = None) -> Path:
    p = (base or PATHS.live) / str(d)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------ morning / kit
def morning(d: date, notifier=None, base: Path | None = None) -> str:
    """Refresh the global closes (live runs before the open only), then build the morning kit.
    The evening download cannot see last night's US / oil / dollar closes (final 02:30-03:30 IST),
    so without this the day's context used a stale or half-day value (8-9 Dec 2026: Nikkei one
    session old, Brent -1.7% vs its +0.95% close). Replays and tests never download."""
    from ..reports.premarket import build_kit, save_kit
    note = ""
    if base is None:
        now = pd.Timestamp.now(tz=IST)
        cut = pd.Timestamp(f"{d} {ops_cfg()['schedule'].get('morning_refresh_until', '09:00')}", tz=IST)
        if now < cut:
            try:
                _run(["-m", "src.run_all", "--morning"], ops_cfg()["timeouts_min"].get("morning_refresh", 15))
                note = ", global closes refreshed"
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                note = ", global refresh FAILED: last evening's data"
                log.warning("morning global refresh failed: %s", exc)
                (notifier or get_notifier()).send(
                    "job_failed", f"⚠️ Morning refresh of global closes failed ({type(exc).__name__}). Today's "
                    "context uses last evening's download (US / oil / dollar may be a day old).", "WARN",
                    dedup_key=f"morning_refresh:{d}", audience="admin")
        else:
            note = ", started after the refresh window: last evening's global data"
    kit = build_kit(d)
    if base is None:
        save_kit(kit)
    else:
        out = day_dir(d, base)
        (out / "kit.md").write_text(kit["text"], encoding="utf-8")
    return "built" + (" (stale context)" if kit["stale_context"] else "") + note


def kit(d: date, notifier=None, base: Path | None = None) -> str:
    f = day_dir(d, base) / "kit.md"
    if not f.exists():
        morning(d, notifier, base)
    notifier = notifier or get_notifier()
    mid = notifier.send("kit", f.read_text(encoding="utf-8"), "WARN", dedup_key=f"kit:{d}")
    return "sent" if mid else "duplicate"


# ------------------------------------------------------------------ live stream
def stream(d: date, notifier=None, base: Path | None = None) -> str:
    """SmartAPI live feed -> IndexSession. Returns after the configured stop time."""
    from ..live.smartapi_feed import stream as ws_stream
    from .live_index import IndexSession, needed_symbols
    notifier = notifier or get_notifier()
    out = day_dir(d, base)
    sess = IndexSession(d, notifier)
    hb = out / "heartbeat.json"
    late = out / "late_start.json"
    # The live feed starts at once; its bars are held in `buf` until `prepare` has (a) on a late
    # start, fetched today's finished candles, and (b) silently replayed the saved bars after a
    # restart. Then the held bars are added, so no 5-min slot is lost while preparing.
    gate = threading.Lock()
    prep = {"ready": False, "buf": [], "cut": None, "filled": False}

    def keep(df: pd.DataFrame) -> None:
        if df is not None and len(df):
            f = out / "bars_5m.csv"
            df.to_csv(f, mode="a", header=not f.exists(), index=False)

    def prepare() -> None:
        try:
            now = pd.Timestamp.now(tz=IST)
            if not (out / "bars_5m.csv").exists() and now >= pd.Timestamp(f"{d} 09:20").tz_localize(IST):
                # started after the first bar closed: fetch today's finished candles so the day's
                # features (open, range, since-open moves) are right. Signals on those bars were never
                # sent; they go to the system's paper book only (IndexSession.late_until).
                from ..clean.sessions import tag_bars
                from ..live.smartapi_feed import today_bars
                bars, cut = today_bars(needed_symbols())
                if bars:
                    tag_bars(pd.DataFrame(bars), 5).to_csv(out / "bars_5m.csv", index=False)
                    late.write_text(json.dumps({"until": cut.isoformat(), "bars": len(bars)}))
                    log.info("late start: filled %d bars up to %s", len(bars), cut)
                    prep["filled"] = True
            if late.exists():
                sess.late_until = pd.Timestamp(json.loads(late.read_text())["until"])
                prep["cut"] = sess.late_until
            if (out / "bars_5m.csv").exists():       # restarted mid-day: rebuild trackers / journal / taps silently
                n = sess.resume(out / "bars_5m.csv")
                log.info("resumed %d bars from the saved file (nothing re-sent)", n)
                sess.close(out)
        except Exception:
            log.exception("preparing today's bars failed; continuing with the live feed only")
            notifier.send("error", "⚠️ Could not fill today's earlier bars; signals use live bars only. Check the log.",
                          "WARN", dedup_key=f"fill_err:{d}", audience="admin")
        finally:
            with gate:
                if prep["filled"]:                   # bars that closed while THIS start was filling were never live
                    sess.late_until = pd.Timestamp.now(tz=IST)
                    info = json.loads(late.read_text())
                    late.write_text(json.dumps({**info, "until": sess.late_until.isoformat(),
                                                "filled_until": info.get("filled_until", info["until"])}))
                for df in prep["buf"]:
                    if prep["cut"] is not None:
                        df = df[df["bar_start"] >= prep["cut"]]      # the filled bar wins over a partial live one
                    keep(df)
                    sess.on_bars(df, process=False)
                prep["buf"], prep["ready"] = [], True

    def on_bars(intraday: pd.DataFrame, hourly: pd.DataFrame) -> None:
        with gate:
            if not prep["ready"]:
                if intraday is not None and len(intraday):
                    prep["buf"].append(intraday)
                return
        keep(intraday)
        sess.on_bars(intraday, process=False)        # scored by on_health once the slot settles

    def score(now, final: bool = False) -> None:
        if not (prep["ready"] or final):
            return
        try:
            n0 = len(sess.seen_bars)
            sess.process_ready(pd.Timestamp(now) - pd.Timedelta(seconds=SETTLE_S))
            if len(sess.seen_bars) > n0:
                sess.close(out)              # keep the day's files current (crash-safe)
        except Exception:                    # never let one bad bar kill the feed
            log.exception("scoring failed")
            notifier.send("error", "⚠️ Signal engine error on a bar (feed continues). Check the log.",
                          "WARN", dedup_key=f"engine_err:{d}", audience="admin")

    def on_health(h: dict) -> None:
        h = {**h, "pid": __import__("os").getpid(), "written": pd.Timestamp.now(tz=IST).to_pydatetime().isoformat()}
        tmp = hb.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(h, default=str))
            tmp.replace(hb)
        except OSError:              # Windows: the daemon / dashboard is reading it this instant; next second
            pass
        score(pd.Timestamp.now(tz=IST))

    threading.Thread(target=prepare, daemon=True).start()
    ws_stream(on_bars, symbols=needed_symbols(), stop_at=ops_cfg()["schedule"]["stream_stop"], on_health=on_health)
    score(pd.Timestamp.now(tz=IST) + pd.Timedelta(hours=1), final=True)   # anything left after the close
    sess.close(out)
    return f"{len(sess.seen_bars)} bars, {len(sess.sent_signals)} signals"


# ------------------------------------------------------------------ close / eod
def load_saved_bars(f: Path) -> pd.DataFrame:
    b = pd.read_csv(f)
    for c in ("bar_start", "bar_end", "available_at"):
        if c in b:
            b[c] = pd.to_datetime(b[c], utc=True).dt.tz_convert(IST)
    b["date"] = pd.to_datetime(b["date"]) if "date" in b else b["bar_start"].dt.tz_localize(None).dt.normalize()
    return b


def close(d: date, notifier=None, base: Path | None = None) -> str:
    """Make sure today's files exist. If the stream died, rebuild the day from the saved bars
    (silently: the rebuild uses a dry notifier, so nothing is re-sent)."""
    out = day_dir(d, base)
    if (out / "track_n_today.parquet").exists() and (out / "journal.json").exists():
        msg = "ok"
    else:
        f = out / "bars_5m.csv"
        if not f.exists():
            return "no bars today"
        from ..notify.notifier import DryRunNotifier
        from .live_index import IndexSession
        b = load_saved_bars(f)
        s = IndexSession(d, DryRunNotifier(base=out / "rebuild"))
        for _, g in b.sort_values("bar_start").groupby("bar_start"):
            s.on_bars(g)
        s.close(out)
        msg = "rebuilt from saved bars"
    f = out / "bars_5m.csv"
    if f.exists():
        load_saved_bars(f).to_parquet(out / "bars_5m.parquet", index=False)
    return msg


def eod(d: date, notifier=None, base: Path | None = None) -> str:
    from ..reports.eod import build_eod, save
    out = day_dir(d, base)
    if not (out / "track_n_today.parquet").exists():
        return "skipped: no session files"
    rep = build_eod(out)
    save(rep, out, None if base is None else base / "_ops")     # replays keep their own journal
    notifier = notifier or get_notifier()
    notifier.send("eod", rep["text"], "WARN", dedup_key=f"eod:{d}")
    return f"{len(rep['signals'])} signals reported"


# ------------------------------------------------------------------ nightly / weekly
def _run(args: list[str], timeout_min: float) -> None:
    log.info(">>> %s", " ".join(args))
    subprocess.run([PY, *args], check=True, timeout=timeout_min * 60)


def nightly(d: date, notifier=None, base: Path | None = None) -> str:
    t = ops_cfg()["timeouts_min"]["nightly"]
    _run(["-m", "src.run_all", "--evening", "--index"], t)
    return "data refreshed"


def weekly(d: date, notifier=None, base: Path | None = None) -> str:
    """Re-run the rules study and the model gates on the latest data. A model is only ever
    'promoted' (alerts lose the PAPER tag) when the gates say GO; every run is logged."""
    t = ops_cfg()["timeouts_min"]["weekly"]
    gp = PATHS.reports.parent / "models" / "index" / "gate_status.json"
    before = json.loads(gp.read_text())["status"] if gp.exists() else "NONE"
    _run(["-m", "src.model.index_study"], t)
    _run(["-m", "src.model.index_train"], t)
    after = json.loads(gp.read_text())["status"]
    old = gp.with_name("gate_status_index_train.json")      # the retrained old model's own verdict
    old_status = json.loads(old.read_text())["status"] if old.exists() else "NONE"
    with open(OPS / "promotions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": pd.Timestamp.now(tz=IST).to_pydatetime().isoformat(), "before": before,
                            "after": after, "index_train": old_status}) + "\n")
    from ..reports.weekly import build_weekly
    from ..reports.weekly import save as save_weekly
    notifier = notifier or get_notifier()
    rep = build_weekly(pd.Timestamp(d))
    save_weekly(rep)
    notifier.send("weekly_scorecard", rep["text"], "WARN", dedup_key=f"weeklyscore:{d}")
    notifier.send("weekly", f"🗓 Weekly model check: live status {after} (was {before}); "
                  f"old index model retrained: {old_status}. "
                  + ("Alerts stay PAPER." if after == "NO_GO" else
                     "No change to the live model." if after == before else
                     "Status changed: review reports/index_model_report.md."),
                  "WARN" if after != before else "INFO", dedup_key=f"weekly:{d}", audience="admin")
    return after


JOBS = {"morning": morning, "kit": kit, "stream": stream, "close": close, "eod": eod, "nightly": nightly,
        "weekly": weekly}
