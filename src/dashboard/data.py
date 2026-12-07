"""Read-only loaders for the dashboard. Everything comes from files the daemon already writes;
the dashboard never talks to the broker or Telegram."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.common.config import PATHS, ROOT

SOURCES = {"Live": PATHS.live, "Practice replays": ROOT / "data" / "replay"}
OPS = {"Live": ROOT / "data" / "ops", "Practice replays": ROOT / "data" / "replay" / "_ops"}
GATE = ROOT / "models" / "index" / "gate_status.json"


def _json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except (ValueError, OSError):
        return None


def days(source: str) -> list[str]:
    base = SOURCES[source]
    if not base.exists():
        return []
    out = [p.name for p in base.iterdir() if p.is_dir() and p.name[:2] == "20"
           and any((p / f).exists() for f in ("track_n_today.parquet", "kit.md", "kit.json"))]
    return sorted(out, reverse=True)


@st.cache_data(ttl=20)
def day_bundle(source: str, day: str) -> dict:
    d = SOURCES[source] / day
    tn = pd.read_parquet(d / "track_n_today.parquet") if (d / "track_n_today.parquet").exists() else pd.DataFrame()
    outbox = []
    if (d / "outbox.jsonl").exists():
        outbox = [json.loads(x) for x in (d / "outbox.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    kit = _json(d / "kit.json")
    if kit is None and source == "Practice replays":
        kit = _kit_live_fallback(day)
    return {"tn": tn, "outbox": outbox, "kit": kit, "kit_text": (d / "kit.md").read_text(encoding="utf-8")
            if (d / "kit.md").exists() else None, "journal": _json(d / "journal.json") or [],
            "state": _json(d / "monitor_state.json"), "eod": _json(d / "eod.json"),
            "heartbeat": _json(d / "heartbeat.json"), "dir": str(d)}


def _kit_live_fallback(day: str):
    return _json(PATHS.live / day / "kit.json")


@st.cache_data(ttl=60)
def kit_for(day: str) -> dict | None:
    """Morning-kit numbers for a day (replay folders keep only the text, so rebuild if needed)."""
    k = _json(PATHS.live / day / "kit.json")
    if k is not None:
        return k
    try:
        from src.reports.premarket import build_kit
        k = build_kit(pd.Timestamp(day).date())
        k.pop("text", None)
        return json.loads(json.dumps(k, default=float))
    except Exception:
        return None


@st.cache_data(ttl=60)
def journal(source: str) -> pd.DataFrame:
    f = OPS[source] / "journal.parquet"
    if not f.exists():
        return pd.DataFrame()
    from src.reports.weekly import add_costs, load_journal
    from src.strategy import model_cfg
    j = load_journal(OPS[source])
    return add_costs(j, model_cfg("index.yaml")) if len(j) else j


@st.cache_data(ttl=300)
def gate() -> dict:
    return _json(GATE) or {"status": "NO_GO", "paper": True}


@st.cache_data(ttl=3600)
def rules_study() -> pd.DataFrame:
    """Dev-period (Jan 2016 – Sep 2024) results per rule for the 1R target profile, after costs."""
    from src.strategy import model_cfg
    cfg = model_cfg("index.yaml")
    f = ROOT / "data" / "model" / cfg["data"]["events_file"]
    if not f.exists():
        return pd.DataFrame()
    from src.model.index_study import stats
    from src.reports.signal_card import reasons_cfg
    ev = pd.read_parquet(f)
    ev = ev[ev["path_ok"]]
    dd = np.sort(pd.read_parquet(PATHS.features / cfg["data"]["track"], columns=["date"])["date"].unique())
    cut = dd[int(len(dd) * (1 - cfg["model"]["holdout_frac"]))]
    dev = ev[ev["date"] < cut]
    lot = int(cfg["instrument"]["lot_size"])
    names = reasons_cfg()["rule_names"]
    rows = []
    for p in ["p05", "p1", "p2", "eod"]:
        for sid, g in dev.groupby("strategy_id"):
            rows.append({"profile": p, "rule": names.get(sid, sid), **stats(g, p, lot)})
    out = pd.DataFrame(rows)
    out.attrs["period"] = (str(pd.Timestamp(dd[0]).date()), str(pd.Timestamp(cut).date()))
    return out


@st.cache_data(ttl=300)
def weekly_reports(source: str = "Live") -> list[dict]:
    if source != "Live":                      # practice: build a scorecard over the replayed days
        ds = days(source)
        if not ds:
            return []
        from src.reports.weekly import build_weekly
        r = build_weekly(pd.Timestamp(ds[0]), 7, base=OPS[source], live_base=SOURCES[source])
        return [json.loads(json.dumps(r, default=float))]
    d = ROOT / "data" / "ops" / "weekly"
    if not d.exists():
        return []
    out = []
    for f in sorted(d.glob("*.json"), reverse=True):
        r = _json(f)
        if r:
            r["text"] = (f.with_suffix(".md")).read_text(encoding="utf-8") if f.with_suffix(".md").exists() else ""
            out.append(r)
    return out


def job_states(day: str) -> dict:
    return _json(ROOT / "data" / "ops" / "state" / f"{day}.json") or {}


def data_freshness() -> dict:
    out = {}
    try:
        d = pd.read_parquet(PATHS.processed / "daily_prices.parquet", columns=["symbol", "date"])
        out["Daily prices (NSE / Yahoo)"] = str(pd.Timestamp(d[d.symbol == "NIFTY50"]["date"].max()).date())
    except Exception:
        pass
    try:
        b = pd.read_parquet(PATHS.processed / "intraday" / "interval=5m.parquet", columns=["symbol", "date"],
                            filters=[("symbol", "==", "NIFTY50")])
        out["Nifty 5-minute bars (Angel One)"] = str(pd.Timestamp(b["date"].max()).date())
    except Exception:
        pass
    try:
        t = pd.read_parquet(PATHS.features / "track_n_daily.parquet", columns=["session_date"])
        out["Morning-kit context ready for"] = str(pd.Timestamp(t["session_date"].max()).date())
    except Exception:
        pass
    return out
