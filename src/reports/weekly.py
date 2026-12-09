"""Weekly scorecard (Saturday): are the live signals behaving like the 10-year test said they would?

    .venv/Scripts/python -m src.reports.weekly [--end 2026-12-12] [--days 7] [--send]

For the week and for all live history so far: signals sent, win %, average points before and after
costs, compared with the backtest's win % for the same rules (with a 95% range: with few trades a
big gap can still be luck). Also: what the trader did (Took / Skipped / Exited buttons) and how
those trades went, feed uptime, and the model gate status.
Writes data/ops/weekly/<end>.md and .json (the dashboard reads them).
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..common.config import PATHS, ROOT
from ..labels.profiles import FnoCosts
from ..strategy import model_cfg
from .signal_card import gate_status, reasons_cfg, rule_history

log = logging.getLogger("weekly")
OPS = ROOT / "data" / "ops"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def load_journal(base: Path | None = None) -> pd.DataFrame:
    f = (base or OPS) / "journal.parquet"
    if not f.exists():
        return pd.DataFrame()
    j = pd.read_parquet(f)
    j["date"] = pd.to_datetime(j["date"])
    for c in ("side", "entry", "exit", "pts", "mfe", "mae", "risk", "ref_entry", "stop", "vix", "dte", "vix_exit"):
        if c in j:
            j[c] = pd.to_numeric(j[c], errors="coerce")
    j["sent"] = j["sent"].astype(str).str.lower().eq("true")
    return j


def _minute(ts) -> float:
    t = pd.Timestamp(ts)
    return float(t.hour * 60 + t.minute - (9 * 60 + 15))


def add_costs(j: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """net_pts = rupees per lot after costs / lot size. Model signals are scored on the instrument the
    model was tested on (the ATM option, sold when instrument.option_dir = sell) when the journal has the
    entry VIX and days to expiry; expiry day and older rows fall back to futures, as in the study."""
    fc = FnoCosts(cfg)
    lot = fc.lot

    def net(r):
        if not (np.isfinite(r.get("entry", np.nan)) and np.isfinite(r.get("exit", np.nan))):
            return np.nan
        if r.get("rule") == "model" and pd.notna(r.get("vix")) and pd.notna(r.get("dte"))                 and pd.notna(r.get("entry_time")) and pd.notna(r.get("exit_time")):
            m0 = _minute(r["entry_time"])
            o = fc.option(int(r["side"]), r["entry"], r["exit"], float(r["vix"]), float(r["dte"]),
                          max(_minute(r["exit_time"]) + 5 - m0, 0.0),
                          vix_exit=float(r["vix_exit"]) if pd.notna(r.get("vix_exit")) else None, minute_entry=m0)
            if np.isfinite(o["net_rs"]):
                return o["net_rs"] / lot
        return fc.futures(int(r["side"]), r["entry"], r["exit"])["net_rs"] / lot
    j = j.copy()
    j["net_pts"] = j.apply(net, axis=1)
    return j


def load_feedback(days: list[pd.Timestamp], base: Path | None = None) -> pd.DataFrame:
    rows = []
    for d in days:
        f = (base or PATHS.live) / str(pd.Timestamp(d).date()) / "feedback.jsonl"
        if f.exists():
            rows += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    fb = pd.DataFrame(rows)
    if fb.empty:
        return fb
    return fb.sort_values("ts").groupby("signal_id").last().reset_index()      # last button wins


def block(t: pd.DataFrame, hist: dict) -> dict:
    t = t[t["outcome"].isin(["target", "stop", "time_exit"])]
    n = len(t)
    wins = int((t["net_pts"] > 0).sum())
    exp_w = []
    for r in t.itertuples():
        h = hist.get((r.rule, int(r.side)))
        if h:
            exp_w.append(h["win_%"])
    exp = float(np.mean(exp_w)) if exp_w else np.nan
    lo, hi = wilson(wins, n)
    return {"trades": n, "wins": wins, "win_%": 100 * wins / n if n else np.nan, "win_range": [lo, hi],
            "backtest_win_%": exp, "gross_pts": float(t["pts"].sum()) if n else 0.0,
            "net_pts": float(t["net_pts"].sum()) if n else 0.0,
            "avg_net_pts": float(t["net_pts"].mean()) if n else np.nan,
            "in_line": bool(n == 0 or not np.isfinite(exp) or lo <= exp <= hi)}


def build_weekly(end: pd.Timestamp | None = None, days: int = 7, base: Path | None = None,
                 live_base: Path | None = None) -> dict:
    cfg = model_cfg("index.yaml")
    end = pd.Timestamp(end or pd.Timestamp.now(tz="Asia/Kolkata").date())
    start = end - pd.Timedelta(days=days - 1)
    j = load_journal(base)
    hist = rule_history(cfg["data"]["events_file"], cfg["primary_profile"],
                        int(cfg["instrument"]["lot_size"]) * int(cfg["instrument"].get("lots", 1)))
    hist = dict(hist)
    g = gate_status()
    if str(g.get("source", "")).startswith("bar_model"):   # model signals: expected win % = its out-of-sample record
        w = ((g.get("model") or {}).get("stats") or {}).get("win_%")
        if w is not None:
            hist.update({("model", 1): {"win_%": w}, ("model", -1): {"win_%": w}})
    out = {"end": str(end.date()), "start": str(start.date()), "gate": g.get("status", "NO_GO")}
    if j.empty:
        out.update(week={}, all={}, by_rule=[], trader={}, days=[])
        out["text"] = render(out)
        return out
    j = add_costs(j, cfg)
    wk = j[(j["date"] >= start) & (j["date"] <= end)]
    sent_wk, sent_all = wk[wk["sent"]], j[j["sent"]]
    out["week"] = block(sent_wk, hist)
    out["all"] = block(sent_all, hist)
    sysm = wk["system"].fillna(True).astype(bool) if "system" in wk else pd.Series(True, index=wk.index)
    out["all_rules_week"] = block(wk[sysm], hist)    # the system's tested book (sent or not)
    names = reasons_cfg()["rule_names"]
    by = []
    for (rule, side), g in sent_all.groupby(["rule", "side"]):
        b = block(g, hist)
        by.append({"rule": names.get(rule, rule), "side": "BUY" if side > 0 else "SELL", **b})
    out["by_rule"] = by
    fb = load_feedback(sorted(j["date"].unique()), live_base)
    tr = {}
    if not fb.empty:
        m = sent_all.merge(fb[["signal_id", "action"]], on="signal_id", how="left")
        for act in ("took", "skipped", "exited"):
            g = m[m["action"] == act]
            tr[act] = {"n": len(g), "net_pts": float(g["net_pts"].sum()) if len(g) else 0.0}
        tr["no_answer"] = int(m["action"].isna().sum())
    out["trader"] = tr
    daily = []
    for d in pd.date_range(start, end):
        f = (live_base or PATHS.live) / str(d.date()) / "eod.json"
        if f.exists():
            e = json.loads(f.read_text())
            daily.append({"date": str(d.date()), "close": e["day"]["close"], "type": e["day"]["type"],
                          "bars": e["day"]["bars"], "signals": len(e["signals"])})
    out["days"] = daily
    out["text"] = render(out)
    return out


def render(r: dict) -> str:
    def e(x):
        return html.escape(str(x), quote=False)
    lines = [f"<b>🗓 Weekly scorecard — {pd.Timestamp(r['start']):%d %b} to {pd.Timestamp(r['end']):%d %b %Y}</b>"]
    w = r.get("week") or {}
    if not w or not w.get("trades"):
        lines.append("No completed signals this week.")
    else:
        lines += [f"Cards sent to you: {w['trades']} · won {w['wins']} ({w['win_%']:.0f}%)",
                  f"Points: {w['gross_pts']:+,.0f} before costs, {w['net_pts']:+,.0f} after costs "
                  f"(1 lot of the tested trade ≈ {'+' if w['net_pts'] >= 0 else '−'}₹{abs(w['net_pts']) * 65:,.0f})",
                  f"Backtest expected about {w['backtest_win_%']:.0f}% wins; with only {w['trades']} trades the "
                  f"true rate could be {w['win_range'][0]:.0f}–{w['win_range'][1]:.0f}%. "
                  + ("This week is in line with the test." if w["in_line"] else "This week is OUTSIDE that range: worth a look.")]
    pb = r.get("all_rules_week") or {}
    if pb.get("trades"):
        lines += ["", f"<b>System's paper book</b> (the tested list, one trade at a time): {pb['trades']} trades, "
                      f"{pb['win_%']:.0f}% wins, {pb['net_pts']:+,.0f} pts after costs"]
    a = r.get("all") or {}
    if a.get("trades"):
        lines += ["", f"<b>Since going live</b>: {a['trades']} signals, {a['win_%']:.0f}% wins, "
                      f"{a['net_pts']:+,.0f} pts after costs (avg {a['avg_net_pts']:+.1f}/trade)"]
    t = r.get("trader") or {}
    if t:
        lines += ["", "<b>Your buttons</b>: " + " · ".join(
            f"{k} {v['n']} ({v['net_pts']:+,.0f} pts)" for k, v in t.items() if isinstance(v, dict))
            + (f" · no answer {t.get('no_answer', 0)}" if t.get("no_answer") else "")]
    if r.get("days"):
        up = sum(d["bars"] for d in r["days"]) / (75 * len(r["days"])) * 100
        lines += ["", f"Feed: {len(r['days'])} days recorded, {up:.0f}% of 5-min bars received."]
    lines += ["", f"Model check: <b>{e(r.get('gate', 'NO_GO'))}</b>"
              + (" — alerts stay PAPER (practice only)." if r.get("gate", "NO_GO") == "NO_GO" else "")]
    return "\n".join(lines)


def save(rep: dict, base: Path | None = None) -> Path:
    d = (base or OPS) / "weekly"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{rep['end']}.md").write_text(rep["text"], encoding="utf-8")
    (d / f"{rep['end']}.json").write_text(json.dumps({k: v for k, v in rep.items() if k != "text"},
                                                     indent=1, default=float), encoding="utf-8")
    return d / f"{rep['end']}.md"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", default=None)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--send", action="store_true")
    a = ap.parse_args()
    rep = build_weekly(pd.Timestamp(a.end) if a.end else None, a.days)
    save(rep)
    print(rep["text"].encode("ascii", "replace").decode())
    if a.send:
        from ..notify import get_notifier
        get_notifier().send("weekly_scorecard", rep["text"], "WARN", dedup_key=f"weeklyscore:{rep['end']}")


if __name__ == "__main__":
    main()
