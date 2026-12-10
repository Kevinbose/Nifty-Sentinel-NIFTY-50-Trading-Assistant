"""End-of-day report (sent ~15:45 IST): what the day did, every signal's outcome and WHY.

    .venv/Scripts/python -m src.reports.eod [--date 2026-12-04] [--send] [--dir data/live/<date>]

"Why" is a fixed checklist (no AI text), checked in this order:
  stopped within 3 bars of entry            -> false breakout / immediate reversal
  went >= 0.8 x risk in favour, then failed -> nearly worked, reversed before the target
  a key level sat between entry and target and price turned there -> rejected at that level
  VIX up >= 5% from entry to exit           -> fear rose during the trade
  breadth (stocks above VWAP) swung >= 20 points against the trade
  BankNifty moved against the trade by >= 0.3% relative to Nifty
  time exit                                 -> no follow-through
Two books: "Your trades" (cards Telegram sent + what the trader tapped) and "System's paper trades"
(every model signal, sent or held, with what it would have done).
"""
from __future__ import annotations

import argparse
import html
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..common.config import PATHS, ROOT
from ..ops.tracker import TradeTracker
from ..reports.premarket import LEVEL_NAMES
from ..reports.signal_card import reasons_cfg
from ..strategy import model_cfg

log = logging.getLogger("eod")
OPS = ROOT / "data" / "ops"


def simulate(sig: dict, tn: pd.DataFrame, vertical: str) -> tuple[dict, pd.DataFrame]:
    sbar = pd.Timestamp(sig["signal_time"]) - pd.Timedelta(minutes=5)        # signal_time = bar close
    after = tn[tn["bar_start"] > sbar]
    mb = sig.get("max_bars")
    tr = TradeTracker(sig["signal_id"], int(sig["side"]), float(sig["stop"]), float(sig.get("rr") or 1.0), vertical,
                      max_bars=int(mb) if mb is not None and np.isfinite(float(mb)) else None)
    evs, used = [], []
    for b in after.to_dict("records"):
        evs += tr.on_bar(b)
        used.append(b)
        if tr.done:
            break
    if not evs or evs[0].kind == "cancel":
        return {"outcome": "cancel"}, pd.DataFrame(used)
    last = evs[-1]
    out = {"entry": tr.entry, "entry_time": str(evs[0].time), "risk": tr.risk, "target": tr.target,
           "outcome": last.kind if tr.done else "open", "exit": last.price if tr.done else np.nan,
           "exit_time": str(last.time), "pts": last.pts if tr.done else np.nan,
           "mfe": (tr.result or {}).get("mfe", np.nan), "mae": (tr.result or {}).get("mae", np.nan),
           "bars": len(used)}
    return out, pd.DataFrame(used)


def explain(sig: dict, res: dict, path: pd.DataFrame, levels: dict[str, float]) -> list[str]:
    side, oc = int(sig["side"]), res.get("outcome")
    why = []
    if oc == "target":
        mins = int((pd.Timestamp(res["exit_time"]) - pd.Timestamp(res["entry_time"])).total_seconds() / 60) + 5
        return [f"Worked: target reached in about {mins} min."]
    if oc == "cancel":
        return ["Never entered: the next bar opened beyond the stop."]
    risk = res.get("risk") or np.nan
    if oc == "stop" and np.isfinite(risk) and res.get("mfe", 0) >= risk:
        return ["Target and stop were both touched inside one wild 5-min bar; counted as a stop "
                "(we can't know which came first, so the backtest assumes the worse)."]
    if oc == "stop" and res.get("bars", 99) <= 3:
        why.append("False breakout: reversed almost immediately (stopped within 15 min).")
    want = abs((res.get("target") or np.nan) - res.get("entry", np.nan)) if res.get("target") else risk
    if np.isfinite(want) and res.get("mfe", 0) >= 0.8 * want and oc in ("stop", "time_exit"):
        why.append(f"Nearly worked: was {res['mfe']:+.0f} pts in favour (target {want:.0f}) before turning.")
    if len(path) and np.isfinite(risk):
        best = path["high"].max() if side > 0 else path["low"].min()
        entry, tgt = res["entry"], res.get("target") or res["entry"] + side * risk
        lo, hi = sorted([entry, tgt])
        near = [(n, v) for n, v in levels.items() if lo < v < hi and abs(best - v) <= 0.15 * risk]
        if near:
            n, v = near[0]
            why.append(f"Turned at {LEVEL_NAMES.get(n, n)} ({v:,.0f}) before the target.")
        first, last = path.iloc[0], path.iloc[-1]
        for col, thr, fmt, txt in (
            ("nx_vix", 0.05, lambda a, b: f"{(b / a - 1) * 100:+.0f}%", "VIX rose {v} during the trade (fear up)."),
        ):
            if col in path and pd.notna(first.get(col)) and pd.notna(last.get(col)) and first[col] > 0 \
                    and last[col] / first[col] - 1 >= thr and oc != "target":
                why.append(txt.format(v=fmt(first[col], last[col])))
        if "nx_above_vwap_pct" in path and pd.notna(first.get("nx_above_vwap_pct")) and pd.notna(last.get("nx_above_vwap_pct")):
            d = (last["nx_above_vwap_pct"] - first["nx_above_vwap_pct"]) * side
            if d <= -0.20:
                why.append(f"Breadth turned against the trade (stocks above VWAP {first['nx_above_vwap_pct'] * 100:.0f}% → "
                           f"{last['nx_above_vwap_pct'] * 100:.0f}%).")
        if "nx_bnf_rel" in path and pd.notna(first.get("nx_bnf_rel")) and pd.notna(last.get("nx_bnf_rel")):
            d = (last["nx_bnf_rel"] - first["nx_bnf_rel"]) * side
            if d <= -0.003:
                why.append(f"BankNifty pulled the other way ({d * 100:+.1f}% vs Nifty).")
    if oc == "time_exit":
        why.append("No follow-through: drifted until the time exit.")
    return why or ["Normal stop: price simply went the other way (no single clear cause)."]


def day_summary(tn: pd.DataFrame, atr: float) -> dict:
    o, h, l, c = tn["open"].iloc[0], tn["high"].max(), tn["low"].min(), tn["close"].iloc[-1]
    rng = h - l
    body = c - o
    if rng >= 1.2 * atr and abs(body) >= 0.6 * rng:
        kind = "strong trend day " + ("up" if body > 0 else "down")
    elif abs(body) >= 0.5 * rng:
        kind = "trend day " + ("up" if body > 0 else "down")
    elif rng <= 0.6 * atr:
        kind = "quiet range day"
    else:
        kind = "two-way (choppy) day"
    return {"open": o, "high": h, "low": l, "close": c, "range": rng, "range_atr": rng / atr, "type": kind,
            "bars": len(tn)}


def build_eod(day_dir: Path, cfg: dict | None = None) -> dict:
    cfg = cfg or model_cfg("index.yaml")
    tn = pd.read_parquet(day_dir / "track_n_today.parquet").sort_values("bar_start", kind="stable")
    # one row per 5-min slot inside the session (a late tick once re-emitted a closed bar, 10 Dec 2026)
    tn = tn.drop_duplicates("bar_start", keep="first")
    hm = tn["bar_start"].dt.strftime("%H:%M")
    tn = tn[(hm >= "09:15") & (hm <= "15:25")].reset_index(drop=True)
    journal = json.loads((day_dir / "journal.json").read_text()) if (day_dir / "journal.json").exists() else []
    st = json.loads((day_dir / "monitor_state.json").read_text())
    levels, atr, pc = st["levels"], st["atr"], st["prev_close"]
    names = reasons_cfg()["rule_names"]
    rows = []
    for j in journal:
        res, path = simulate({**j, "stop": j["stop"]}, tn, cfg["barriers"]["vertical"])
        rows.append({**j, **{k: v for k, v in res.items()}, "why": explain(j, res, path, levels)})
    ds = day_summary(tn, atr)
    ob = [json.loads(x) for x in (day_dir / "outbox.jsonl").read_text(encoding="utf-8").splitlines()] \
        if (day_dir / "outbox.jsonl").exists() else []
    alerts = pd.Series([r["type"] for r in ob if r["type"] not in ("digest", "kit", "eod")]).value_counts().to_dict()
    rep = {"date": day_dir.name, "day": ds, "prev_close": pc, "atr": atr, "signals": rows, "alerts": alerts}
    rep["text"] = render(rep, names)
    return rep


def is_held(s: dict) -> bool:
    """A pick kept from Telegram and outside the system's tested book (older journals: inferred)."""
    h = s.get("held")
    if h is not None and str(h).lower() in ("true", "false"):
        return str(h).lower() == "true"
    return not s.get("sent") and not s.get("system", True)


def render(r: dict, names: dict) -> str:
    def e(x):
        return html.escape(str(x), quote=False)
    d, pc = r["day"], r["prev_close"]
    lines = [f"<b>🌇 Nifty end of day — {pd.Timestamp(r['date']):%a %d %b %Y}</b>",
             f"Close {d['close']:,.0f} ({d['close'] - pc:+,.0f} pts, {(d['close'] / pc - 1) * 100:+.2f}%) · "
             f"range {d['low']:,.0f}–{d['high']:,.0f} ({d['range']:,.0f} pts = {d['range_atr']:.1f}× ATR)",
             f"Day type: {e(d['type'])}"]
    icon = {"target": "🎯", "stop": "🛑", "time_exit": "⏰", "cancel": "↩️", "open": "…"}

    def pts_txt(s):
        p = s.get("pts")
        return f"{p:+,.0f} pts" if p is not None and np.isfinite(p) else ""

    def line(s, extra=""):
        word = "BUY" if s["side"] > 0 else "SELL"
        name = "model" if s["rule"] == "model" else names.get(s["rule"], s["rule"])
        conf = f" ({s['p'] * 100:.0f}%)" if s.get("p") is not None else ""
        return (f"{icon.get(s.get('outcome'), '')} {pd.Timestamp(s['signal_time']):%H:%M} {word} {e(name)}{conf}: "
                f"{e(str(s.get('outcome', '?')).replace('_', ' '))} {pts_txt(s)}{extra}")
    sent = [s for s in r["signals"] if s.get("sent")]
    took = [s for s in sent if s.get("decision") == "Took it"]
    # --- the trader's book: what Telegram sent and what he tapped
    lines += ["", f"<b>Your trades (Telegram)</b>: {len(sent)} card(s) sent, you took {len(took)}"]
    for s in sent:
        lines.append(line(s, f" · you: {e(s.get('decision', '–'))}"))
        lines += [f"   • {e(w)}" for w in s["why"][:2]]
    if took:
        tp = sum(s["pts"] for s in took if s.get("pts") is not None and np.isfinite(s["pts"]))
        lines.append(f"Your taken trades: {tp:+,.0f} index pts before costs (if held to the system's exit).")
    extra = [s for s in sent if not s.get("system", True)]
    if extra:
        n_beyond = sum(1 for s in extra if s.get("extra") == "beyond")
        n_late = sum(1 for s in extra if s.get("extra") == "late")
        n_open = len(extra) - n_beyond - n_late
        parts = []
        if n_open:
            parts.append(f"{n_open} came while the system's own paper trade was still open")
        if n_beyond:
            parts.append(f"{n_beyond} were the model's picks 5–8 of the day")
        if n_late:
            parts.append(f"{n_late} were its 9th or later picks (these lost money on average in testing)")
        lines.append("Outside the tested list: " + "; ".join(parts) + ".")
    # --- the system's own paper book: the tested trade list (one open trade at a time, every signal followed)
    held = [s for s in r["signals"] if is_held(s)]
    if held:
        hp = sum(s["pts"] for s in held if s.get("pts") is not None and np.isfinite(s["pts"]))
        lines += ["", f"<b>Held from you</b>: {len(held)} pick(s) not sent (not signals) · "
                      f"{hp:+,.0f} pts before costs if each had been taken"]
        for s in held[:12]:
            lines.append(line(s, f" ({e(s.get('skip_reason') or 'held')})"))
    allp = [s for s in r["signals"] if s.get("system", True)]
    tot = sum(s["pts"] for s in allp if s.get("pts") is not None and np.isfinite(s["pts"]))
    wins = sum(1 for s in allp if s.get("outcome") == "target")
    lines += ["", f"<b>System's paper trades</b>: {len(allp)} signal(s), {wins} hit target · "
                  f"{tot:+,.0f} pts before costs"]
    for s in allp[:10]:
        lines.append(line(s, "" if s.get("sent") else f" (not sent to you: {e(s.get('skip_reason', ''))})"))
    if not allp:
        lines.append("The model found no trade worth its costs today.")
    if r["alerts"]:
        lines += ["", "Alerts today: " + ", ".join(f"{k.replace('_', ' ')} ×{v}" for k, v in r["alerts"].items())]
    lines += ["", f"Data: {d['bars']} of 75 five-minute bars received."]
    return "\n".join(lines)


def save(rep: dict, day_dir: Path, ops_dir: Path | None = None) -> None:
    (day_dir / "eod.md").write_text(rep["text"], encoding="utf-8")
    (day_dir / "eod.json").write_text(json.dumps({k: v for k, v in rep.items() if k != "text"}, indent=1, default=str),
                                      encoding="utf-8")
    if rep["signals"]:
        j = pd.DataFrame(rep["signals"]).assign(why=lambda d: d["why"].map(" | ".join))
        jf = (ops_dir or OPS) / "journal.parquet"
        jf.parent.mkdir(parents=True, exist_ok=True)
        if jf.exists():
            old = pd.read_parquet(jf)
            j = pd.concat([old[~old["signal_id"].isin(j["signal_id"])], j], ignore_index=True)
        for c in j.columns:
            if j[c].dtype == object:
                j[c] = j[c].astype(str)
        j.to_parquet(jf, index=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=str(pd.Timestamp.now(tz="Asia/Kolkata").date()))
    ap.add_argument("--dir", default=None)
    ap.add_argument("--send", action="store_true")
    a = ap.parse_args()
    dd = Path(a.dir) if a.dir else PATHS.live / a.date
    rep = build_eod(dd)
    save(rep, dd)
    print(rep["text"].encode("ascii", "replace").decode())
    if a.send:
        from ..notify import get_notifier
        get_notifier().send("eod", rep["text"], "WARN", dedup_key=f"eod:{rep['date']}")


if __name__ == "__main__":
    main()
