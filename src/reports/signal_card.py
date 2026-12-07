"""Signal card: the Telegram message for one index buy/sell signal. Fixed templates only.

Contents: direction, rule, entry zone + "don't chase beyond", stop, target(s), exit-by time, the
rule's measured history (win %, break-even %, net points after costs), an ATM option estimate and
three plain reasons (configs/reasons.yaml). Tagged PAPER until the gates say GO.
"""
from __future__ import annotations

import html
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from ..common.config import PATHS, load_yaml
from ..labels.profiles import FnoCosts

CHASE_R = 0.25          # don't enter more than 0.25 x risk beyond the signal price


@lru_cache(maxsize=1)
def reasons_cfg() -> dict:
    return load_yaml("reasons.yaml")


@lru_cache(maxsize=1)
def rule_history(events_file: str = "events_index_5m.parquet", profile: str = "p1", lot: int = 65) -> dict:
    """{(rule, side): {n, win_%, breakeven_%, net_pts, reach_2r_%}} from the dev-period events."""
    f = PATHS.features.parent / "model" / events_file
    if not f.exists():
        return {}
    ev = pd.read_parquet(f, columns=["strategy_id", "side", "date", "path_ok", f"{profile}_fut_net_rs",
                                     "eod_mfe_pts", "risk_pts"])
    ev = ev[ev["path_ok"]]
    days = np.sort(ev["date"].unique())
    ev = ev[ev["date"] < days[int(len(days) * 0.8)]]            # dev only: holdout stays locked
    out = {}
    for (sid, side), g in ev.groupby(["strategy_id", "side"]):
        net = g[f"{profile}_fut_net_rs"] / lot
        w, l_ = net[net > 0], -net[net <= 0]
        aw, al = (w.mean() if len(w) else 0.0), (l_.mean() if len(l_) else 0.0)
        out[(sid, int(side))] = {"n": len(g), "win_%": 100 * len(w) / len(g),
                                 "breakeven_%": 100 * al / (aw + al) if aw + al else np.nan,
                                 "net_pts": net.mean(),
                                 "reach_2r_%": 100 * (g["eod_mfe_pts"] >= 2 * g["risk_pts"]).mean()}
    return out


def gate_status() -> dict:
    p = PATHS.reports.parent / "models" / "index" / "gate_status.json"
    return json.loads(p.read_text()) if p.exists() else {"status": "NO_GO", "paper": True}


def _fmt(v: float, kind: str) -> str:
    return f"{abs(v) * 100:.1f}%" if kind == "pct" else f"{abs(v):,.0f}" if kind == "pts" else f"{v:.2f}"


def reasons(feats: dict, side: int, rule: str, k: int = 3) -> list[str]:
    rc = reasons_cfg()
    out = []
    tmpl = rc["rules"].get(rule)
    if tmpl:
        try:
            out.append("✅ " + tmpl.format(**{a: (b if b is not None else np.nan) for a, b in feats.items()}))
        except (KeyError, ValueError, TypeError):
            out.append("✅ " + rc["rule_names"].get(rule, rule))
    sup, opp = [], []
    for c in rc["context"]:
        v = feats.get(c["feature"])
        if v is None or not np.isfinite(v):
            continue
        hi, lo = v >= c["hi"], v <= c["lo"]
        if not (hi or lo):
            continue
        is_bull = lo if c.get("invert") else hi
        text = (c["bull"] if is_bull else c["bear"]).format(v=_fmt(v, c["fmt"]))
        strength = abs(v - (c["hi"] if hi else c["lo"])) / (abs(c["hi"]) + 1e-9)
        (sup if is_bull == (side > 0) else opp).append((strength, text))
    sup.sort(reverse=True)
    opp.sort(reverse=True)
    out += ["✅ " + t for _, t in sup[: k - len(out) - (1 if opp else 0)]]
    if opp:
        out.append("⚠️ " + opp[0][1])
    return out[: k + 1]


def build_card(sig: dict, feats: dict, cfg: dict, gate: dict | None = None, hist: dict | None = None,
               signal_id: str = "") -> tuple[str, dict]:
    """sig: strategy_id, side, ref_entry_price, stop_price, signal_time. feats: the signal bar's Track N row."""
    gate = gate or gate_status()
    rule, side = sig["strategy_id"], int(sig["side"])
    entry, stop = float(sig["ref_entry_price"]), float(sig["stop_price"])
    risk = abs(entry - stop)
    t1, t2 = entry + side * risk, entry + side * 2 * risk
    chase = entry + side * CHASE_R * risk
    lot = int(cfg["instrument"]["lot_size"]) * int(cfg["instrument"].get("lots", 1))
    h = (hist if hist is not None else rule_history(cfg["data"]["events_file"], cfg["primary_profile"], lot)).get((rule, side), {})
    name = reasons_cfg()["rule_names"].get(rule, rule)
    def e(x):
        return html.escape(str(x), quote=False)
    paper = gate.get("paper", True)
    word = "BUY" if side > 0 else "SELL"
    t = pd.Timestamp(sig["signal_time"])
    head = f"{'🧪 PAPER · ' if paper else ''}{'🟢' if side > 0 else '🔴'} <b>NIFTY {word}</b> — {e(name)} · {t:%H:%M}"
    lines = [head, "",
             f"Entry: {entry:,.0f} (don't chase beyond {chase:,.0f})",
             f"Stop: {stop:,.0f} ({risk:,.0f} pts)",
             f"Target: {t1:,.0f} (+{risk:,.0f} pts) · stretch {t2:,.0f}",
             f"Exit by: {e(cfg['barriers']['vertical'])} if neither is hit"]
    vix, dte = feats.get("nx_vix"), feats.get("ctx_days_to_expiry")
    if vix and dte is not None and np.isfinite(vix) and np.isfinite(dte) and dte >= cfg["instrument"]["opt_min_dte"]:
        strike = int(round(entry / 50.0) * 50)
        prem = FnoCosts.atm_premium(entry, vix, dte)
        d = cfg["instrument"]["opt_delta"]
        lines.append(f"Option idea: {strike} {'CE' if side > 0 else 'PE'} ≈ ₹{prem:,.0f} premium; "
                     f"stop ≈ ₹{max(prem - d * risk, 0):,.0f}, target ≈ ₹{prem + d * risk:,.0f} (rough)")
    elif dte == 0:
        lines.append("Expiry day: option premiums decay very fast — futures numbers are more reliable.")
    if h:
        lines += ["", f"History of this rule ({h['n']:,} past signals, after costs): wins {h['win_%']:.0f}% "
                      f"(needs {h['breakeven_%']:.0f}% to break even) · avg {h['net_pts']:+.1f} pts/trade · "
                      f"reached the stretch target {h['reach_2r_%']:.0f}% of the time"]
    lines += ["", "<b>Why</b>", *[e(r) for r in reasons(feats, side, rule)]]
    if paper:
        lines += ["", "<i>Paper signal: not a tested edge. Watch it, don't trade it.</i>"]
    payload = {"signal_id": signal_id, "rule": rule, "side": side, "entry": entry, "stop": stop, "t1": t1,
               "t2": t2, "chase": chase, "signal_time": str(t), "paper": paper}
    return "\n".join(lines), payload


def buttons(signal_id: str) -> list[list[tuple[str, str]]]:
    return [[("Took it", f"fb:{signal_id}:took"), ("Skipped", f"fb:{signal_id}:skipped"),
             ("Exited", f"fb:{signal_id}:exited")]]
