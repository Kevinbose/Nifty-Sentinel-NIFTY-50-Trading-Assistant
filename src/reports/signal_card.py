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
from ..labels.option_pricing import SESSION_OPEN_MIN, option_idea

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
    ol = option_line(side, entry, stop, t1, feats, cfg, t)
    if ol:
        lines.append(ol)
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



def option_line(side: int, entry: float, stop: float, target: float, feats: dict, cfg: dict, t) -> str | None:
    """ATM option the signal would buy, priced like the labels (Black-Scholes, IV from VIX)."""
    vix = feats.get("nx_vix")
    dte = feats.get("k_dte")
    if dte is None or not np.isfinite(dte):
        dte = feats.get("ctx_days_to_expiry")
    if vix and dte is not None and np.isfinite(vix) and np.isfinite(dte) and dte >= cfg["instrument"]["opt_min_dte"]:
        ts = pd.Timestamp(t)
        minute = ts.hour * 60 + ts.minute - SESSION_OPEN_MIN
        sell = str(cfg["instrument"].get("option_dir", "buy")) == "sell"
        o = option_idea(side, entry, stop, target, float(vix), float(dte), minute,
                        cfg["instrument"].get("option_time", "session"),
                        float(cfg["instrument"].get("option_itm_pts", 0.0)), sell=sell)
        kind = "CE" if o["cp"] > 0 else "PE"
        if sell:
            return (f"Option idea: SELL {o['strike']} {kind} ≈ ₹{o['premium']:,.0f} premium received; buy it back "
                    f"at ≈ ₹{o['at_stop']:,.0f} if the stop hits, ≈ ₹{o['at_target']:,.0f} at target (estimate). "
                    "Exit on the INDEX levels above. Selling needs margin (about ₹2 lakh a lot — check your "
                    "broker's calculator); a gap past the stop costs more than the stop.")
        return (f"Option idea: {o['strike']} {kind} ≈ ₹{o['premium']:,.0f} premium; "
                f"stop ≈ ₹{o['at_stop']:,.0f}, target ≈ ₹{o['at_target']:,.0f} (estimate)")
    if dte == 0:
        if str(cfg["instrument"].get("option_dir", "buy")) == "sell":
            return ("Expiry day: no option estimate. The tested trade on expiry days is 1 lot of Nifty FUTURES "
                    "at the entry, stop and target above.")
        return "Expiry day: option premiums decay very fast — futures numbers are more reliable."
    return None


def build_model_card(sig: dict, feats: dict, cfg: dict, gate: dict, why: list[str], seen: list[str],
                     hist: dict, signal_id: str = "") -> tuple[str, dict]:
    """Card for a bar-level MODEL signal (same layout as the rule card).
    sig: side, ref_entry_price, stop_price, rr, signal_time, exit_by, p, threshold, breakeven."""
    side = int(sig["side"])
    entry, stop = float(sig["ref_entry_price"]), float(sig["stop_price"])
    risk = abs(entry - stop)
    rr = float(sig["rr"])
    t1, t2 = entry + side * rr * risk, entry + side * (rr + 1) * risk
    chase = entry + side * CHASE_R * risk

    def e(x):
        return html.escape(str(x), quote=False)
    paper = gate.get("paper", True)
    word = "BUY" if side > 0 else "SELL"
    t = pd.Timestamp(sig["signal_time"])
    head = f"{'🧪 PAPER · ' if paper else ''}{'🟢' if side > 0 else '🔴'} <b>NIFTY {word}</b> — model signal · {t:%H:%M}"
    # The raw score is over-confident (0.73 predicted -> 0.61 won, out of sample), so the card always
    # pairs it with what really happened to the model's past signals.
    lines = [head, "", f"Model score: {sig['p'] * 100:.0f}% (needs {sig['breakeven'] * 100:.0f}% wins to break even)"]
    if hist:
        at = " at this score" if hist["scope"] == "similar" else ""
        lines.append(f"Reality check: its {hist['n']:,} past {word} signals{at}, on days it never trained on, "
                     f"won {hist['win_%']:.0f}% · avg ₹{hist['net_rs']:+,.0f} per trade (1 lot options, after costs)")
    lines += ["",
             f"Entry: {entry:,.0f} (don't chase beyond {chase:,.0f})",
             f"Stop: {stop:,.0f} ({risk:,.0f} pts)",
             f"Target: {t1:,.0f} (+{rr * risk:,.0f} pts) · stretch {t2:,.0f}",
             f"Exit by: {e(sig['exit_by'])} if neither is hit"]
    ol = option_line(side, entry, stop, t1, feats, cfg, t)
    if ol:
        lines.append(ol)
    if sig.get("extra") == "late":
        lines += ["", "⚠️ Note: this is the model's 9th or later pick today. In the final exam such late picks LOST "
                      "money on average (52% won, avg ₹−79 a trade; ₹−149 if fills are twice as bad), vs ₹+450 for "
                      "the tested list. Sent because you haven't used your 8 trades today."]
    elif sig.get("extra") == "beyond":
        lines += ["", "Note: the model already made its 4 tested picks today, so this one is OUTSIDE the tested list "
                      "(in the final exam picks 5–8 of a day won 55%, avg ₹+107 a trade vs ₹+450 for the tested list; "
                      "thinner, and only +₹37 if fills are twice as bad)."]
    elif sig.get("extra"):
        lines += ["", "Note: the system's own paper trade from an earlier signal is still open, so this one is OUTSIDE "
                      "the tested one-at-a-time list (in the final exam such extra signals won 58%, avg ₹+263 a trade "
                      "vs ₹+450 for the tested list)."]
    lines += ["", "<b>Why</b> (what the model looked at — not a promise)", *[e(r) for r in why]]
    if seen:
        lines += ["", "Patterns seen: " + e(", ".join(seen[:4]))]
    if paper:
        lines += ["", "<i>Paper signal: the model has not passed its money tests. Watch it, don't trade it.</i>"]
    payload = {"signal_id": signal_id, "rule": "model", "side": side, "entry": entry, "stop": stop, "t1": t1,
               "t2": t2, "chase": chase, "signal_time": str(t), "paper": paper, "p": float(sig["p"])}
    return "\n".join(lines), payload


def buttons(signal_id: str) -> list[list[tuple[str, str]]]:
    return [[("Took it", f"fb:{signal_id}:took"), ("Skipped", f"fb:{signal_id}:skipped"),
             ("Exited", f"fb:{signal_id}:exited")]]
