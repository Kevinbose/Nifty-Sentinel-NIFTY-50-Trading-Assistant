"""Morning kit for the Nifty trader (sent ~09:05 IST). Fixed template, facts only.

    .venv/Scripts/python -m src.reports.premarket [--session 2026-12-08] [--send]

Writes data/live/<session>/kit.md, kit.json and index_levels_today.csv (used by /levels).
Every "hint" carries its measured historical hit rate so the trader can judge how much it is worth.
"""
from __future__ import annotations

import argparse
import html
import json
import logging
from datetime import date

import numpy as np
import pandas as pd

from ..common.config import PATHS, load_yaml
from ..common.io import read_table
from ..features.index_intraday import INDEX, index_levels
from ..ops.calendar import IST, MarketCalendar, next_expiry

log = logging.getLogger("premarket_kit")
LEVEL_NAMES = {"prev_high": "Yesterday high", "prev_low": "Yesterday low", "prev_close": "Yesterday close",
               "pivot": "Pivot", "r1": "R1", "r2": "R2", "s1": "S1", "s2": "S2", "cpr_tc": "CPR top",
               "cpr_bc": "CPR bottom", "cam_h3": "Camarilla H3", "cam_l3": "Camarilla L3",
               "5d_high": "5-day high", "5d_low": "5-day low", "swing_res": "Swing resistance",
               "swing_sup": "Swing support", "call_wall": "Call OI wall", "put_wall": "Put OI wall"}
BUILDUP = {1: "long build-up (fresh buying)", 2: "short build-up (fresh selling)",
           3: "short covering (sellers exiting)", 4: "long unwinding (buyers exiting)"}


class _SessionMap:
    """Adapter so index_levels() can use the NSE holiday calendar."""

    def __init__(self, cal: MarketCalendar):
        self.cal = cal

    def next_session(self, s: pd.Series) -> pd.Series:
        u = {d: pd.Timestamp(self.cal.next_trading_day(pd.Timestamp(d).date())) for d in pd.unique(s)}
        return s.map(u)


def default_session(now: pd.Timestamp | None = None, cal: MarketCalendar | None = None) -> date:
    cal = cal or MarketCalendar()
    now = now or pd.Timestamp.now(tz=IST)
    d = now.date()
    if cal.is_trading_day(d) and now.time() < cal.close_t:
        return d
    return cal.next_trading_day(d)


def _pct(x, nd=1) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def bias_score(ctx: pd.DataFrame) -> pd.Series:
    """-3..+3 vote: 20-day trend, US overnight, 5-day momentum."""
    t = np.sign(ctx["dist_ema20"].fillna(0))
    us = np.where(ctx["us_overnight_mean"] > 0.003, 1, np.where(ctx["us_overnight_mean"] < -0.003, -1, 0))
    m = np.sign(ctx["ret_5d"].fillna(0))
    return (t + us + m).astype(int)


def bias_history(ctx: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """How often each bias label matched the session's close-vs-previous-close direction."""
    d = daily.sort_values("date")[["date", "close", "high", "low"]].copy()
    d["ret"] = d["close"].pct_change()
    h = ctx.merge(d.rename(columns={"date": "session_date"}), on="session_date", how="inner").dropna(subset=["ret"])
    h["score"] = bias_score(h)
    h["label"] = np.where(h["score"] >= 2, "Up", np.where(h["score"] <= -2, "Down", "Neutral"))
    out = {"base_up_%": 100 * (h["ret"] > 0).mean(), "n": len(h)}
    for lab, g in h.groupby("label"):
        hit = (g["ret"] > 0).mean() if lab == "Up" else (g["ret"] < 0).mean() if lab == "Down" else np.nan
        out[lab] = {"n": len(g), "hit_%": 100 * hit if np.isfinite(hit) else np.nan}
    # CPR width: does a narrow CPR really mean a bigger (trend) day? measured as range / ATR.
    h["range_atr"] = (h["high"] - h["low"]) / h["atr14"]
    q = h["cpr_width_pct"].rolling(250, min_periods=60).quantile(0.25).shift(1)
    q3 = h["cpr_width_pct"].rolling(250, min_periods=60).quantile(0.75).shift(1)
    out["cpr"] = {"narrow_range_atr": h.loc[h.cpr_width_pct <= q, "range_atr"].mean(),
                  "wide_range_atr": h.loc[h.cpr_width_pct >= q3, "range_atr"].mean(),
                  "all_range_atr": h["range_atr"].mean()}
    return out


def build_kit(session: date | None = None, cal: MarketCalendar | None = None) -> dict:
    cal = cal or MarketCalendar()
    session = session or default_session(cal=cal)
    sess = pd.Timestamp(session)
    daily = read_table(PATHS.processed / "daily_prices.parquet")
    nd = daily[daily["symbol"] == INDEX].sort_values("date")
    prev, _ = index_levels(daily, _SessionMap(cal))
    lv = prev[prev["session_date"] == sess]
    ctx_all = pd.read_parquet(PATHS.features / "track_n_daily.parquet")
    ctx_row = ctx_all[ctx_all["session_date"] == sess]
    stale = ctx_row.empty
    if stale:
        ctx_row = ctx_all[ctx_all["session_date"] < sess].tail(1)
        log.warning("no daily context for %s yet (nightly job not run?): using %s", session,
                    ctx_row["session_date"].iloc[0].date())
    if lv.empty:
        raise RuntimeError(f"no Nifty daily bar before {session}: run the nightly download first")
    c = ctx_row.iloc[0].to_dict()
    l0 = lv.iloc[0]
    last_day = nd[nd["date"] < sess].iloc[-1]
    atr, pc = float(l0["atr14"]), float(l0["close"])
    levels = {k[4:]: float(l0[k]) for k in lv.columns if k.startswith("lvl_") and k[4:] in LEVEL_NAMES and pd.notna(l0[k])}
    for k in ("call_wall", "put_wall"):
        if pd.notna(c.get(f"nifty_{k}")):
            levels[k] = float(c[f"nifty_{k}"])
    hist = bias_history(ctx_all, nd)
    sc = int(bias_score(pd.DataFrame([c])).iloc[0])
    label = "Up" if sc >= 2 else "Down" if sc <= -2 else "Neutral"
    ev = [e for e in load_yaml("events.yaml").get("events") or [] if str(e.get("date")) == str(session)]
    exp = next_expiry(session)
    gate = {}
    gp = PATHS.reports.parent / "models" / "index" / "gate_status.json"
    if gp.exists():
        gate = json.loads(gp.read_text())
    cpr_w = c.get("cpr_width_pct")
    cw_hist = ctx_all.loc[ctx_all.session_date < sess, "cpr_width_pct"].tail(250)
    cpr_pct = float((cw_hist < cpr_w).mean()) if cpr_w is not None and len(cw_hist) else np.nan
    kit = {"session": str(session), "built_at": str(pd.Timestamp.now(tz=IST).floor("s")), "stale_context": stale,
           "prev_close": pc, "prev_date": str(last_day["date"].date()), "atr": atr,
           "vix_move_pts": pc * (c.get("vix") or np.nan) / 100 / np.sqrt(252),
           "levels": levels, "ctx": {k: (None if pd.isna(v) else v) for k, v in c.items() if k != "session_date"},
           "bias": {"score": sc, "label": label, "hist": hist}, "events": ev,
           "expiry": str(exp) if exp else None, "cpr_pct": cpr_pct,
           "gate": gate.get("status", "NO_GO"), "paper": gate.get("paper", True)}
    kit["global_asof"] = global_asof(daily, sess)
    kit["text"] = render(kit)
    return kit


def global_asof(daily: pd.DataFrame, sess: pd.Timestamp) -> dict:
    """Date of the close each global group's numbers come from (the bar known before 09:15 IST),
    and whether it is older than the last weekday before the session (a missed download)."""
    t_open = pd.Timestamp(f"{sess.date()} 09:15", tz=IST)
    want = (sess - pd.offsets.BDay(1)).date()
    out = {}
    for grp, sym in (("US", "SP500"), ("oil", "BRENT"), ("Asia", "NIKKEI")):
        g = daily[(daily["symbol"] == sym) & (pd.to_datetime(daily["available_at"]) < t_open)]
        if g.empty:
            continue
        d0 = pd.Timestamp(g["date"].max()).date()
        out[grp] = {"date": str(d0), "old": d0 < want}
    return out


def render(k: dict) -> str:
    c, b, h = k["ctx"], k["bias"], k["bias"]["hist"]
    e = html.escape
    d = pd.Timestamp(k["session"])
    lines = [f"<b>🌅 Nifty morning kit — {d:%a %d %b %Y}</b>"]
    if k["stale_context"]:
        lines.append("⚠️ Last night's data update is missing: global/F&amp;O numbers are one day old.")
    lines.append(f"Prev close {k['prev_close']:,.0f} ({e(k['prev_date'])}) · ATR {k['atr']:,.0f} pts")
    ga = k.get("global_asof") or {}
    asof = " · ".join(f"{g} {pd.Timestamp(v['date']):%d %b}" for g, v in ga.items())
    lines += ["", "<b>Global cues (last close)</b>" + (f" · closes of {e(asof)}" if asof else "")]
    old = [g for g, v in ga.items() if v.get("old")]
    if old:
        lines.append(f"⚠️ {e(', '.join(old))} close is older than the last trading day: the morning refresh "
                     "may have failed, so the model's global inputs are stale today.")
    lines += [f"US S&amp;P {_pct(c.get('SP500_ret'))} · Nasdaq {_pct(c.get('NASDAQ_ret'))} · "
              f"Nikkei {_pct(c.get('NIKKEI_ret'))} · Hang Seng {_pct(c.get('HANGSENG_ret'))}",
              f"USD/INR {_pct(c.get('USDINR_ret'), 2)} · Brent {_pct(c.get('BRENT_ret'))} · Dollar index {_pct(c.get('DXY_ret'), 2)}"]
    vix = c.get("vix")
    if vix:
        lines += ["", f"<b>VIX</b> {vix:.2f} ({_pct(c.get('vix_chg_1d'))} yesterday) · higher than "
                      f"{(c.get('vix_pct_252') or 0) * 100:.0f}% of the last year",
                  f"Expected move today ≈ ±{k['vix_move_pts']:,.0f} pts (from VIX) · typical day range ≈ {k['atr']:,.0f} pts (ATR)"]
    fno = []
    if c.get("nifty_pcr_oi") is not None:
        fno.append(f"Put/Call OI ratio {c['nifty_pcr_oi']:.2f} ({c.get('nifty_pcr_oi_chg_1d') or 0:+.2f} vs day before)")
    if c.get("nifty_oi_buildup_code") is not None:
        fno.append(f"Futures: {BUILDUP.get(int(c['nifty_oi_buildup_code']), '?')}")
    if c.get("nifty_call_wall") is not None:
        fno.append(f"Biggest call OI {c['nifty_call_wall']:,.0f} (resistance) · put OI {c['nifty_put_wall']:,.0f} (support)")
    if fno:
        lines += ["", "<b>F&amp;O</b>", *fno]
    dte = c.get("days_to_expiry")
    exp_line = f"Next expiry {e(k['expiry'] or '?')}"
    if dte is not None:
        exp_line += " — <b>TODAY (expiry day: fast premium decay, sharp moves late)</b>" if dte == 0 else f" ({int(dte)} day{'s' if int(dte) != 1 else ''})"
    lines += ["", exp_line]
    for ev in k["events"]:
        lines.append(f"📅 {e(ev['name'])} ({e(ev.get('impact', ''))} impact)")
    # levels: above and below yesterday's close
    pc = k["prev_close"]
    lv = sorted(k["levels"].items(), key=lambda kv: -kv[1])
    tbl = [f"{LEVEL_NAMES[n]:<17}{v:>9,.0f} {v - pc:+6,.0f}" for n, v in lv if abs(v - pc) <= 3 * k["atr"]]
    lines += ["", "<b>Key levels</b> (pts from prev close)", "<pre>" + e("\n".join(tbl)) + "</pre>"]
    cp = k["cpr_pct"]
    cpr = h.get("cpr", {})
    if np.isfinite(cp):
        kind = "narrow" if cp <= 0.25 else "wide" if cp >= 0.75 else "normal"
        hint = {"narrow": f"narrow-CPR days averaged {cpr.get('narrow_range_atr', np.nan):.2f}× ATR range",
                "wide": f"wide-CPR days averaged {cpr.get('wide_range_atr', np.nan):.2f}× ATR range",
                "normal": f"all days average {cpr.get('all_range_atr', np.nan):.2f}× ATR range"}[kind]
        tail = "" if kind == "normal" else f"; all days {cpr.get('all_range_atr', np.nan):.2f}×"
        lines.append(f"CPR width: {kind} ({hint}{tail})")
    bh = h.get(b["label"], {})
    if b["label"] == "Neutral":
        btxt = f"Neutral (score {b['score']:+d}) — no lean today"
    else:
        btxt = (f"{b['label']} (score {b['score']:+d}) — right {bh.get('hit_%', np.nan):.0f}% of {bh.get('n', 0):,} "
                f"past days, close vs previous close incl. the opening gap (Nifty closes up on {h['base_up_%']:.0f}% of all days)")
    lines += ["", f"<b>Day bias</b>: {e(btxt)}"]
    lines += ["", "🧪 Buy/sell alerts are <b>PAPER</b> today: no tested edge after costs yet. Use them to watch, not to trade."
              if k["paper"] else f"Model status: {e(k['gate'])}"]
    return "\n".join(lines)


def save_kit(kit: dict) -> None:
    out = PATHS.live / kit["session"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "kit.md").write_text(kit["text"], encoding="utf-8")
    (out / "kit.json").write_text(json.dumps({k: v for k, v in kit.items() if k != "text"}, indent=1, default=float),
                                  encoding="utf-8")
    pd.DataFrame([{"symbol": INDEX, **kit["levels"], "atr14": kit["atr"]}]).to_csv(out / "index_levels_today.csv", index=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None)
    ap.add_argument("--send", action="store_true", help="send to Telegram (respects NOTIFY_MODE)")
    a = ap.parse_args()
    kit = build_kit(pd.Timestamp(a.session).date() if a.session else None)
    save_kit(kit)
    print(kit["text"].encode("ascii", "replace").decode())
    if a.send:
        from ..notify import get_notifier
        get_notifier().send("kit", kit["text"], "WARN", dedup_key=f"kit:{kit['session']}")


if __name__ == "__main__":
    main()
