"""Nifty Assistant dashboard (read-only).

    .venv/Scripts/streamlit run src/dashboard/app.py

Opens at http://localhost:8501. If DASHBOARD_PASSWORD is set in .env the page asks for it.
Reads only files the daemon writes (data/live, data/ops, reports, models/index); it never
connects to the broker or sends messages.
"""
from __future__ import annotations

import html
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.common.env import load_env  # noqa: E402
from src.dashboard import charts as C  # noqa: E402
from src.dashboard import data as D  # noqa: E402

st.set_page_config(page_title="Nifty Assistant", page_icon="📈", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
:root { --ink:#191919; --ink2:#666666; --line:rgba(11,11,11,0.10); --plane:#f6f7f9; --good:#006c10; --bad:#b42318; }
.stApp { background: var(--plane); }
.block-container { padding-top: 1.6rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -0.01em; color: var(--ink); }
.hero { display:flex; justify-content:space-between; align-items:flex-end; margin: 0 0 18px 0; }
.hero h1 { font-size: 1.7rem; margin: 0; font-weight: 700; }
.hero .sub { color: var(--ink2); font-size: .95rem; margin-top: 2px; }
.pill { display:inline-flex; align-items:center; gap:6px; padding:4px 12px; border-radius:999px; font-size:.82rem;
        font-weight:600; border:1px solid var(--line); background:#fff; color:var(--ink); }
.pill .dot { width:8px; height:8px; border-radius:50%; display:inline-block; }
.card { background:#fff; border:1px solid var(--line); border-radius:14px; padding:16px 18px; height:100%;
        box-shadow: 0 1px 2px rgba(16,24,40,.04); }
.kpi .label { color: var(--ink2); font-size:.80rem; text-transform: uppercase; letter-spacing:.04em; font-weight:600; }
.kpi .value { font-size:1.65rem; font-weight:700; color: var(--ink); line-height:1.25; margin-top:4px; }
.kpi .delta { font-size:.88rem; margin-top:2px; color: var(--ink2); }
.kpi .up { color: var(--good); font-weight:600; } .kpi .down { color: var(--bad); font-weight:600; }
.explain { background:#eef5fd; border:1px solid #cce3fd; border-radius:12px; padding:10px 14px; color:#0e3d7e;
           font-size:.9rem; margin: 4px 0 14px 0; }
.warnbox { background:#fff7e6; border:1px solid #fbd88a; border-radius:12px; padding:10px 14px; color:#6b4a00;
           font-size:.92rem; margin: 4px 0 14px 0; }
.section-title { font-size:1.08rem; font-weight:700; margin: 18px 0 6px 0; color: var(--ink); }
.muted { color: var(--ink2); font-size:.88rem; }
.sigcard { background:#fff; border:1px solid var(--line); border-radius:14px; padding:14px 16px; margin-bottom:10px; }
.sigcard .head { font-weight:700; font-size:1rem; }
.tag { display:inline-block; padding:2px 8px; border-radius:6px; font-size:.75rem; font-weight:700; margin-right:6px; }
.tag.buy { background:#e7f6ea; color:#006c10; } .tag.sell { background:#fdeaea; color:#b42318; }
.tag.paper { background:#f1ecfd; color:#4b33b5; } .tag.grey { background:#f0f0f0; color:#555; }
[data-testid="stSidebar"] { background:#ffffff; border-right:1px solid var(--line); }
[data-testid="stMetricValue"] { font-weight:700; }
div[data-testid="stExpander"] { background:#fff; border-radius:12px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

RULE_HELP = {
    "15-min range breakout": "Price breaks above/below the high/low of the first 15 minutes of the day.",
    "30-min range breakout": "Same idea using the first 30 minutes.",
    "VWAP pullback": "In a trending day, price dips back to the day's average price and bounces.",
    "Level breakout": "Price closes beyond an important line from previous days (e.g. yesterday's high).",
    "Level rejection": "Price touches an important line and gets pushed back (a 'bounce').",
    "Gap and go": "Market opens far from yesterday's close and keeps moving that way.",
    "Gap fill": "Market opens far from yesterday's close and starts moving back toward it.",
    "Opening drive": "A strong one-way move straight from the opening bell.",
    "Model signal": "The trained model scored this 5-minute candle (trend on 5-min/15-min/1-hour charts, candle "
                    "patterns, levels, breadth, VIX, expiry) and judged a trade likely to beat its costs.",
}
TYPE_LABEL = {"kit": "🌅 Morning kit", "signal": "📣 Signal", "trade_entry": "▶️ Entry", "trade_target": "🎯 Target",
              "trade_stop": "🛑 Stop", "trade_time_exit": "⏰ Time exit", "trade_cancel": "↩️ Cancelled",
              "sharp_move": "⚡ Sharp move", "big_day": "📏 Big day", "gap": "⚡ Gap", "level": "📍 Level crossed",
              "vix_spike": "😨 VIX spike", "vix_day": "😨 VIX up", "eod": "🌇 End of day", "feed": "🛑 Feed",
              "weekly_scorecard": "🗓 Weekly", "weekly": "🗓 Model check", "held": "⏸ Held (not a signal)"}


# ------------------------------------------------------------------ helpers
def strip_tags(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or ""))


def kpi(label: str, value: str, delta: str = "", cls: str = "") -> str:
    d = f'<div class="delta {cls}">{delta}</div>' if delta else ""
    return f'<div class="card kpi"><div class="label">{label}</div><div class="value">{value}</div>{d}</div>'


def explain(text: str) -> None:
    st.markdown(f'<div class="explain">💡 {text}</div>', unsafe_allow_html=True)


def warnbox(text: str) -> None:
    st.markdown(f'<div class="warnbox">{text}</div>', unsafe_allow_html=True)


def section(text: str) -> None:
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)


def fmt_pts(v, plus=True) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:+,.0f}" if plus else f"{v:,.0f}"


def rule_name(r: str) -> str:
    from src.reports.signal_card import reasons_cfg
    return "Model signal" if r == "model" else reasons_cfg()["rule_names"].get(r, r)


def paper_banner() -> None:
    g = D.gate()
    if g.get("paper", True):
        warnbox("🧪 <b>Practice mode (PAPER).</b> The model's buy/sell ideas have <b>not</b> passed the money-after-costs "
                "tests yet. They are for watching and learning, not for real money. "
                "Market summaries, levels and alerts are still useful.")


def login_gate() -> bool:
    load_env()
    pw = os.environ.get("DASHBOARD_PASSWORD")
    if not pw or st.session_state.get("authed"):
        return True
    st.markdown('<div class="hero"><div><h1>📈 Nifty Assistant</h1><div class="sub">Please sign in</div></div></div>',
                unsafe_allow_html=True)
    p = st.text_input("Password", type="password")
    if p:
        if p == pw:
            st.session_state["authed"] = True
            st.rerun()
        st.error("Wrong password.")
    return False


def pick_day() -> tuple[str, str | None]:
    st.sidebar.markdown("### 📈 Nifty Assistant")
    st.sidebar.caption("Watches the Nifty 50 for you. You place every order yourself.")
    srcs = [s for s in D.SOURCES if D.days(s)] or ["Live"]
    has_live = any((D.SOURCES["Live"] / d / "track_n_today.parquet").exists() for d in D.days("Live"))
    idx = 0 if has_live or len(srcs) == 1 else srcs.index("Practice replays")
    source = st.sidebar.radio("Data", srcs, index=idx, help="Live = what the system recorded on real trading days. "
                              "Practice replays = past days re-played through the same code.")
    days = D.days(source)
    day = st.sidebar.selectbox("Day", days, format_func=lambda d: pd.Timestamp(d).strftime("%a %d %b %Y")) if days else None
    st.sidebar.divider()
    g = D.gate()
    st.sidebar.markdown(f"**Model status:** `{g.get('status', 'NO_GO')}`")
    st.sidebar.caption("NO_GO = no strategy has passed the money-after-costs test yet, so signals are practice only.")
    return source, day


def is_held(s: dict) -> bool:
    """Held pick: kept from Telegram and outside the system's tested book (journal flag; older rows: inferred)."""
    if "held" in s and s["held"] is not None and str(s["held"]).lower() in ("true", "false"):
        return str(s["held"]).lower() == "true"
    return not s.get("sent") and not s.get("system", True)


def day_signals(b: dict) -> list[dict]:
    rows = (b.get("eod") or {}).get("signals") or b.get("journal") or []
    for r in rows:
        r["rule_name"] = rule_name(r.get("rule", ""))
    return rows


# ------------------------------------------------------------------ pages
def page_today(source: str, day: str | None) -> None:
    if not day:
        st.info("No days recorded yet. Start the assistant with `python -m src.ops.daemon run` on a trading day, "
                "or run a practice replay: `python -m src.ops.daemon replay --date 2026-12-04`.")
        return
    b = D.day_bundle(source, day)
    tn, st_ = b["tn"], b["state"] or {}
    hb = b["heartbeat"] or {}
    state = hb.get("state") or ("finished" if b.get("eod") else "no live feed")
    col = {"live": "#0aac23", "closed": "#666", "finished": "#666", "reconnecting": "#f2a600"}.get(state, "#dc3c3d")
    st.markdown(
        f'<div class="hero"><div><h1>{pd.Timestamp(day):%A, %d %B %Y}</h1>'
        f'<div class="sub">{"Practice replay of a past day" if source != "Live" else "Live trading day"}</div></div>'
        f'<span class="pill"><span class="dot" style="background:{col}"></span>Feed: {state}</span></div>',
        unsafe_allow_html=True)
    paper_banner()
    if tn.empty:
        st.info("The market data for this day isn't available yet (the feed starts at 09:05).")
        return
    t = tn.sort_values("bar_start")
    last, first = t.iloc[-1], t.iloc[0]
    pc = st_.get("prev_close") or float(first["open"])
    chg = last["close"] - pc
    rng = t["high"].max() - t["low"].min()
    atr = st_.get("atr") or np.nan
    sigs = day_signals(b)
    sent = [s for s in sigs if s.get("sent")]
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi("Nifty 50", f"{last['close']:,.0f}", f"{'▲' if chg >= 0 else '▼'} {abs(chg):,.0f} pts "
                    f"({chg / pc * 100:+.2f}%) vs yesterday", "up" if chg >= 0 else "down"), unsafe_allow_html=True)
    c2.markdown(kpi("Day's range", f"{rng:,.0f} pts", f"{rng / atr:.1f}× a normal day" if np.isfinite(atr) else ""),
                unsafe_allow_html=True)
    vix = last.get("nx_vix")
    vchg = (vix / first["nx_vix"] - 1) * 100 if vix and first.get("nx_vix") else np.nan
    c3.markdown(kpi("Fear index (VIX)", f"{vix:.2f}" if vix else "–",
                    f"{'▲' if vchg >= 0 else '▼'} {abs(vchg):.1f}% since open" if np.isfinite(vchg) else "",
                    "down" if np.isfinite(vchg) and vchg > 3 else ""), unsafe_allow_html=True)
    sysb = [s for s in sigs if s.get("system", True)]
    heldb = [s for s in sigs if is_held(s)]
    pts = sum((s.get("pts") or 0) for s in sysb if s.get("pts") is not None and np.isfinite(s.get("pts")))
    took = sum(1 for s in sent if s.get("decision") == "Took it")
    c4.markdown(kpi("Signals today", f"{len(sigs)} found · {len(sent)} sent to you",
                    f"you took {took} · {len(heldb)} held · system's paper book: "
                    f"{len(sysb)} signal(s), {pts:+,.0f} pts before costs"), unsafe_allow_html=True)

    section("Price chart (each candle = 5 minutes)")
    explain("Green candle = price rose in those 5 minutes, red = fell. The blue line is the day's average price "
            "(VWAP). Dashed lines are important price levels from earlier days, where the market often pauses or "
            "turns. ▲ BUY / ▼ SELL marks are the system's signals; the shaded box shows the stop (red dotted) and "
            "target (green dotted) while the trade was open. Faded marks were seen but not sent.")
    levels = st_.get("levels") or {}
    default = [k for k in ("prev_high", "prev_low", "prev_close", "cpr_tc", "cpr_bc") if k in levels]
    opts = [k for k in C.LEVEL_STYLE if k in levels]
    chosen = st.multiselect("Lines to show", opts, default=default, format_func=lambda k: C.LEVEL_STYLE[k][0])
    st.plotly_chart(C.price_chart(t, levels, sigs, chosen), width="stretch", config={"displayModeBar": False})

    a, bcol = st.columns(2)
    with a:
        section("How many Nifty stocks are rising with the market?")
        st.plotly_chart(C.breadth_chart(t), width="stretch", config={"displayModeBar": False})
        st.caption("Above 50% = most big companies are trading above their own average today (broad buying). "
                   "Below 50% = broad selling.")
    with bcol:
        section("Fear index (India VIX) during the day")
        st.plotly_chart(C.vix_chart(t), width="stretch", config={"displayModeBar": False})
        st.caption("VIX rising = traders expect bigger swings (more fear). Falling = calmer market.")

    section("Signals")
    if not sigs:
        st.caption("The model found no trade worth its costs today.")
    def card(s: dict) -> None:
        buy = s["side"] > 0
        oc = (s.get("outcome") or "open").replace("_", " ")
        tags = (f'<span class="tag {"buy" if buy else "sell"}">{"BUY" if buy else "SELL"}</span>'
                + ('<span class="tag paper">PAPER</span>' if s.get("paper", True) else "")
                + ("" if s.get("sent") else '<span class="tag grey">held</span>' if is_held(s)
                   else '<span class="tag grey">not sent</span>')
                + (f'<span class="tag grey">you: {html.escape(str(s["decision"]))}</span>'
                   if s.get("sent") and s.get("decision") else "")
                + (f'<span class="tag grey">confidence {s["p"] * 100:.0f}%</span>'
                   if isinstance(s.get("p"), (int, float)) and np.isfinite(s["p"]) else ""))
        why = "".join(f"<li>{html.escape(w)}</li>" for w in s.get("why", [])[:3])
        entry = s.get("entry") or s.get("ref_entry")
        st.markdown(
            f'<div class="sigcard"><div class="head">{tags}{pd.Timestamp(s["signal_time"]):%H:%M} · '
            f'{html.escape(s["rule_name"])}</div>'
            f'<div class="muted">{html.escape(RULE_HELP.get(s["rule_name"], ""))}</div>'
            f'<div style="margin-top:6px">Entry <b>{fmt_pts(entry, False)}</b> · Stop <b>{fmt_pts(s.get("stop"), False)}</b>'
            f' · Result: <b>{oc}</b> {fmt_pts(s.get("pts"))} pts'
            + (f' <span class="muted">({html.escape(s.get("skip_reason") or "")})</span>' if not s.get("sent") else "")
            + f'</div>' + (f'<ul style="margin:6px 0 0 0">{why}</ul>' if why else "") + '</div>',
            unsafe_allow_html=True)

    st.markdown("**Your trades** — the cards Telegram sent you and what you tapped")
    explain("The Telegram slot follows your taps: <b>Skipped</b> frees it at once, <b>Took it</b> holds later "
            "signals until you tap <b>Exited</b> or the trade hits its stop/target/time exit. No tap by the time the "
            "next signal comes counts as Skipped.")
    mine = [x for x in sigs if x.get("sent")]
    if not mine:
        st.caption("No cards sent to you today.")
    for s in mine:
        card(s)
    st.markdown("**Held from you** — picks the model found but did not send (not signals to act on)")
    explain("A pick is held when you are already in a trade, or you reached the daily limit of trades taken. "
            "Held picks are followed on paper so you can see what they would have done; nothing was traded.")
    if not heldb:
        st.caption("Nothing was held today.")
    for s in heldb:
        card(s)
    st.markdown("**System's paper trades** — the tested list (one trade at a time), scored on its own")
    nsent = [x for x in sysb if not x.get("sent")]
    if sysb:
        wins = sum(1 for x in sysb if x.get("outcome") == "target")
        st.caption(f"{len(sysb)} signal(s): {wins} hit target · {pts:+,.0f} index pts before costs. "
                   f"{len(nsent)} of them were not sent to you.")
    with st.expander(f"Show all {len(sysb)} paper trades"):
        for s in sysb:
            card(s)

    section("Alerts sent today")
    recs = [r for r in b["outbox"] if r.get("type") != "digest"]
    if recs:
        df = pd.DataFrame([{"Time": pd.Timestamp(r["ts"]).strftime("%H:%M"),
                            "Type": TYPE_LABEL.get(r["type"], r["type"]),
                            "Message": strip_tags(r["text"]).split("\n")[0][:160],
                            "To": "You (admin)" if r.get("audience") == "admin" else "Trader",
                            "Delivered": {"sent": "✅ sent", "dry": "🧪 test mode", "digested": "📦 in summary",
                                          "pending": "⏳ retrying", "suppressed": "🔕 muted"}.get(r.get("status"), r.get("status"))}
                           for r in recs])
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"Message": st.column_config.TextColumn(width="large")})
    else:
        st.caption("No alerts yet.")
    if b.get("eod"):
        with st.expander("🌇 End-of-day report (as sent)"):
            st.text(strip_tags((Path(b["dir"]) / "eod.md").read_text(encoding="utf-8")))


def page_kit(source: str, day: str | None) -> None:
    st.markdown('<div class="hero"><div><h1>🌅 Morning kit</h1><div class="sub">Everything known before the '
                'market opens at 09:15</div></div></div>', unsafe_allow_html=True)
    if not day:
        st.info("No day selected.")
        return
    k = D.kit_for(day)
    if not k:
        st.info("The morning kit for this day isn't built yet (it's built at 08:15).")
        return
    c = k.get("ctx", {})
    pct = lambda v, nd=1: "–" if v is None else f"{v * 100:+.{nd}f}%"
    a, b_, c_, d_ = st.columns(4)
    a.markdown(kpi("Yesterday's close", f"{k['prev_close']:,.0f}", f"on {pd.Timestamp(k['prev_date']):%d %b}"), unsafe_allow_html=True)
    b_.markdown(kpi("Normal day's range (ATR)", f"{k['atr']:,.0f} pts", "average high-to-low move of recent days"), unsafe_allow_html=True)
    vix = c.get("vix")
    b2 = f"higher than {c.get('vix_pct_252', 0) * 100:.0f}% of the past year" if vix else ""
    c_.markdown(kpi("Fear index (VIX)", f"{vix:.2f}" if vix else "–", b2), unsafe_allow_html=True)
    bias = k["bias"]
    hist = bias["hist"].get(bias["label"], {})
    bd = (f"right {hist.get('hit_%', 0):.0f}% of {hist.get('n', 0):,} similar days" if bias["label"] != "Neutral"
          else "no lean today")
    d_.markdown(kpi("Day bias", {"Up": "▲ Up", "Down": "▼ Down"}.get(bias["label"], "● Neutral"), bd,
                    {"Up": "up", "Down": "down"}.get(bias["label"], "")), unsafe_allow_html=True)
    explain(f"Expected move today ≈ <b>±{k['vix_move_pts']:,.0f} points</b> (from VIX). "
            f"For comparison, Nifty closes higher than the day before on {bias['hist'].get('base_up_%', 50):.0f}% of all days, "
            "so a bias that's right ~58% of the time is only a small lean, not a prediction.")
    if k.get("paper", True):
        paper_banner()

    l, r = st.columns([1.1, 1])
    with l:
        section("Key price levels")
        st.caption("Lines where the market often pauses or turns. 'Distance' = points from yesterday's close.")
        from src.reports.premarket import LEVEL_NAMES
        lv = sorted(k["levels"].items(), key=lambda kv: -kv[1])
        pc_ = k["prev_close"]
        df = pd.DataFrame([{"Level": LEVEL_NAMES.get(n, n), "Price": f"{v:,.0f}", "Distance": f"{v - pc_:+,.0f}",
                            "Where": "▲ above" if v - pc_ >= 1 else "▼ below" if v - pc_ <= -1 else "● at close"}
                           for n, v in lv if abs(v - k["prev_close"]) <= 3 * k["atr"]])
        st.dataframe(df, hide_index=True, width="stretch", height=min(38 * (len(df) + 1), 640),
                     column_config={"Price": st.column_config.TextColumn(), "Distance": st.column_config.TextColumn()})
    with r:
        section("World markets (last close)")
        g = [("US – S&P 500", c.get("SP500_ret")), ("US – Nasdaq", c.get("NASDAQ_ret")), ("Japan – Nikkei", c.get("NIKKEI_ret")),
             ("Hong Kong – Hang Seng", c.get("HANGSENG_ret")), ("Dollar vs Rupee", c.get("USDINR_ret")),
             ("Crude oil (Brent)", c.get("BRENT_ret")), ("US Dollar index", c.get("DXY_ret"))]
        st.dataframe(pd.DataFrame([{"Market": n, "Change": pct(v, 2)} for n, v in g]), hide_index=True,
                     width="stretch")
        st.caption("Big falls abroad overnight often mean Nifty opens lower, and vice versa.")
        section("Options market (F&O)")
        from src.reports.premarket import BUILDUP
        rows = []
        if c.get("nifty_pcr_oi") is not None:
            rows.append({"Item": "Put/Call ratio", "Value": f"{c['nifty_pcr_oi']:.2f}",
                         "Meaning": "above 1 = more puts written (traders see support below)"})
        if c.get("nifty_oi_buildup_code") is not None:
            rows.append({"Item": "Futures activity", "Value": BUILDUP.get(int(c["nifty_oi_buildup_code"]), "?"), "Meaning": ""})
        if c.get("nifty_call_wall") is not None:
            rows.append({"Item": "Biggest call bets at", "Value": f"{c['nifty_call_wall']:,.0f}", "Meaning": "often acts as a ceiling"})
            rows.append({"Item": "Biggest put bets at", "Value": f"{c['nifty_put_wall']:,.0f}", "Meaning": "often acts as a floor"})
        dte = c.get("days_to_expiry")
        rows.append({"Item": "Next expiry", "Value": f"{k.get('expiry') or '?'}" + (f" ({int(dte)} day{'s' if int(dte) != 1 else ''} away)" if dte is not None else ""),
                     "Meaning": "expiry day = faster, riskier moves" if dte == 0 else ""})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"Meaning": st.column_config.TextColumn(width="large")})
    for ev in k.get("events") or []:
        warnbox(f"📅 <b>{html.escape(ev['name'])}</b> today ({html.escape(ev.get('impact', ''))} impact)")


def page_signals(source: str) -> None:
    st.markdown('<div class="hero"><div><h1>📣 Signals & results</h1><div class="sub">Every signal the system '
                'sent, and how it ended</div></div></div>', unsafe_allow_html=True)
    paper_banner()
    j = D.journal(source)
    if j.empty:
        st.info("No completed days yet. Results appear here after the 15:45 end-of-day report.")
        return
    j = j.copy()
    j["rule_name"] = j["rule"].map(rule_name)
    sent = j[j["sent"]]
    done = sent[sent["outcome"].isin(["target", "stop", "time_exit"])]
    wins = int((done["net_pts"] > 0).sum())
    a, b, c, d = st.columns(4)
    a.markdown(kpi("Signals sent", f"{len(sent)}", f"over {sent['date'].nunique()} days"), unsafe_allow_html=True)
    a2 = 100 * wins / len(done) if len(done) else np.nan
    b.markdown(kpi("Made money", f"{a2:.0f}%" if np.isfinite(a2) else "–", f"{wins} of {len(done)} after costs"),
               unsafe_allow_html=True)
    tot = done["net_pts"].sum()
    c.markdown(kpi("Total after costs", f"{tot:+,.0f} pts", f"≈ {'+' if tot >= 0 else '−'}₹{abs(tot) * 65:,.0f} for 1 futures lot",
                   "up" if tot >= 0 else "down"), unsafe_allow_html=True)
    d.markdown(kpi("Average per signal", f"{done['net_pts'].mean():+.1f} pts" if len(done) else "–",
                   f"before costs {done['pts'].mean():+.1f} pts" if len(done) else ""), unsafe_allow_html=True)
    explain("'After costs' subtracts broker fees, taxes and the small price loss when buying/selling "
            "(about 16 points per futures lot round trip). A signal can be right on direction and still lose money "
            "if the move is smaller than the costs.")
    l, r = st.columns([2, 1])
    with l:
        section("Running total, after costs")
        st.plotly_chart(C.cumulative_chart(done), width="stretch", config={"displayModeBar": False})
    with r:
        section("How signals ended")
        st.plotly_chart(C.outcome_bars(done["outcome"].value_counts().to_dict()), width="stretch",
                        config={"displayModeBar": False})
        st.caption("Target = hit the profit level. Stop = hit the loss limit. Time exit = closed at 15:10.")
    section("All signals")
    show = j.sort_values(["date", "signal_time"], ascending=False)
    tbl = pd.DataFrame({
        "Day": show["date"].dt.strftime("%d %b"), "Time": pd.to_datetime(show["signal_time"], errors="coerce").dt.strftime("%H:%M"),
        "Idea": np.where(show["side"] > 0, "BUY", "SELL"), "Strategy": show["rule_name"],
        "Sent?": np.where(show["sent"], "Yes", "No – " + show["skip_reason"].astype(str).replace("None", "")),
        "Entry": show["entry"], "Result": show["outcome"].astype(str).str.replace("_", " "),
        "Points": show["pts"], "After costs": show["net_pts"], "Why": show.get("why", "")})
    st.dataframe(tbl, hide_index=True, width="stretch",
                 column_config={"Entry": st.column_config.NumberColumn(format="%.0f"),
                                "Points": st.column_config.NumberColumn(format="%+.0f"),
                                "After costs": st.column_config.NumberColumn(format="%+.1f"),
                                "Why": st.column_config.TextColumn(width="large")})


def page_reports(source: str, day: str | None) -> None:
    st.markdown('<div class="hero"><div><h1>📄 Reports</h1><div class="sub">End-of-day and weekly scorecards</div>'
                '</div></div>', unsafe_allow_html=True)
    t1, t2 = st.tabs(["End of day", "Weekly scorecard"])
    with t1:
        if not day:
            st.info("No day selected.")
        else:
            b = D.day_bundle(source, day)
            e = b.get("eod")
            if not e:
                st.info("The end-of-day report is built at 15:45.")
            else:
                dd = e["day"]
                a, bb, c = st.columns(3)
                a.markdown(kpi("Close", f"{dd['close']:,.0f}", f"{dd['close'] - e['prev_close']:+,.0f} pts",
                               "up" if dd['close'] >= e['prev_close'] else "down"), unsafe_allow_html=True)
                bb.markdown(kpi("Range", f"{dd['range']:,.0f} pts", f"{dd['range_atr']:.1f}× a normal day"), unsafe_allow_html=True)
                c.markdown(kpi("Day type", dd["type"].capitalize(), f"{dd['bars']} of 75 five-minute bars received"),
                           unsafe_allow_html=True)
                section("Each signal and why it worked or failed")
                rows = [{"Time": pd.Timestamp(s["signal_time"]).strftime("%H:%M"), "Idea": "BUY" if s["side"] > 0 else "SELL",
                         "Strategy": rule_name(s["rule"]), "Sent?": "Yes" if s.get("sent") else "No",
                         "Result": str(s.get("outcome", "")).replace("_", " "), "Points": s.get("pts"),
                         "Why": " · ".join(s.get("why", []))} for s in e["signals"]]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                             column_config={"Points": st.column_config.NumberColumn(format="%+.0f"),
                                            "Why": st.column_config.TextColumn(width="large")})
    with t2:
        reps = D.weekly_reports(source)
        if not reps:
            st.info("The first weekly scorecard is made on Saturday after a live week.")
        for r in reps[:8]:
            with st.expander(f"Week {pd.Timestamp(r['start']):%d %b} – {pd.Timestamp(r['end']):%d %b %Y}", expanded=r is reps[0]):
                st.text(strip_tags(r.get("text", "")))


def page_research() -> None:
    st.markdown('<div class="hero"><div><h1>🔬 10-year test</h1><div class="sub">Would these strategies have made '
                'money on Nifty since 2016?</div></div></div>', unsafe_allow_html=True)
    df = D.rules_study()
    g = D.gate()
    if df.empty:
        st.info("Run `python -m src.model.index_study` first.")
        return
    p0, p1 = df.attrs.get("period", ("", ""))
    status = g.get("status", "NO_GO")
    a, b, c = st.columns(3)
    a.markdown(kpi("Verdict", {"NO_GO": "❌ Not yet", "GO_RULES": "✅ Rule passes", "GO_MODEL": "✅ Model passes"}[status],
                   "no strategy made money after costs" if status == "NO_GO" else ""), unsafe_allow_html=True)
    p1df = df[df.profile == "p1"]
    b.markdown(kpi("Trades tested", f"{int(p1df['n'].sum()):,}", f"{p0} → {p1}"), unsafe_allow_html=True)
    m = g.get("model", {}).get("stats", {})
    c.markdown(kpi("Smart filter (model)", f"{m.get('net_pts', float('nan')):+.1f} pts/trade" if m else "–",
                   f"wins {m.get('win_%', 0):.0f}%, needs {m.get('breakeven_%', 0):.0f}%" if m else "", "down"),
               unsafe_allow_html=True)
    explain("Each strategy was run on every 5-minute bar from 2016 to 2024 (the last 2 years are kept locked as a "
            "final exam). 'Target' choice: <b>1:1</b> means the profit target is as far away as the stop-loss.")
    prof = st.radio("Profit target", ["p05", "p1", "p2", "eod"], index=1, horizontal=True,
                    format_func={"p05": "Small (½ of stop)", "p1": "Equal to stop (1:1)", "p2": "Big (2× stop)",
                                 "eod": "No target, hold till 15:10"}.get)
    d = df[df.profile == prof]
    l, r = st.columns(2)
    with l:
        section("Average points per trade")
        st.plotly_chart(C.rules_net_chart(d), width="stretch", config={"displayModeBar": False})
        st.caption("Light bar = before costs (≈ 0 for every strategy). Dark bar = after costs (all negative).")
    with r:
        section("Won vs needed to break even")
        st.plotly_chart(C.win_vs_needed_chart(d), width="stretch", config={"displayModeBar": False})
        st.caption("● blue = how often it won. ◇ = how often it needed to win to break even. "
                   "Blue to the left of ◇ means it loses money over time.")
    section("Full table")
    st.dataframe(d[["rule", "n", "win_%", "breakeven_%", "avg_win_pts", "avg_loss_pts", "gross_pts", "net_pts",
                    "opt_rs_per_lot"]].rename(columns={
        "rule": "Strategy", "n": "Trades", "win_%": "Won %", "breakeven_%": "Needed %", "avg_win_pts": "Avg win (pts)",
        "avg_loss_pts": "Avg loss (pts)", "gross_pts": "Before costs", "net_pts": "After costs",
        "opt_rs_per_lot": "Option buyer ₹/lot (approx.)"}), hide_index=True, width="stretch",
        column_config={c_: st.column_config.NumberColumn(format="%.1f") for c_ in
                       ["Won %", "Needed %", "Avg win (pts)", "Avg loss (pts)", "Before costs", "After costs"]}
        | {"Option buyer ₹/lot (approx.)": st.column_config.NumberColumn(format="%.0f")})
    warnbox("Why a high win rate isn't enough: with a small target (½ of the stop) the strategies win often, but "
            "each loss is twice each win, so they still lose money. Always compare 'Won %' with 'Needed %'.")


def page_health(day: str | None) -> None:
    st.markdown('<div class="hero"><div><h1>🩺 System health</h1><div class="sub">Is everything running?</div>'
                '</div></div>', unsafe_allow_html=True)
    import pandas as _pd
    today = str(_pd.Timestamp.now(tz="Asia/Kolkata").date())
    js = D.job_states(today)
    section(f"Today's jobs ({_pd.Timestamp(today):%d %b})")
    names = {"morning": "Build morning kit (08:15)", "kit": "Send morning kit (09:05)", "stream": "Live feed (09:05–15:31)",
             "close": "Save the day (15:35)", "eod": "End-of-day report (15:45)", "nightly": "Nightly data update (18:45)",
             "weekly": "Weekly model check (Sat)"}
    icon = {"done": "✅ done", "running": "⏳ running", "failed": "❌ failed", "pending": "⌛ waiting"}
    st.dataframe(pd.DataFrame([{"Job": v, "Status": icon.get(js.get(k, {}).get("status", "pending"), "?"),
                                "When": js.get(k, {}).get("at", ""), "Note": js.get(k, {}).get("result") or js.get(k, {}).get("error", "")}
                               for k, v in names.items()]), hide_index=True, width="stretch")
    section("Data last updated")
    st.dataframe(pd.DataFrame([{"Data": k, "Up to": v} for k, v in D.data_freshness().items()]),
                 hide_index=True, width="stretch")
    load_env()
    mode = os.environ.get("NOTIFY_MODE") or "live (default when Telegram is set)"
    g = D.gate()
    section("Settings")
    st.dataframe(pd.DataFrame([
        {"Setting": "Telegram mode", "Value": mode, "Meaning": "dry = messages only saved to a file, live = sent to phones"},
        {"Setting": "Model status", "Value": g.get("status"), "Meaning": "re-checked every Saturday"},
        {"Setting": "Last model check", "Value": g.get("asof", "–"), "Meaning": ""}]), hide_index=True, width="stretch")


def page_learn() -> None:
    st.markdown('<div class="hero"><div><h1>📚 Learn the words</h1><div class="sub">Plain-English meanings of '
                'everything on this site</div></div></div>', unsafe_allow_html=True)
    terms = [
        ("Nifty 50", "One number that tracks India's 50 biggest listed companies, like a class average."),
        ("Point", "One unit of the Nifty number. If Nifty goes from 25,000 to 25,050 it moved 50 points."),
        ("Lot", "Nifty futures/options are traded in fixed bundles of 65 units. 1 point × 65 = ₹65 per lot."),
        ("Futures", "A contract that moves 1-for-1 with Nifty. Profit/loss = points moved × 65 per lot."),
        ("Option (CE / PE)", "A contract that gains when Nifty rises (CE, call) or falls (PE, put). Cheaper to buy, "
                             "but loses value every day as expiry approaches."),
        ("Expiry", "The day options/futures settle (Nifty weekly options expire on Tuesdays). Expiry days are fast and risky."),
        ("Candle", "A bar showing a time slice (here 5 minutes): where price opened, closed, and its high/low. "
                   "Green = closed higher than it opened, red = lower."),
        ("Support / resistance", "Price lines where buying (support, a floor) or selling (resistance, a ceiling) "
                                 "often shows up, usually from earlier highs and lows."),
        ("Pivot, R1/S1, CPR, Camarilla", "Standard formulas that turn yesterday's high, low and close into today's "
                                         "possible support and resistance lines."),
        ("VWAP", "The day's average price weighted by how much was traded. Above it = buyers in control today."),
        ("Breakout", "Price pushes through a support or resistance line."),
        ("Stop-loss (stop)", "The price where you exit to cap the loss if the idea is wrong."),
        ("Target", "The price where you take the profit."),
        ("Costs", "Broker fee + taxes + the small loss from buying slightly higher / selling slightly lower than the "
                  "screen price. About 16 points per futures lot round trip."),
        ("Win rate vs break-even rate", "Win rate = how often a strategy made money. Break-even rate = how often it "
                                        "*needs* to win to not lose overall (depends on win size vs loss size)."),
        ("VIX (fear index)", "How big the market expects moves to be. High/rising VIX = nervous market, bigger swings."),
        ("Put/Call ratio (PCR)", "Puts bet on a fall, calls on a rise. The ratio of open bets hints at where big "
                                 "players expect support (puts) and resistance (calls)."),
        ("PAPER", "Practice mode: the idea is shown for learning, not because it has proven to make money."),
        ("Backtest", "Running a strategy on past data to see what would have happened, costs included."),
        ("NO_GO / GO", "The automatic exam a strategy must pass (profit after costs, stable over time, not luck). "
                       "Until something passes, signals stay PAPER."),
    ]
    for t, d in terms:
        st.markdown(f'<div class="sigcard"><div class="head">{t}</div><div class="muted" style="font-size:.95rem">{d}</div></div>',
                    unsafe_allow_html=True)


@st.fragment(run_every="30s")
def auto_refresh() -> None:
    """During market hours, re-run the page every 30 s so the live chart and alerts stay current."""
    from src.ops.calendar import MarketCalendar
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    # Only the fragment's own 30 s timer may trigger a refresh. During a normal page run (first load or a
    # click on another page) the last full run is "now", so we do nothing and the click is not swallowed.
    last = st.session_state.get("_full_run_at")
    if last is None or (now - last).total_seconds() < 25:
        return
    if MarketCalendar().is_open(now.to_pydatetime()):
        st.cache_data.clear()
        st.rerun(scope="app")


# ------------------------------------------------------------------ main
def main() -> None:
    if not login_gate():
        return
    st.session_state["_full_run_at"] = pd.Timestamp.now(tz="Asia/Kolkata")
    source, day = pick_day()
    pages = [
        st.Page(lambda: page_today(source, day), title="Today", icon="📊", url_path="today", default=True),
        st.Page(lambda: page_kit(source, day), title="Morning kit", icon="🌅", url_path="kit"),
        st.Page(lambda: page_signals(source), title="Signals & results", icon="📣", url_path="signals"),
        st.Page(lambda: page_reports(source, day), title="Reports", icon="📄", url_path="reports"),
        st.Page(page_research, title="10-year test", icon="🔬", url_path="research"),
        st.Page(lambda: page_health(day), title="System health", icon="🩺", url_path="health"),
        st.Page(page_learn, title="Learn the words", icon="📚", url_path="learn"),
    ]
    if source == "Live":
        auto_refresh()
    st.navigation(pages, position="top").run()
    st.sidebar.caption("Read-only. Never places orders. Not investment advice.")


main()
