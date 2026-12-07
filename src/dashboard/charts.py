"""Plotly figures for the dashboard. Colours follow one fixed palette (light theme):
rise/profit = green, fall/loss = red (always paired with a word or sign, never colour alone),
single-series comparisons = blue, reference lines = grey."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, GREEN, RED, AMBER, VIOLET = "#257de0", "#0aac23", "#dc3c3d", "#f2a600", "#6a4ce2"
FONT = "Inter, -apple-system, Segoe UI, Roboto, sans-serif"
LEVEL_STYLE = {   # name -> (label, colour, dash)
    "prev_high": ("Yesterday high", INK2, "dash"), "prev_low": ("Yesterday low", INK2, "dash"),
    "prev_close": ("Yesterday close", INK2, "dot"), "cpr_tc": ("CPR top", VIOLET, "dot"),
    "cpr_bc": ("CPR bottom", VIOLET, "dot"), "r1": ("R1", INK2, "dashdot"), "s1": ("S1", INK2, "dashdot"),
    "5d_high": ("5-day high", INK2, "longdash"), "5d_low": ("5-day low", INK2, "longdash"),
    "call_wall": ("Call OI wall", INK2, "longdashdot"), "put_wall": ("Put OI wall", INK2, "longdashdot"),
}


def base_layout(fig: go.Figure, height: int = 420, title: str | None = None, yfmt: str = ",.0f") -> go.Figure:
    fig.update_layout(
        template="none", height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=13, color=INK), margin=dict(l=8, r=8, t=48 if title else 16, b=8),
        title=dict(text=title, font=dict(size=15, color=INK), x=0, xanchor="left") if title else None,
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=AXIS, font=dict(family=FONT, size=12, color=INK)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, font=dict(color=INK2, size=12)),
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, tickfont=dict(color=INK2), zeroline=False)
    fig.update_yaxes(gridcolor=GRID, gridwidth=1, linecolor=AXIS, tickfont=dict(color=INK2),
                     zeroline=False, tickformat=yfmt)
    return fig


def price_chart(tn: pd.DataFrame, levels: dict | None, signals: list[dict], show_levels: list[str],
                height: int = 520) -> go.Figure:
    """5-minute candles + chosen key levels + signal entry/stop/target."""
    t = tn.sort_values("bar_start")
    x = pd.to_datetime(t["bar_start"]).dt.tz_localize(None)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=x, open=t["open"], high=t["high"], low=t["low"], close=t["close"], name="Nifty (5-min)",
        increasing=dict(line=dict(color=GREEN, width=1), fillcolor=GREEN),
        decreasing=dict(line=dict(color=RED, width=1), fillcolor=RED), whiskerwidth=0.3,
        hovertext=[f"{a:%H:%M}  O {o:,.0f}  H {h:,.0f}  L {lo:,.0f}  C {c:,.0f}"
                   for a, o, h, lo, c in zip(x, t["open"], t["high"], t["low"], t["close"])], hoverinfo="text"))
    if "vwap" in t:
        fig.add_trace(go.Scatter(x=x, y=t["vwap"], name="Day's average price (VWAP)", mode="lines",
                                 line=dict(color=BLUE, width=2), hovertemplate="VWAP %{y:,.0f}<extra></extra>"))
    lo, hi = float(t["low"].min()), float(t["high"].max())
    pad = (hi - lo) * 0.6 + 20
    for name in show_levels:
        v = (levels or {}).get(name)
        if v is None or not np.isfinite(v) or not (lo - pad <= v <= hi + pad):
            continue
        lab, col, dash = LEVEL_STYLE.get(name, (name, INK2, "dot"))
        fig.add_hline(y=v, line=dict(color=col, width=1, dash=dash), opacity=0.8,
                      annotation=dict(text=f"{lab} {v:,.0f}", font=dict(size=11, color=INK2), bgcolor="rgba(255,255,255,0.8)"),
                      annotation_position="right")
    for s in signals:
        ts = pd.Timestamp(s["signal_time"]).tz_localize(None) if pd.Timestamp(s["signal_time"]).tzinfo is None \
            else pd.Timestamp(s["signal_time"]).tz_convert("Asia/Kolkata").tz_localize(None)
        buy = s["side"] > 0
        sent = s.get("sent", True)
        fig.add_trace(go.Scatter(
            x=[ts], y=[s.get("ref_entry", s.get("entry"))], mode="markers+text",
            marker=dict(symbol="triangle-up" if buy else "triangle-down", size=14 if sent else 10,
                        color=GREEN if buy else RED, line=dict(color="#ffffff", width=2),
                        opacity=1 if sent else 0.45),
            text=["BUY" if buy else "SELL"], textposition="bottom center" if buy else "top center",
            textfont=dict(size=11, color=INK), showlegend=False,
            hovertemplate=(f"<b>{'BUY' if buy else 'SELL'}</b> · {s.get('rule_name', s.get('rule'))}<br>"
                           f"{ts:%H:%M} at %{{y:,.0f}}<br>Stop {s.get('stop', np.nan):,.0f}"
                           + (f"<br>Result: {s.get('outcome', '').replace('_', ' ')} {s.get('pts', np.nan):+,.0f} pts"
                              if s.get("outcome") else "")
                           + ("" if sent else "<br><i>not sent (limit / another trade open)</i>")
                           + "<extra></extra>")))
        if sent and s.get("entry") and s.get("exit_time"):
            xe = pd.Timestamp(s["exit_time"]).tz_convert("Asia/Kolkata").tz_localize(None) \
                if pd.Timestamp(s["exit_time"]).tzinfo else pd.Timestamp(s["exit_time"])
            risk = abs(s["entry"] - s["stop"])
            tgt = s["entry"] + s["side"] * risk
            for y, col, lab in ((s["stop"], RED, "stop"), (tgt, GREEN, "target")):
                fig.add_shape(type="line", x0=ts, x1=xe, y0=y, y1=y, line=dict(color=col, width=2, dash="dot"))
            fig.add_shape(type="rect", x0=ts, x1=xe, y0=min(s["stop"], tgt), y1=max(s["stop"], tgt),
                          fillcolor=GREEN if (s.get("pts") or 0) > 0 else RED, opacity=0.06, line_width=0)
    base_layout(fig, height)
    fig.update_layout(xaxis_rangeslider_visible=False, hovermode="closest", margin=dict(r=140))
    fig.update_xaxes(tickformat="%H:%M", rangebreaks=[dict(bounds=[15.5, 9.25], pattern="hour")])
    return fig


def breadth_chart(tn: pd.DataFrame, height: int = 230) -> go.Figure:
    t = tn.sort_values("bar_start")
    x = pd.to_datetime(t["bar_start"]).dt.tz_localize(None)
    fig = go.Figure(go.Scatter(x=x, y=100 * t["nx_above_vwap_pct"], mode="lines", line=dict(color=BLUE, width=2),
                               fill="tozeroy", fillcolor="rgba(37,125,224,0.08)", name="Stocks above their average",
                               hovertemplate="%{x|%H:%M}: %{y:.0f}% of Nifty stocks above their own VWAP<extra></extra>"))
    fig.add_hline(y=50, line=dict(color=AXIS, width=1, dash="dot"),
                  annotation=dict(text="half", font=dict(size=11, color=INK2)), annotation_position="right")
    base_layout(fig, height, yfmt=".0f")
    fig.update_layout(margin=dict(r=48))
    fig.update_yaxes(range=[0, 100], ticksuffix="%")
    fig.update_xaxes(tickformat="%H:%M")
    return fig


def vix_chart(tn: pd.DataFrame, height: int = 230) -> go.Figure:
    t = tn.sort_values("bar_start")
    x = pd.to_datetime(t["bar_start"]).dt.tz_localize(None)
    fig = go.Figure(go.Scatter(x=x, y=t["nx_vix"], mode="lines", line=dict(color=VIOLET, width=2), name="India VIX",
                               hovertemplate="%{x|%H:%M}: VIX %{y:.2f}<extra></extra>"))
    base_layout(fig, height, yfmt=".1f")
    fig.update_xaxes(tickformat="%H:%M")
    return fig


def cumulative_chart(j: pd.DataFrame, height: int = 320) -> go.Figure:
    t = j.dropna(subset=["net_pts"]).sort_values(["date", "signal_time"])
    fig = go.Figure()
    if len(t):
        cum = t["net_pts"].cumsum()
        fig.add_trace(go.Scatter(x=np.arange(1, len(t) + 1), y=cum, mode="lines+markers",
                                 line=dict(color=BLUE, width=2), marker=dict(size=8, color=BLUE, line=dict(color="#fff", width=2)),
                                 name="Running total", customdata=np.stack([t["date"].dt.strftime("%d %b"), t["rule_name"],
                                                                            t["net_pts"]], axis=1),
                                 hovertemplate="Trade %{x} (%{customdata[0]}, %{customdata[1]})<br>"
                                               "This trade %{customdata[2]:+.0f} pts · total %{y:+,.0f} pts<extra></extra>"))
        fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    base_layout(fig, height, yfmt="+,.0f")
    fig.update_xaxes(title=dict(text="Signal number", font=dict(color=INK2, size=12)), dtick=1 if len(t) < 25 else None)
    fig.update_yaxes(title=dict(text="Points after costs", font=dict(color=INK2, size=12)))
    return fig


def rules_net_chart(df: pd.DataFrame, height: int = 360) -> go.Figure:
    """Net points per trade after costs, one bar per rule (sorted), with the gross for reference."""
    d = df.sort_values("net_pts")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=d["rule"], x=d["gross_pts"], orientation="h", name="Before costs",
                         marker=dict(color="#b6d5f8", line=dict(width=0)),
                         hovertemplate="%{y}: %{x:+.1f} pts per trade before costs<extra></extra>"))
    fig.add_trace(go.Bar(y=d["rule"], x=d["net_pts"], orientation="h", name="After costs",
                         marker=dict(color=BLUE, line=dict(width=0)),
                         text=[f"{v:+.1f}" for v in d["net_pts"]], textposition="outside", cliponaxis=False,
                         textfont=dict(color=INK, size=12),
                         hovertemplate="%{y}: %{x:+.1f} pts per trade after costs<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=INK2, width=1))
    base_layout(fig, height, yfmt="")
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08, legend=dict(traceorder="normal"))
    lo_x = float(min(d["net_pts"].min(), d["gross_pts"].min(), 0)) - 6
    hi_x = float(max(d["net_pts"].max(), d["gross_pts"].max(), 0)) + 4
    fig.update_xaxes(range=[lo_x, hi_x], showgrid=True, gridcolor=GRID, tickformat="+.0f",
                     title=dict(text="Average points per trade (1 lot = 65 × points in ₹)", font=dict(color=INK2, size=12)))
    fig.update_yaxes(showgrid=False)
    return fig


def win_vs_needed_chart(df: pd.DataFrame, height: int = 360) -> go.Figure:
    """Dumbbell: actual win % vs the win % needed to break even."""
    d = df.sort_values("edge_pp")
    fig = go.Figure()
    for rule, w, need in zip(d["rule"], d["win_%"], d["breakeven_%"]):
        fig.add_shape(type="line", y0=rule, y1=rule, x0=w, x1=need, line=dict(color=AXIS, width=3), layer="below")
    fig.add_trace(go.Scatter(y=d["rule"], x=d["win_%"], mode="markers", name="Actually won",
                             marker=dict(size=13, color=BLUE, line=dict(color="#fff", width=2)),
                             hovertemplate="%{y}: won %{x:.0f}% of trades<extra></extra>"))
    fig.add_trace(go.Scatter(y=d["rule"], x=d["breakeven_%"], mode="markers", name="Needed to break even",
                             marker=dict(size=13, color="#ffffff", symbol="diamond", line=dict(color=INK, width=2)),
                             hovertemplate="%{y}: needed %{x:.0f}% to break even<extra></extra>"))
    base_layout(fig, height, yfmt="")
    fig.update_xaxes(showgrid=True, gridcolor=GRID, ticksuffix="%", range=[20, 90],
                     title=dict(text="Share of trades that made money", font=dict(color=INK2, size=12)))
    return fig


def outcome_bars(counts: dict, height: int = 220) -> go.Figure:
    order = [("target", "Target hit", GREEN), ("stop", "Stop hit", RED), ("time_exit", "Time exit", INK2)]
    fig = go.Figure(go.Bar(x=[lab for k, lab, _ in order], y=[counts.get(k, 0) for k, _, _ in order],
                           marker=dict(color=[c for _, _, c in order], line=dict(width=0)), width=0.5,
                           text=[counts.get(k, 0) for k, _, _ in order], textposition="outside",
                           hovertemplate="%{x}: %{y}<extra></extra>"))
    base_layout(fig, height, yfmt="d")
    fig.update_yaxes(showgrid=False, showticklabels=False)
    return fig
