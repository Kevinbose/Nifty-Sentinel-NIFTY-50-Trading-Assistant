"""Immediate-alert monitors. Pure functions over the latest closed 5-min bar + small day state,
so the live daemon and the replay test produce the same alerts.

Each returns a list of Alert(kind, severity, key, text, audience). `key` is the de-dup key: the
notifier drops repeats of the same key within the day (configs/notify.yaml cooldowns).
"""
from __future__ import annotations

import html
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from ..common.config import load_yaml
from ..reports.premarket import LEVEL_NAMES


@dataclass
class Alert:
    kind: str
    severity: str
    key: str
    text: str
    audience: str = "trader"


@dataclass
class DayState:
    """What the monitors remember during one session."""
    date: str
    atr: float
    prev_close: float
    levels: dict[str, float]
    day_open: float | None = None
    vix_open: float | None = None
    last_close: float | None = None
    last_vix: float | None = None
    move_marks_hit: set = field(default_factory=set)
    side_of: dict = field(default_factory=dict)        # level -> +1 above / -1 below (with buffer)
    fired: set = field(default_factory=set)            # level-break keys already sent today


def mcfg() -> dict:
    return load_yaml("ops.yaml")["monitors"]


def _hm(t) -> str:
    return f"{t:%H:%M}"


def opening_gap(st: DayState, open_px: float, c: dict) -> list[Alert]:
    g = open_px - st.prev_close
    if abs(g) < c["gap_atr"] * st.atr:
        return []
    word = "UP" if g > 0 else "DOWN"
    return [Alert("gap", "WARN", f"gap:{st.date}",
                  f"⚡ Nifty opened {word} {abs(g):,.0f} pts ({g / st.prev_close * 100:+.2f}%), "
                  f"{abs(g) / st.atr:.1f}× a normal day's range. Opening at {open_px:,.0f}.")]


def sharp_move(st: DayState, bar: dict, c: dict) -> list[Alert]:
    o, cl, hi, lo = bar["open"], bar["close"], bar["high"], bar["low"]
    mv = cl - o
    out = []
    if abs(mv) >= c["sharp_move_atr"] * st.atr or (hi - lo) >= 1.5 * c["sharp_move_atr"] * st.atr:
        word = "jumped" if mv > 0 else "dropped"
        out.append(Alert("sharp_move", "WARN", f"sharp:{st.date}:{_hm(bar['bar_start'])}",
                         f"⚡ Nifty {word} {abs(mv):,.0f} pts in 5 min ({_hm(bar['bar_start'])}), now {cl:,.0f}. "
                         f"Bar range {hi - lo:,.0f} pts vs daily ATR {st.atr:,.0f}."))
    if st.day_open:
        frac = (cl - st.day_open) / st.atr
        for m in c["move_from_open_atr"]:
            k = (m, np.sign(frac))
            if abs(frac) >= m and k not in st.move_marks_hit:
                st.move_marks_hit.add(k)
                out.append(Alert("big_day", "WARN", f"bigday:{st.date}:{m}:{int(np.sign(frac))}",
                                 f"📏 Nifty is {'up' if frac > 0 else 'down'} {abs(cl - st.day_open):,.0f} pts from "
                                 f"today's open ({abs(frac):.1f}× ATR): a big {'up' if frac > 0 else 'down'} day."))
    return out


def vix_spike(st: DayState, vix: float | None, t, c: dict) -> list[Alert]:
    if vix is None or not np.isfinite(vix):
        return []
    out = []
    if st.last_vix and vix / st.last_vix - 1 >= c["vix_bar_pct"]:
        out.append(Alert("vix_spike", "WARN", f"vix5:{st.date}:{_hm(t)}",
                         f"😨 India VIX jumped {(vix / st.last_vix - 1) * 100:.1f}% in 5 min to {vix:.2f}: "
                         f"fear rising, expect bigger swings."))
    if st.vix_open and vix / st.vix_open - 1 >= c["vix_open_pct"]:
        out.append(Alert("vix_day", "WARN", f"vixday:{st.date}",
                         f"😨 India VIX is up {(vix / st.vix_open - 1) * 100:.0f}% since the open ({vix:.2f})."))
    st.last_vix = vix
    return out


def level_breaks(st: DayState, bar: dict, c: dict) -> list[Alert]:
    """One message per bar listing every key level the close moved through (each level and
    direction alerts at most once a day; the buffer stops flicker around a level)."""
    cl, buf = bar["close"], c["level_buffer_atr"] * st.atr
    crossed = {1: [], -1: []}
    for name in c["key_levels"]:
        lv = st.levels.get(name)
        if lv is None or not np.isfinite(lv):
            continue
        side = 1 if cl > lv + buf else -1 if cl < lv - buf else 0
        prev = st.side_of.get(name)
        if side == 0:
            continue
        st.side_of[name] = side
        key = f"{name}:{side}"
        if prev is not None and side != prev and key not in st.fired:
            st.fired.add(key)
            crossed[side].append((name, lv))
    out = []
    for side, items in crossed.items():
        if not items:
            continue
        minor = all(n.startswith(("r2", "s2", "cam")) for n, _ in items)
        names = ", ".join(f"{html.escape(LEVEL_NAMES.get(n, n))} ({v:,.0f})" for n, v in items)
        out.append(Alert("level", "INFO" if minor else "WARN",
                         f"lvl:{st.date}:{_hm(bar['bar_start'])}:{side}",
                         f"📍 Nifty closed {'above' if side > 0 else 'below'} {names} at "
                         f"{_hm(bar['bar_start'])}: now {cl:,.0f}."))
    return out


def init_level_sides(st: DayState, price: float, c: dict) -> None:
    buf = c["level_buffer_atr"] * st.atr
    for name in c["key_levels"]:
        lv = st.levels.get(name)
        if lv is not None and np.isfinite(lv):
            st.side_of[name] = 1 if price > lv + buf else -1 if price < lv - buf else (1 if price >= lv else -1)


def feed_health(now: datetime, last_tick: datetime | None, n_constituents: float | None, st: DayState,
                c: dict) -> list[Alert]:
    out = []
    if last_tick is None or (now - last_tick).total_seconds() > c["stale_feed_s"]:
        age = "no ticks yet" if last_tick is None else f"last tick {(now - last_tick).total_seconds():.0f}s ago"
        out.append(Alert("feed", "CRITICAL", f"feed:{st.date}:{now:%H%M}", f"🛑 Live feed stale: {age}.", "admin"))
    if n_constituents is not None and n_constituents < c["min_constituents"]:
        out.append(Alert("breadth", "WARN", f"breadth:{st.date}",
                         f"Only {int(n_constituents)} of 50 stocks in the last bar: breadth numbers unreliable.",
                         "admin"))
    return out


def on_bar(st: DayState, bar: dict, c: dict | None = None) -> list[Alert]:
    """Run every price monitor for one closed NIFTY 5-min bar (dict with open/high/low/close,
    bar_start and optionally nx_vix)."""
    c = c or mcfg()
    out: list[Alert] = []
    if st.day_open is None:
        st.day_open = bar["open"]
        st.vix_open = bar.get("nx_vix") if bar.get("nx_vix") and np.isfinite(bar.get("nx_vix")) else None
        out += opening_gap(st, bar["open"], c)
        init_level_sides(st, bar["open"], c)
    out += sharp_move(st, bar, c)
    out += level_breaks(st, bar, c)
    out += vix_spike(st, bar.get("nx_vix"), bar["bar_start"], c)
    st.last_close = bar["close"]
    return out
