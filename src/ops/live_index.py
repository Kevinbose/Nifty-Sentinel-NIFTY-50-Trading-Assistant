"""The live "brain" for one Nifty session. Used by the real stream AND by replay, so a replayed
day produces exactly what the live system would have sent.

    on_bars(5-min bars of all symbols)  ->  Track N row for the new NIFTY bar (same builder as
    training)  ->  monitors (sharp move, VIX, levels, gap)  ->  rule signals -> signal card
    ->  trade trackers (entry / target / stop / time exit)  ->  notifier + journal.

Nothing here places orders.
"""
from __future__ import annotations

import json
import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from ..common.config import PATHS
from ..common.io import read_table
from ..common.market import nifty50
from ..features.index_intraday import INDEX, build_track_n, index_levels
from ..reports.premarket import _SessionMap
from ..reports.signal_card import build_card, buttons, gate_status
from ..strategy import generate_signals, model_cfg
from . import monitors as mon
from .calendar import MarketCalendar
from .tracker import TradeTracker

log = logging.getLogger("live_index")
HISTORY_SESSIONS = 40              # same warm-up as the offline yearly chunks
SYMBOLS_EXTRA = ["INDIAVIX", "BANKNIFTY"]


def needed_symbols() -> list[str]:
    return [INDEX] + SYMBOLS_EXTRA + nifty50()["symbol"].tolist()


def history_bars(session: date, n: int = HISTORY_SESSIONS) -> pd.DataFrame:
    b = read_table(PATHS.processed / "intraday" / "interval=5m.parquet")
    b = b[b["symbol"].isin(needed_symbols())]
    days = sorted(d for d in b["date"].unique() if pd.Timestamp(d) < pd.Timestamp(session))[-n:]
    return b[b["date"].isin(days)].reset_index(drop=True)


@dataclass
class IndexSession:
    session: date
    notifier: object
    cfg: dict = field(default_factory=lambda: model_cfg("index.yaml"))
    max_signals: int = 3                          # signal cards per day
    cal: MarketCalendar = field(default_factory=MarketCalendar)
    history: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        sess = pd.Timestamp(self.session)
        daily = read_table(PATHS.processed / "daily_prices.parquet")
        prev, _ = index_levels(daily, _SessionMap(self.cal))
        self.prev_levels = prev
        nd = pd.read_parquet(PATHS.features / "track_n_daily.parquet")
        if not (nd["session_date"] == sess).any():
            last = nd.iloc[[-1]].copy()
            log.warning("no daily context row for %s: re-using %s", self.session, last["session_date"].iloc[0].date())
            last["session_date"] = sess
            nd = pd.concat([nd, last], ignore_index=True)
        self.ndaily = nd
        self.hist = self.history if self.history is not None else history_bars(self.session)
        self.today: list[pd.DataFrame] = []
        lv = prev[prev["session_date"] == sess].iloc[0]
        levels = {k[4:]: float(lv[k]) for k in prev.columns if k.startswith("lvl_") and pd.notna(lv[k])}
        c = nd[nd["session_date"] == sess].iloc[-1]
        for k in ("call_wall", "put_wall"):
            if pd.notna(c.get(f"nifty_{k}")):
                levels[k] = float(c[f"nifty_{k}"])
        self.state = mon.DayState(str(self.session), float(lv["atr14"]), float(lv["close"]), levels)
        self.mcfg = mon.mcfg()
        self.gate = gate_status()
        self.trackers: dict[str, TradeTracker] = {}
        self.sent_signals: list[dict] = []
        self.seen_signal_keys: set = set()
        self.seen_bars: set = set()
        self.journal: list[dict] = []
        self.tn_today = pd.DataFrame()
        self.all_signals = pd.DataFrame()
        self._lock = threading.RLock()
        self.index_slots: dict = {}                    # NIFTY bar_start -> bar_end received so far

    # ------------------------------------------------------------------ features
    def track_n(self) -> pd.DataFrame:
        bars = pd.concat([self.hist, *self.today], ignore_index=True)
        tn = build_track_n(bars, self.prev_levels, self.ndaily)
        return tn[tn["date"] == pd.Timestamp(self.session)].reset_index(drop=True)

    # ------------------------------------------------------------------ main hook
    def on_bars(self, bars: pd.DataFrame, process: bool = True) -> list[dict]:
        """bars: closed 5-min bars (training schema). Replay passes whole slots and processes at
        once; the live stream passes bars as they close (process=False) and calls
        `process_ready(now - settle)` every second, so a slot is scored only after the slower
        stocks' bars for it have arrived too. Returns the messages sent (for tests)."""
        if bars is None or bars.empty:
            return []
        bars = bars[bars["symbol"].isin(needed_symbols())]
        with self._lock:
            self.today.append(bars)
            for bs, be in bars.loc[bars["symbol"] == INDEX, ["bar_start", "bar_end"]].itertuples(index=False):
                self.index_slots[bs] = pd.Timestamp(be)
            if len(self.today) > 50:                       # keep the concat in track_n() cheap
                self.today = [pd.concat(self.today, ignore_index=True)]
        if not process or not (bars["symbol"] == INDEX).any():
            return []
        return self.process_ready(None)

    def process_ready(self, cutoff) -> list[dict]:
        """Score every unseen NIFTY slot whose bar_end <= cutoff (None = all)."""
        with self._lock:
            cut = None if cutoff is None else pd.Timestamp(cutoff)
            ready = [bs for bs, be in self.index_slots.items()
                     if bs not in self.seen_bars and (cut is None or be <= cut)]
            if not ready:
                return []
            last = max(ready)
            tn = self.track_n()
            tn = tn[tn["bar_start"] <= last].reset_index(drop=True)     # never score a half-built slot
            self.tn_today = tn
            new = tn[~tn["bar_start"].isin(self.seen_bars)]
            sent = []
            for row in new.to_dict("records"):
                self.seen_bars.add(row["bar_start"])
                for a in mon.on_bar(self.state, row, self.mcfg):
                    sent.append(self._send(a.kind, a.text, a.severity, a.key, a.audience))
                sent += self._update_trackers(row)
            sent += self._signals(tn, new)
            return [s for s in sent if s]

    def _send(self, kind, text, severity, key, audience="trader", payload=None, btns=None) -> dict:
        mid = self.notifier.send(kind, text, severity, dedup_key=key, audience=audience, payload=payload, buttons=btns)
        rec = {"kind": kind, "severity": severity, "key": key, "text": text, "id": mid}
        return rec

    def _signals(self, tn: pd.DataFrame, new: pd.DataFrame) -> list[dict]:
        if new.empty:
            return []
        sig = generate_signals(tn, self.cfg)
        self.all_signals = sig
        fresh = sig[sig["bar_start"].isin(new["bar_start"])]
        out = []
        for s in fresh.to_dict("records"):
            k = (s["strategy_id"], int(s["side"]), s["bar_start"])
            if k in self.seen_signal_keys:
                continue
            self.seen_signal_keys.add(k)
            open_now = [t for t in self.trackers.values() if not t.done]
            row = tn[tn["bar_start"] == s["bar_start"]].iloc[0].to_dict()
            sid = uuid.uuid5(uuid.NAMESPACE_OID, f"{s['strategy_id']}{s['side']}{s['bar_start']}").hex[:10]
            skip = None
            if len(self.sent_signals) >= self.max_signals:
                skip = "daily signal limit reached"
            elif open_now:
                skip = "another signal is still open"
            self.journal.append({"signal_id": sid, "date": str(self.session), "rule": s["strategy_id"],
                                 "side": int(s["side"]), "signal_time": str(s["signal_time"]),
                                 "ref_entry": float(s["ref_entry_price"]), "stop": float(s["stop_price"]),
                                 "sent": skip is None, "skip_reason": skip, "paper": self.gate.get("paper", True)})
            if skip:
                continue
            text, payload = build_card(s, row, self.cfg, self.gate, signal_id=sid)
            self.sent_signals.append(payload)
            self.trackers[sid] = TradeTracker(sid, int(s["side"]), float(s["stop_price"]), 1.0,
                                              self.cfg["barriers"]["vertical"])
            out.append(self._send("signal", text, "SIGNAL", f"sig:{sid}", payload=payload, btns=buttons(sid)))
        return out

    def _update_trackers(self, row: dict) -> list[dict]:
        out = []
        for sid, tr in self.trackers.items():
            if tr.done:
                continue
            for ev in tr.on_bar(row):
                tag = "🧪 PAPER · " if self.gate.get("paper", True) else ""
                out.append(self._send(f"trade_{ev.kind}", f"{tag}{ev.text}", "SIGNAL", f"trk:{sid}:{ev.kind}",
                                      payload={"signal_id": sid, "price": ev.price, "pts": ev.pts}))
                j = next((x for x in self.journal if x["signal_id"] == sid), None)
                if j is not None:
                    if ev.kind == "entry":
                        j.update(entry=ev.price, entry_time=str(ev.time))
                    elif ev.kind in ("target", "stop", "time_exit", "cancel"):
                        j.update(outcome=ev.kind, exit=ev.price, exit_time=str(ev.time), pts=ev.pts,
                                 mfe=(tr.result or {}).get("mfe"), mae=(tr.result or {}).get("mae"))
        return out

    # ------------------------------------------------------------------ end of day
    def close(self, out_dir=None) -> None:
        out = out_dir or (PATHS.live / str(self.session))
        out.mkdir(parents=True, exist_ok=True)
        if len(self.tn_today):
            self.tn_today.to_parquet(out / "track_n_today.parquet", index=False)
        if len(self.all_signals):
            self.all_signals.to_parquet(out / "signals_all.parquet", index=False)
        (out / "journal.json").write_text(json.dumps(self.journal, indent=1, default=str), encoding="utf-8")
        (out / "monitor_state.json").write_text(json.dumps(
            {"levels": self.state.levels, "atr": self.state.atr, "prev_close": self.state.prev_close,
             "day_open": self.state.day_open, "last_close": self.state.last_close}, default=float, indent=1))


def replay_day(session: date, notifier, history: pd.DataFrame | None = None, clock=None) -> IndexSession:
    """Feed a past day's processed 5-min bars, slot by slot, through IndexSession."""
    b = read_table(PATHS.processed / "intraday" / "interval=5m.parquet")
    day = b[(b["date"] == pd.Timestamp(session)) & b["symbol"].isin(needed_symbols())]
    if day.empty:
        raise ValueError(f"no 5-min bars for {session}")
    hist = history
    if hist is None:
        days = sorted(d for d in b.loc[b["symbol"] == INDEX, "date"].unique() if d < pd.Timestamp(session))[-HISTORY_SESSIONS:]
        hist = b[b["date"].isin(days) & b["symbol"].isin(needed_symbols())].reset_index(drop=True)
    s = IndexSession(session, notifier, history=hist)
    for t, g in day.sort_values("bar_start").groupby("bar_start", sort=True):
        if clock is not None:
            clock.set(pd.Timestamp(g["bar_end"].iloc[0]).to_pydatetime())
        s.on_bars(g)
    return s

