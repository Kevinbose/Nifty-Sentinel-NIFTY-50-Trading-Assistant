"""The live "brain" for one Nifty session. Used by the real stream AND by replay, so a replayed
day produces exactly what the live system would have sent.

    on_bars(5-min bars of all symbols)  ->  Track N row for the new NIFTY bar (same builder as
    training)  ->  monitors (sharp move, VIX, levels, gap)  ->  bar-level model (src/model/bar_scorer.py) -> signal card
    ->  trade trackers (entry / target / stop / time exit)  ->  notifier + journal.

Nothing here places orders.
"""
from __future__ import annotations

import html
import json
import logging
import threading
import uuid
from pathlib import Path
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from ..common.config import PATHS
from ..common.io import read_table
from ..common.market import nifty50
from ..features.bar_features import add_bar_features
from ..features.index_intraday import INDEX, build_track_n, index_levels
from ..labels.bar_labels import eligible
from ..model.bar_scorer import BarScorer, latest_bundle
from ..reports.model_reasons import model_reasons, patterns_seen
from ..reports.premarket import _SessionMap
from ..reports.signal_card import build_model_card, buttons, gate_status
from ..strategy import model_cfg
from ..strategy.base import hm_to_min
from . import monitors as mon
from .books import TraderBook, read_feedback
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


def held_note(side: int, when, entry: float, reason: str, rank: int) -> str:
    """Telegram note for a pick held back from the trader: information only (no buttons, not a card)."""
    word = "BUY" if side > 0 else "SELL"
    return (f"⏸ <b>Held, not a signal</b> · {pd.Timestamp(when):%H:%M}\n"
            f"The model also picked a {word} at {entry:,.0f} (its pick {rank} today), but it was not sent: "
            f"{html.escape(reason)}.\n"
            "Nothing to do. The system follows it on paper; the evening report shows how it would have done.")


def _num(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


@dataclass
class IndexSession:
    session: date
    notifier: object
    cfg: dict = field(default_factory=lambda: model_cfg("index.yaml"))
    max_signals: int | None = None                # cards a day (None: no card cap; the live limit is trades TAKEN)
    cal: MarketCalendar = field(default_factory=MarketCalendar)
    history: pd.DataFrame | None = None
    feedback_file: object = None                 # trader taps (bot writes data/live/<date>/feedback.jsonl)
    feedback_live: bool = True                   # live: every tap so far counts; replay: taps up to the bar's end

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
        self.system_ids: set[str] = set()           # signals in the system's tested book (one open at a time)
        self.sent_signals: list[dict] = []
        self.seen_signal_keys: set = set()
        self.seen_bars: set = set()
        self.journal: list[dict] = []
        self.tn_today = pd.DataFrame()
        self.all_signals = pd.DataFrame()
        self._lock = threading.RLock()
        self.index_slots: dict = {}                    # NIFTY bar_start -> bar_end received so far
        self.bar_keys: set = set()                     # (symbol, bar_start) already taken in: no duplicates
        bundle = latest_bundle()
        self.scorer = BarScorer(bundle) if bundle else None
        if self.scorer is None:
            log.warning("no bar-level model bundle (models/index_m/LATEST): no buy/sell signals today")
        bmc = self.cfg.get("bar_model", {})
        self.trader_cap = int(bmc.get("trader_max_signals_per_day", bmc.get("max_signals_per_day", 4)))
        mt = bmc.get("trader_max_taken_per_day")
        self.book = TraderBook(max_sent=self.max_signals, max_taken=None if mt is None else int(mt))
        if self.feedback_file is None:
            self.feedback_file = PATHS.live / str(self.session) / "feedback.jsonl"
        self.silent = False
        self.late_until = None                         # late start: bars before this were filled, never live
        self.sent_before: set | None = None            # restart: signal ids Telegram already got (from the outbox)

    # ------------------------------------------------------------------ features
    def track_n(self) -> pd.DataFrame:
        """Track N + Track M rows for today (multi-bar features use the history days too)."""
        bars = pd.concat([self.hist, *self.today], ignore_index=True)
        tn = add_bar_features(build_track_n(bars, self.prev_levels, self.ndaily), self.cfg)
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
            # a bar seen before (late tick re-emitting a closed bar, or the saved file replayed after a
            # restart) is dropped: the first copy wins. Duplicates multiply rows in track_n and skew
            # every multi-bar feature after them.
            keys = list(zip(bars["symbol"], pd.to_datetime(bars["bar_start"])))
            keep = []
            for k in keys:
                keep.append(k not in self.bar_keys)
                self.bar_keys.add(k)
            if not all(keep):
                log.warning("dropped %d duplicate bar(s): %s", keep.count(False),
                            sorted({f"{s} {b:%H:%M}" for (s, b), ok in zip(keys, keep) if not ok})[:5])
                bars = bars[np.array(keep)]
            if bars.empty:
                return []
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
            live = self.feedback_live and cut is not None and not self.silent
            self._apply_feedback(None if live else self.index_slots[last])
            sent = []
            for row in new.to_dict("records"):
                self.seen_bars.add(row["bar_start"])
                for a in mon.on_bar(self.state, row, self.mcfg):
                    sent.append(self._send(a.kind, a.text, a.severity, a.key, a.audience))
                sent += self._update_trackers(row)
            sent += self._model_signals(tn, new)
            return [s for s in sent if s]

    def resume(self, bars_csv) -> int:
        """After a mid-day restart: replay today's saved bars SILENTLY so trackers, journal and the
        trader book are rebuilt (taps applied in time order). Returns the number of slots replayed."""
        from .jobs import load_saved_bars
        b = load_saved_bars(bars_csv)
        if b.empty:
            return 0
        # cards Telegram really got before the restart: a pick found only now (e.g. after a config
        # change) must not be recorded as sent
        ob = Path(bars_csv).parent / "outbox.jsonl"
        self.sent_before = set()
        if ob.exists():
            for line in ob.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("type") == "signal" and str(r.get("dedup_key", "")).startswith("sig:"):
                    self.sent_before.add(r["dedup_key"][4:])
        self.silent = True
        try:
            for _, g in b.sort_values("bar_start").groupby("bar_start", sort=True):
                self.on_bars(g)
        finally:
            self.silent = False
        return len(self.seen_bars)

    def _send(self, kind, text, severity, key, audience="trader", payload=None, btns=None) -> dict:
        if self.silent:                                 # resume after a restart: rebuild state, send nothing
            return {"kind": kind, "severity": severity, "key": key, "text": text, "id": None}
        mid = self.notifier.send(kind, text, severity, dedup_key=key, audience=audience, payload=payload, buttons=btns)
        rec = {"kind": kind, "severity": severity, "key": key, "text": text, "id": mid}
        return rec

    def _apply_feedback(self, cutoff) -> None:
        """Trader taps up to `cutoff` (wall clock live; the bar's end in replay / resume)."""
        recs = read_feedback(self.feedback_file)
        if cutoff is not None:
            cut = pd.Timestamp(cutoff)
            recs = [r for r in recs if pd.Timestamp(r["ts"]) <= cut]
        self.book.apply_feedback(recs)

    def _model_signals(self, tn: pd.DataFrame, new: pd.DataFrame) -> list[dict]:
        """The bar-level model scores today's bars; `select_signals` (same as offline) picks BUY/SELL.
        Every pick goes to the system paper book; the trader book decides whether it is SENT."""
        if new.empty or self.scorer is None:
            return []
        el = eligible(tn, self.cfg)
        if not el.any():
            return []
        sc = self.scorer.scores(tn, el)
        # tested list: the model's first `max_signals_per_day` picks of the day (frozen in the bundle);
        # trader feed: the same picks continued up to `trader_max_signals_per_day` (configs/index.yaml),
        # because the trader decides with his taps. Picks beyond the tested ones never enter the system book.
        tested_rows = set(self.scorer.picks(sc)["row"])
        picks = self.scorer.picks(sc, cap=self.trader_cap)
        rows = []
        for pk in picks.itertuples(index=False):
            r = tn.loc[pk.row]
            rows.append({"bar_start": r["bar_start"], "signal_time": r["available_at"], "strategy_id": "model",
                         "side": int(pk.side), "p": float(pk.p), "ref_entry_price": float(r["close"])})
        self.all_signals = pd.DataFrame(rows)
        new_bs = set(new["bar_start"])
        prof, bm = self.scorer.prof, self.scorer.bm
        out = []
        for rank, pk in enumerate(picks.itertuples(index=False), start=1):     # rank = pick of the day
            r = tn.loc[pk.row]
            side = int(pk.side)
            k = ("model", side, r["bar_start"])
            if r["bar_start"] not in new_bs or k in self.seen_signal_keys:
                continue
            self.seen_signal_keys.add(k)
            # Two books (src/ops/books.py):
            #  system book = the tested trade list: one open trade at a time, every one followed on paper
            #  trader feed = Telegram: follows the trader's taps (Skipped / no tap / Exited free his slot),
            #                so he can get a signal while the system's own paper trade is still open
            sid = uuid.uuid5(uuid.NAMESPACE_OID, f"model{side}{r['bar_start']}").hex[:10]
            tested = pk.row in tested_rows
            sys_open = self.scorer.one_position and any(not self.trackers[s].done for s in self.system_ids
                                                        if s in self.trackers)
            system = tested and not sys_open
            # why it is outside the tested list: its paper trade was open / picks 5-8 / pick 9 or later
            extra = None if system else ("open" if tested else "beyond" if rank <= 8 else "late")
            entry = float(r["close"])
            stop = entry - side * prof["k"] * float(r["atr_d"])
            hold = self.scorer.hold
            exit_by = min(pd.Timestamp(r["bar_end"]) + pd.Timedelta(minutes=5 * hold),
                          pd.Timestamp(r["date"]).tz_localize(r["bar_end"].tz)
                          + pd.Timedelta(minutes=hm_to_min(self.cfg["barriers"]["vertical"])))
            p_show = self.scorer.display_p(side, float(pk.p))
            by_book = False
            if self.late_until is not None and pd.Timestamp(r["available_at"]) <= self.late_until:
                decision = "before the system was started"      # system paper book only, never a card
            elif self.silent and self.sent_before is not None and sid not in self.sent_before:
                decision = "found while the system was restarting (not sent)"
            else:
                decision = self.book.on_signal(sid)
                by_book = True
            sent = decision == "send"
            # held = the model's pick, kept from Telegram and not in the system's tested book (its own
            # paper trade was open, or it is a pick past the tested list). It is still journaled and
            # followed on paper, so the dashboard and the evening report show what it would have done.
            held = not (system or sent)
            if held:
                log.info("model %s at %s held (%s); not in the system's book (%s)",
                         "BUY" if side > 0 else "SELL", r["bar_start"], decision,
                         "its paper trade is still open" if extra == "open" else f"pick {rank} of the day")
            if system:
                self.system_ids.add(sid)
            # every pick is followed bar by bar (held ones only on paper: Telegram never hears about them)
            self.trackers[sid] = TradeTracker(sid, side, stop, float(prof["rr"]), self.cfg["barriers"]["vertical"],
                                              max_bars=hold)
            self.journal.append({"signal_id": sid, "date": str(self.session), "rule": "model", "side": side,
                                 "signal_time": str(r["available_at"]), "ref_entry": entry, "stop": stop,
                                 "rr": float(prof["rr"]), "max_bars": hold, "p": p_show,
                                 "sent": sent, "skip_reason": None if sent else decision, "system": system,
                                 "extra": extra, "held": held, "rank": rank,
                                 "paper": self.gate.get("paper", True),
                                 # for scoring the tested instrument (sold/bought option) in the weekly card
                                 "vix": _num(r.get("nx_vix")), "dte": _num(r.get("k_dte"))})
            if not sent:
                if by_book:          # held by the trader's book: tell him, as a note (not a card, no buttons)
                    out.append(self._send("held", held_note(side, r["available_at"], entry, decision, rank),
                                          "WARN", f"held:{sid}", payload={"signal_id": sid, "side": side,
                                                                          "entry": entry, "reason": decision}))
                continue
            feats = r.to_dict()
            why = model_reasons(self.scorer.explain(r, side), feats)
            sig = {"side": side, "ref_entry_price": entry, "stop_price": stop, "rr": prof["rr"],
                   "signal_time": r["available_at"], "exit_by": f"{exit_by:%H:%M}", "p": p_show,
                   "breakeven": self.scorer.breakeven(side), "extra": extra}
            text, payload = build_model_card(sig, feats, self.cfg, self.gate, why, patterns_seen(feats, side),
                                             self.scorer.history(side, p_show), signal_id=sid)
            self.sent_signals.append(payload)
            out.append(self._send("signal", text, "SIGNAL", f"sig:{sid}", payload=payload, btns=buttons(sid)))
        return out

    def _update_trackers(self, row: dict) -> list[dict]:
        """Paper book: every tracker advances. Telegram hears about a trade ONLY if the trader
        tapped Took it on it (and has not tapped Exited)."""
        out = []
        tag = "🧪 PAPER · " if self.gate.get("paper", True) else ""
        for sid, tr in self.trackers.items():
            if tr.done:
                continue
            for ev in tr.on_bar(row):
                j = next((x for x in self.journal if x["signal_id"] == sid), None)
                if j is not None:
                    if ev.kind == "entry":
                        j.update(entry=ev.price, entry_time=str(ev.time))
                    elif ev.kind in ("target", "stop", "time_exit", "cancel"):
                        j.update(outcome=ev.kind, exit=ev.price, exit_time=str(ev.time), pts=ev.pts,
                                 mfe=(tr.result or {}).get("mfe"), mae=(tr.result or {}).get("mae"),
                                 vix_exit=_num(row.get("nx_vix")))
                if ev.kind == "entry":
                    if self.book.decision.get(sid) == "took":
                        out.append(self._send("trade_entry", f"{tag}Your trade: {ev.text}", "SIGNAL",
                                              f"trk:{sid}:entry", payload={"signal_id": sid, "price": ev.price}))
                    continue
                if self.book.on_close(sid, ev.kind):
                    what = {"target": "hit its target", "stop": "hit its stop", "time_exit": "reached its time exit",
                            "cancel": "was cancelled"}[ev.kind]
                    out.append(self._send(f"trade_{ev.kind}", f"{tag}Your trade {what}. {ev.text}\n"
                                          "You're free for the next signal.", "SIGNAL", f"trk:{sid}:{ev.kind}",
                                          payload={"signal_id": sid, "price": ev.price, "pts": ev.pts}))
        return out

    # ------------------------------------------------------------------ end of day
    def close(self, out_dir=None) -> None:
        out = out_dir or (PATHS.live / str(self.session))
        out.mkdir(parents=True, exist_ok=True)
        if len(self.tn_today):
            self.tn_today.to_parquet(out / "track_n_today.parquet", index=False)
        if len(self.all_signals):
            self.all_signals.to_parquet(out / "signals_all.parquet", index=False)
        for j in self.journal:                       # trader book view of each signal
            j["decision"] = self.book.label(j["signal_id"])
        (out / "journal.json").write_text(json.dumps(self.journal, indent=1, default=str), encoding="utf-8")
        (out / "trader_book.json").write_text(json.dumps(self.book.state(), indent=1, default=str), encoding="utf-8")
        (out / "monitor_state.json").write_text(json.dumps(
            {"levels": self.state.levels, "atr": self.state.atr, "prev_close": self.state.prev_close,
             "day_open": self.state.day_open, "last_close": self.state.last_close}, default=float, indent=1))


def replay_day(session: date, notifier, history: pd.DataFrame | None = None, clock=None,
               feedback_file=None) -> IndexSession:
    """Feed a past day's processed 5-min bars, slot by slot, through IndexSession. Taps (if a
    feedback file is given) count from their timestamp, like they would have live."""
    b = read_table(PATHS.processed / "intraday" / "interval=5m.parquet")
    day = b[(b["date"] == pd.Timestamp(session)) & b["symbol"].isin(needed_symbols())]
    if day.empty:
        raise ValueError(f"no 5-min bars for {session}")
    hist = history
    if hist is None:
        days = sorted(d for d in b.loc[b["symbol"] == INDEX, "date"].unique() if d < pd.Timestamp(session))[-HISTORY_SESSIONS:]
        hist = b[b["date"].isin(days) & b["symbol"].isin(needed_symbols())].reset_index(drop=True)
    s = IndexSession(session, notifier, history=hist, feedback_file=feedback_file or Path("__no_taps__"),
                     feedback_live=False)
    for t, g in day.sort_values("bar_start").groupby("bar_start", sort=True):
        if clock is not None:
            clock.set(pd.Timestamp(g["bar_end"].iloc[0]).to_pydatetime())
        s.on_bars(g)
    return s

