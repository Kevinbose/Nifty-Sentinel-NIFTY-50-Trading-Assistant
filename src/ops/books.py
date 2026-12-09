"""Two books for one session.

TraderBook  -- what Telegram follows: the trader's taps decide whether the next signal is sent.
    Skipped                         slot free straight away -> the next signal is sent
    Took it                         slot busy -> later signals are held ("you're in a trade")
    Exited                          slot free again
    Took it, then stop/target/15:10 slot frees by itself; Telegram says "your trade hit ..."
    no tap when the next signal comes   the earlier one counts as Skipped
    a late "Took it"                accepted; the record is corrected (slot busy if the trade is live)
    daily cap                       at most `max_taken` trades TAKEN a day (Took it / Exited); skipped,
                                    untapped or held cards do not count (user, 2026-12-09). `max_sent`
                                    (cards a day) is optional and off live.

System paper book -- IndexSession.system_ids + journal (system=True): the TESTED trade list. The model's
    first `max_signals_per_day` (4) picks of the day, one open trade at a time, every signal followed whatever
    the trader taps, exactly as the study that passed the gates. Outside it, but still sent to the trader
    if HIS slot is free (journal system=False):
      extra="open"    a tested pick that came while this book's own trade was open
      extra="beyond"  the model's picks 5-8 of the day (added 2026-12-09)
      extra="late"    its 9th or later picks (lost money on average in testing; the card says so)
    Same TradeTracker / resolve_path as the labeller; shown in the dashboard and the EOD / weekly reports
    next to the trader's own book.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

ACTIONS = ("took", "skipped", "exited")


def read_feedback(path: Path | None) -> list[dict]:
    if path is None or not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("action") in ACTIONS and r.get("signal_id"):
            out.append(r)
    return out


@dataclass
class TraderBook:
    max_sent: int | None = None                       # cards a day (None: no card cap)
    max_taken: int | None = None                      # trades the trader TOOK a day (None: no cap)
    sent: list = field(default_factory=list)          # signal ids sent to Telegram, in order
    decision: dict = field(default_factory=dict)      # sid -> took | skipped | exited | no_tap
    closed: dict = field(default_factory=dict)        # sid -> stop | target | time_exit | cancel (system tracker)
    held: list = field(default_factory=list)          # (sid, reason) not sent
    _seen_fb: int = 0

    # ---------------------------------------------------------------- taps
    def apply_feedback(self, records: list[dict]) -> list[tuple[str, str]]:
        """Apply new tap records (the whole file is passed; only unseen lines are used).
        Returns [(sid, action)] newly applied, for card edits."""
        new = records[self._seen_fb:]
        self._seen_fb = len(records)
        applied = []
        for r in new:
            sid, act = r["signal_id"], r["action"]
            if sid not in self.sent:
                continue
            self.decision[sid] = act                      # last tap wins (a late Took it corrects no_tap)
            applied.append((sid, act))
        return applied

    def taken(self) -> int:
        """Trades the trader took today (Took it, or Took it then Exited)."""
        return sum(1 for s in self.sent if self.decision.get(s) in ("took", "exited"))

    def in_trade(self) -> str | None:
        """The signal the trader is in (tapped Took it, not Exited, system trade not closed)."""
        for sid in reversed(self.sent):
            if self.decision.get(sid) == "took" and sid not in self.closed:
                return sid
        return None

    # ---------------------------------------------------------------- new signal
    def on_signal(self, sid: str) -> str:
        """'send' or a reason it is held. Any earlier untapped card now counts as Skipped."""
        for s in self.sent:
            if s not in self.decision:
                self.decision[s] = "no_tap"
        busy = self.in_trade()
        if busy:
            reason = "you're in a trade (tapped Took it)"
        elif self.max_taken is not None and self.taken() >= self.max_taken:
            reason = f"you have taken {self.max_taken} trades today (daily limit)"
        elif self.max_sent is not None and len(self.sent) >= self.max_sent:
            reason = "daily limit of cards reached"
        else:
            self.sent.append(sid)
            return "send"
        self.held.append((sid, reason))
        return reason

    def on_close(self, sid: str, kind: str) -> bool:
        """System tracker closed `sid`. True if the trader is in it (so tell him)."""
        self.closed[sid] = kind
        return self.decision.get(sid) == "took"

    def label(self, sid: str) -> str:
        d = self.decision.get(sid)
        if sid not in self.sent:
            return "not sent"
        return {"took": "Took it", "skipped": "Skipped", "exited": "Exited", "no_tap": "No tap (counted as Skipped)",
                None: "Waiting for your tap"}[d]

    def state(self) -> dict:
        return {"sent": self.sent, "decision": self.decision, "closed": self.closed,
                "held": [list(x) for x in self.held], "in_trade": self.in_trade()}
