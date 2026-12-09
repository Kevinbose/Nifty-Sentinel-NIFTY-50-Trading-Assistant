"""Live trade tracker: follows one signal after it is sent and reports Entry / Target / Stop /
Time-exit. It calls the SAME `resolve_path` as the offline labeller, on the bars seen so far,
so "stop hit at 11:40" in Telegram is exactly what the backtest would have counted.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..labels.profiles import resolve_path
from ..strategy.base import hm_to_min


@dataclass
class TrackEvent:
    kind: str            # entry | target | stop | time_exit
    time: pd.Timestamp
    price: float
    pts: float           # points in the trade's favour at this event (0 for entry)
    text: str


@dataclass
class TradeTracker:
    signal_id: str
    side: int
    stop: float
    rr: float
    vertical: str = "15:10"
    max_bars: int | None = None          # bar-level model: max hold from the entry bar (same as labels)
    entry: float | None = None
    risk: float | None = None
    target: float | None = None
    done: bool = False
    bars: list = field(default_factory=list)
    result: dict | None = None

    def on_bar(self, bar: dict) -> list[TrackEvent]:
        """Feed every closed 5-min NIFTY bar AFTER the signal bar, in order."""
        if self.done:
            return []
        out = []
        if self.entry is None:
            self.entry = float(bar["open"])
            self.risk = self.side * (self.entry - self.stop)
            if self.risk <= 0:                    # opened through the stop: no trade
                self.done = True
                return [TrackEvent("cancel", bar["bar_start"], self.entry, 0.0,
                                   f"Signal cancelled: Nifty opened at {self.entry:,.0f}, already past the stop.")]
            self.target = self.entry + self.side * self.rr * self.risk
            out.append(TrackEvent("entry", bar["bar_start"], self.entry, 0.0,
                                  f"▶️ Entry {self.entry:,.0f} (paper). Stop {self.stop:,.0f}, target {self.target:,.0f}."))
        self.bars.append(bar)
        o, h, l, c = (np.array([b[k] for b in self.bars], dtype=float) for k in ("open", "high", "low", "close"))
        r = resolve_path(self.side, self.entry, self.stop, self.target, o, h, l, c)
        end_min = pd.Timestamp(bar["bar_end"]).hour * 60 + pd.Timestamp(bar["bar_end"]).minute
        last = end_min >= hm_to_min(self.vertical) or (self.max_bars is not None and len(self.bars) >= self.max_bars)
        if r["reason"] in ("sl", "tp") or last:
            self.done = True
            self.result = r
            pts = self.side * (r["exit_px"] - self.entry)
            kind = {"sl": "stop", "tp": "target"}.get(r["reason"], "time_exit")
            msg = {"stop": f"🛑 Stop hit at {r['exit_px']:,.0f}: {pts:+,.0f} pts.",
                   "target": f"🎯 Target hit at {r['exit_px']:,.0f}: {pts:+,.0f} pts.",
                   "time_exit": f"⏰ Time exit at {r['exit_px']:,.0f}: {pts:+,.0f} pts."}[kind]
            out.append(TrackEvent(kind, bar["bar_start"], r["exit_px"], pts,
                                  msg + f" Best it got: {r['mfe']:+,.0f} pts, worst {-r['mae']:,.0f} pts."))
        return out
