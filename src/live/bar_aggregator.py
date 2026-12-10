"""Tick -> bar aggregation for the live feed (no network code here; fully testable offline).

Input ticks: (symbol, exchange timestamp in epoch ms, last traded price, cumulative day volume)
  - SmartAPI WebSocket 2.0 Quote mode (mode 2) carries exactly these fields; prices arrive in
    paise and are divided by 100 by the adapter.
  - Volume per bar = cumulative volume at the last tick of the bar minus cumulative volume at
    the last tick before the bar. Dropped ticks therefore never lose volume.
Output bars use the SAME conventions/flags as training bars (src/clean/sessions.tag_bars):
  bar_start = floor to the interval grid anchored at 09:15 IST, bar_end/available_at = close.
A bar is emitted when a tick with ts >= bar_end arrives, or when `flush(now)` is called with
now >= bar_end + grace (quiet symbols, end of session).
Ticks stamped before 09:15 (pre-open call auction) only set the volume baseline.
A tick stamped inside a bar that is already closed (it arrived late) or older than the open bar
is ignored: it must not reopen and re-emit that bar (10 Dec 2026: the 13:50 bar came out twice).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from ..clean.sessions import tag_bars
from ..common.config import pipeline_cfg
from ..common.market import IST


@dataclass
class _Open:
    start: pd.Timestamp
    o: float
    h: float
    l: float
    c: float
    cum_at_start: float
    cum_last: float


@dataclass
class BarAggregator:
    interval_min: int
    grace_s: float = 2.0
    _open: dict[str, _Open] = field(default_factory=dict)
    _cum: dict[str, tuple[pd.Timestamp, float]] = field(default_factory=dict)  # (day, last cum volume)
    _last_close: dict[str, float] = field(default_factory=dict)
    _last_start: dict[str, pd.Timestamp] = field(default_factory=dict)   # start of the last bar emitted
    late_ticks: int = 0                                                   # ticks dropped as late (health)

    def __post_init__(self) -> None:
        s = pipeline_cfg()["session"]
        self._open_hm, self._close_hm = s["open"], s["close"]
        self._step = pd.Timedelta(minutes=self.interval_min)

    # ------------------------------------------------------------------ grid
    def _session(self, ts: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
        d = ts.tz_convert(IST).normalize()
        return (d + pd.Timedelta(self._open_hm + ":00"), d + pd.Timedelta(self._close_hm + ":00"))

    def _bar_start(self, ts: pd.Timestamp) -> pd.Timestamp | None:
        op, cl = self._session(ts)
        if ts < op or ts >= cl:
            return None
        return op + ((ts - op) // self._step) * self._step

    def _bar_end(self, start: pd.Timestamp) -> pd.Timestamp:
        return min(start + self._step, self._session(start)[1])

    # ------------------------------------------------------------------ api
    def on_tick(self, symbol: str, ts_ms: int, ltp: float, cum_volume: float) -> list[dict]:
        ts = pd.Timestamp(ts_ms, unit="ms", tz="UTC").tz_convert(IST)
        out = self.flush(ts, only=symbol, grace_s=0.0)
        start = self._bar_start(ts)
        day = ts.normalize()
        if start is None:                       # pre-open / post-close: baseline only
            self._cum[symbol] = (day, cum_volume)
            return out
        ob = self._open.get(symbol)
        last = self._last_start.get(symbol)
        if (ob is not None and start < ob.start) or (ob is None and last is not None and start <= last):
            self.late_ticks += 1                # late / out-of-order tick for a bar already passed
            return out
        if ob is None:
            prev = self._cum.get(symbol)
            if prev is not None and prev[0] == day:
                base = prev[1]
            elif start == self._session(ts)[0]:
                base = 0.0                      # first bar of the day, no pre-open tick seen
            else:
                base = cum_volume               # joined mid-session: this bar's volume is partial
            self._open[symbol] = _Open(start, ltp, ltp, ltp, ltp, base, cum_volume)
        else:
            ob.h, ob.l, ob.c, ob.cum_last = max(ob.h, ltp), min(ob.l, ltp), ltp, cum_volume
        self._cum[symbol] = (day, cum_volume)
        return out

    def flush(self, now: pd.Timestamp, only: str | None = None, grace_s: float | None = None) -> list[dict]:
        """Close every open bar whose end (+grace) is <= now."""
        g = pd.Timedelta(seconds=self.grace_s if grace_s is None else grace_s)
        out = []
        for sym in [only] if only else list(self._open):
            ob = self._open.get(sym)
            if ob is None or now < self._bar_end(ob.start) + g:
                continue
            out.append({"symbol": sym, "bar_start": ob.start, "open": ob.o, "high": ob.h, "low": ob.l,
                        "close": ob.c, "volume": max(0.0, ob.cum_last - ob.cum_at_start)})
            self._last_close[sym] = ob.c
            self._last_start[sym] = ob.start
            del self._open[sym]
        return out

    def to_frame(self, bars: list[dict]) -> pd.DataFrame:
        """Emitted bars -> training-schema frame (same flags as the offline cleaner)."""
        if not bars:
            return pd.DataFrame()
        df = pd.DataFrame(bars)
        return tag_bars(df, self.interval_min)
