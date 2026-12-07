"""Opening-gap rules on the index: gap-and-go (with the gap) or gap-fill (fade it).

gap_atr = (today's open - previous close) / ATR, rebuilt from Track B/N columns:
day open = close / exp(ret_since_open), previous close = close - gap_from_prev_close_atr * ATR.
go   : |gap| >= min_gap_atr and, at a bar inside the window, price holds beyond the day's open
       in the gap's direction (and above/below session VWAP). Stop = day's low/high so far.
fade : |gap| >= min_gap_atr and price has moved back through the day's open against the gap.
       Stop = day's high/low so far (the gap extreme). Natural target = previous close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, SideCandidates


class GapStrategy(BaseStrategy):
    def candidates(self, tb: pd.DataFrame, side: int) -> SideCandidates:
        c = self.cfg
        atr = tb["atr_d"]
        day_open = tb["close"] / np.exp(tb["ret_since_open"])
        prev_close = tb["close"] - tb["gap_from_prev_close_atr"] * atr
        gap = (day_open - prev_close) / atr
        g = tb.groupby(["symbol", "date"])
        day_hi, day_lo = g["high"].cummax(), g["low"].cummin()
        big = gap.abs() >= c["min_gap_atr"]
        if c["mode"] == "go":
            want = np.sign(gap) == side
            beyond = (side * (tb["close"] - day_open) > 0) & (side * (tb["close"] - tb["vwap"]) > 0)
            mask = big & want & beyond
            stop = day_lo if side > 0 else day_hi
        elif c["mode"] == "fade":
            want = np.sign(gap) == -side
            back = side * (tb["close"] - day_open) > 0          # crossed back through the open
            mask = big & want & back
            if c.get("max_gap_atr") is not None:
                mask &= gap.abs() <= c["max_gap_atr"]
            stop = day_lo if side > 0 else day_hi
        else:
            raise ValueError(f"unknown gap mode {c['mode']}")
        return SideCandidates(mask=mask, stop=stop, features={
            "ev_gap_atr": gap * side,
            "ev_trigger_ext_atr": side * (tb["close"] - day_open) / atr,
        })
