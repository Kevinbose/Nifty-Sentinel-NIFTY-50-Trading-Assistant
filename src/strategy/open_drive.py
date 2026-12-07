"""Opening drive: a strong one-way first half hour, confirmed by breadth, joined on the pullback-free
continuation.

At a bar inside the window (e.g. ending 09:45-10:00): move since the open >= min_move_atr in the
trade's direction, the bar closes in the top (bottom) part of its range, price is on the right side
of session VWAP, and at least `min_breadth` of the constituents are above (below) their own VWAP.
Stop: the day's opposite extreme so far, or `stop_atr` * ATR from the close if that is tighter.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, SideCandidates


class OpenDriveStrategy(BaseStrategy):
    def candidates(self, tb: pd.DataFrame, side: int) -> SideCandidates:
        c = self.cfg
        atr = tb["atr_d"]
        day_open = tb["close"] / np.exp(tb["ret_since_open"])
        move = side * (tb["close"] - day_open) / atr
        rng = (tb["high"] - tb["low"]).replace(0, np.nan)
        clv = (tb["close"] - tb["low"]) / rng
        strong_close = (clv >= c["min_clv"]) if side > 0 else (clv <= 1 - c["min_clv"])
        mask = (move >= c["min_move_atr"]) & strong_close & (side * (tb["close"] - tb["vwap"]) > 0)
        if "nx_above_vwap_pct" in tb and c.get("min_breadth") is not None:
            br = tb["nx_above_vwap_pct"] if side > 0 else 1 - tb["nx_above_vwap_pct"]
            mask &= br >= c["min_breadth"]
        g = tb.groupby(["symbol", "date"])
        extreme = g["low"].cummin() if side > 0 else g["high"].cummax()
        atr_stop = tb["close"] - side * c["stop_atr"] * atr
        stop = np.maximum(extreme, atr_stop) if side > 0 else np.minimum(extreme, atr_stop)
        return SideCandidates(mask=mask, stop=pd.Series(stop, index=tb.index), features={
            "ev_drive_atr": move,
            "ev_trigger_ext_atr": move,
        })
