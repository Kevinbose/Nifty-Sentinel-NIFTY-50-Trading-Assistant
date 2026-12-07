"""Opening-range breakout (ORB-15 / ORB-30), long and short.

Trigger: first bar (inside the entry window) that CLOSES beyond the opening range. The range
columns `orb{m}_high/low` are NaN until the opening window has fully closed, so a breakout can
never be signalled from an incomplete range.
Stop: opposite side of the range | range midpoint | k * ATR, then capped in ATR multiples.
"""
from __future__ import annotations

import pandas as pd

from .base import BaseStrategy, SideCandidates


class ORBStrategy(BaseStrategy):
    def candidates(self, tb: pd.DataFrame, side: int) -> SideCandidates:
        m = int(self.cfg["minutes"])
        f, st = self.cfg.get("filters", {}), self.cfg["stop"]
        hi, lo, mid = tb[f"orb{m}_high"], tb[f"orb{m}_low"], tb[f"orb{m}_mid"]
        width = tb[f"orb{m}_width_atr"]
        atr = tb["atr_d"]
        if side > 0:
            mask = tb["close"] > hi
            if f.get("vwap_align"):
                mask &= tb["close"] > tb["vwap"]
            ext = (tb["close"] - hi) / atr
        else:
            mask = tb["close"] < lo
            if f.get("vwap_align"):
                mask &= tb["close"] < tb["vwap"]
            ext = (lo - tb["close"]) / atr
        if f.get("max_width_atr") is not None:
            mask &= width <= f["max_width_atr"]
        if f.get("min_rel_volume") is not None:
            mask &= tb[f"orb{m}_rel_volume"] >= f["min_rel_volume"]
        buf = st.get("buffer_atr", 0.0) * atr
        mode = st["mode"]
        if mode == "opposite":
            stop = (lo - buf) if side > 0 else (hi + buf)
        elif mode == "mid":
            stop = (mid - buf) if side > 0 else (mid + buf)
        elif mode == "atr":
            stop = tb["close"] - side * st["atr_mult"] * atr
        else:
            raise ValueError(f"unknown ORB stop mode {mode}")
        return SideCandidates(mask=mask, stop=stop, features={
            "ev_trigger_ext_atr": ext,
            "ev_orb_width_atr": width,
        })
