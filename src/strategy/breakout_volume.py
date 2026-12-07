"""Key-level / base breakout on a time-of-day volume spike, long and short.

A level is crossed when its signed ATR distance `i_d_<level>_atr` (close - level) / ATR changes
sign between the previous and the current closed bar - no level prices needed, so the rule is
exact on the adjusted scale. Levels come from the previous session (Group 7): PDH/PDL, 2-day and
5-day extremes, swing resistance/support ("base", only with >= min_swing_touches touches) and
Fibonacci retracements. When several levels break on one bar, the nearest (highest for longs)
one defines the stop.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, SideCandidates, day_shift


class BreakoutVolumeStrategy(BaseStrategy):
    def candidates(self, tb: pd.DataFrame, side: int) -> SideCandidates:
        c = self.cfg
        names = c["levels"]["long" if side > 0 else "short"]
        n = len(tb)
        best_d = np.full(n, np.inf)          # distance beyond the level, in ATR (>= 0)
        best_code = np.full(n, np.nan)
        for code, name in enumerate(names):
            col = f"i_d_{name}_atr"
            if col not in tb:
                continue
            d = side * tb[col]
            d_prev = day_shift(d, tb)
            cross = (d > 0) & (d_prev <= 0) & (d <= c["max_extension_atr"])
            if name.startswith("swing_"):
                touches = tb["ctx_swing_res_touches" if name == "swing_res" else "ctx_swing_sup_touches"]
                cross &= touches >= c["min_swing_touches"]
            dv = d.where(cross, np.inf).to_numpy()
            better = dv < best_d
            best_d[better] = dv[better]
            best_code[better] = code
        hit = np.isfinite(best_d)
        mask = pd.Series(hit, index=tb.index) & (tb["vol_tod_ratio"] >= c["min_vol_tod_ratio"])
        d = pd.Series(np.where(hit, best_d, np.nan), index=tb.index)
        level = tb["close"] - side * d * tb["atr_d"]
        stop = level - side * c["stop_buffer_atr"] * tb["atr_d"]
        return SideCandidates(mask=mask, stop=stop, features={
            "ev_trigger_ext_atr": d,
            "ev_level_code": pd.Series(best_code, index=tb.index),
        })
