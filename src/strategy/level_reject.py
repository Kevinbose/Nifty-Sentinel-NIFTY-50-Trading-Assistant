"""Rejection at a previous-session key level (pivot, CPR, R1/S1, Camarilla H3/L3, PDH/PDL).

Short: price approached the level from BELOW (previous bar closed under it), this bar's high
pierced it, and the bar closed back under it in the lower part of its range (a wick through).
Long is the mirror at support. Level prices are rebuilt from the ATR distances in Track B/N:
level = close - i_d_<level>_atr * ATR. When several levels qualify, the nearest one wins.
Stop: beyond the rejection bar's extreme plus a buffer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, SideCandidates, day_shift


class LevelRejectStrategy(BaseStrategy):
    def candidates(self, tb: pd.DataFrame, side: int) -> SideCandidates:
        c = self.cfg
        names = c["levels"]["long" if side > 0 else "short"]
        atr = tb["atr_d"]
        rng = (tb["high"] - tb["low"]).replace(0, np.nan)
        clv = (tb["close"] - tb["low"]) / rng
        n = len(tb)
        best = np.full(n, np.inf)
        code = np.full(n, np.nan)
        lvl_px = np.full(n, np.nan)
        for k, name in enumerate(names):
            col = f"i_d_{name}_atr"
            if col not in tb:
                continue
            level = tb["close"] - tb[col] * atr
            prev_close = day_shift(tb["close"], tb)
            if side > 0:      # support: low pierced, close back above, came from above
                hit = (tb["low"] <= level) & (tb["close"] > level) & (prev_close > level) & (clv >= c["min_clv"])
                dist = (tb["close"] - level) / atr
            else:             # resistance: high pierced, close back below, came from below
                hit = (tb["high"] >= level) & (tb["close"] < level) & (prev_close < level) & (clv <= 1 - c["min_clv"])
                dist = (level - tb["close"]) / atr
            hit &= dist <= c["max_close_dist_atr"]
            dv = dist.where(hit, np.inf).to_numpy()
            better = dv < best
            best[better], code[better], lvl_px[better] = dv[better], k, level.to_numpy()[better]
        mask = pd.Series(np.isfinite(best), index=tb.index)
        buf = c["stop_buffer_atr"] * atr
        stop = (tb["low"] - buf) if side > 0 else (tb["high"] + buf)
        return SideCandidates(mask=mask, stop=stop, features={
            "ev_trigger_ext_atr": pd.Series(np.where(np.isfinite(best), best, np.nan), index=tb.index),
            "ev_level_code": pd.Series(code, index=tb.index),
            "ev_wick_atr": ((tb["high"] - tb[["open", "close"]].max(axis=1)) if side < 0
                            else (tb[["open", "close"]].min(axis=1) - tb["low"])) / atr,
        })
