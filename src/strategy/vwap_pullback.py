"""VWAP trend pullback, long and short.

Long (short mirrored):
  trend     session VWAP rising (vwap_slope > min) and >= trend_min_bars of the previous
            trend_bars bars closed above VWAP
  pullback  this bar's low came within touch_tol_atr * ATR of VWAP (or pierced it)
  confirm   bar closes back above VWAP, as an up-candle in the top of its range (clv), on at
            least average same-slot volume (vol_tod_ratio)
  stop      lowest low of the last swing_bars bars minus a buffer (the pullback swing low)
"""
from __future__ import annotations

import pandas as pd

from .base import BaseStrategy, SideCandidates, day_rolling, day_shift


class VWAPPullbackStrategy(BaseStrategy):
    def candidates(self, tb: pd.DataFrame, side: int) -> SideCandidates:
        c = self.cfg
        atr, vwap, close = tb["atr_d"], tb["vwap"], tb["close"]
        above = (side * (close - vwap) > 0).astype(float)
        prev_on_side = day_rolling(day_shift(above, tb), tb, c["trend_bars"], "sum")
        trend = (side * tb["vwap_slope"] > c["min_vwap_slope"]) & (prev_on_side >= c["trend_min_bars"])
        if side > 0:
            touch = tb["low"] <= vwap + c["touch_tol_atr"] * atr
            candle = (close > tb["open"]) & (tb["clv"] >= c["min_clv"])
            swing = day_rolling(tb["low"], tb, c["swing_bars"], "min")
        else:
            touch = tb["high"] >= vwap - c["touch_tol_atr"] * atr
            candle = (close < tb["open"]) & (tb["clv"] <= 1 - c["min_clv"])
            swing = day_rolling(tb["high"], tb, c["swing_bars"], "max")
        mask = trend & touch & candle & (side * (close - vwap) > 0) & (tb["vol_tod_ratio"] >= c["min_vol_tod_ratio"])
        if c.get("daily_trend_gate"):
            mask &= side * tb["ctx_dist_ema50"] > 0
        stop = swing - side * c["stop_buffer_atr"] * atr
        return SideCandidates(mask=mask, stop=stop, features={
            "ev_trigger_ext_atr": side * (close - vwap) / atr,
            "ev_pullback_depth_atr": (side * ((tb["low"] if side > 0 else tb["high"]) - vwap)) / atr,
            "ev_trend_bars": prev_on_side,
        })
