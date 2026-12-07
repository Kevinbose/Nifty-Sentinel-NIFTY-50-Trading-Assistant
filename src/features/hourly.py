"""Group 5: 1-hour multi-timeframe context (Dec-2023+). Keyed (symbol, available_at=bar_end)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.config import features_cfg
from ._util import g_roll_exact, efficiency_ratio, g_shift, g_wilder, rsi, true_range


def build(bars: pd.DataFrame) -> pd.DataFrame:
    cfg = features_cfg()["hourly"]
    b = bars[bars["session_tag"] == "regular"].sort_values(["symbol", "bar_start"]).reset_index(drop=True)
    by = b["symbol"]
    out = b[["symbol", "date", "bar_start", "bar_end", "available_at"]].copy()
    lc = np.log(b["close"])
    for k in (1, 3, 7):
        out[f"h_ret_{k}"] = lc - g_shift(lc, by, k)
    out["h_rsi14"] = rsi(b["close"], by, cfg["rsi_window"])
    tr = true_range(b["high"], b["low"], g_shift(b["close"], by))
    out["h_atr_pct"] = g_wilder(tr, by, cfg["atr_window"]) / b["close"]
    out["h_er7"] = efficiency_ratio(b["close"], by, cfg["efficiency_ratio_bars"])
    # time-of-day volume z: 10:15 bar vs prior N sessions' 10:15 bars only (shift(1))
    tod = b["bar_start"].dt.strftime("%H:%M")
    vol = b["volume"].where(~b["flag_open_auction"])
    key = [by, tod]
    n = cfg["tod_volume_lookback_days"]
    prev = vol.groupby(key).shift(1)
    m = g_roll_exact(prev, key, n, "mean", min_periods=10)
    sd = g_roll_exact(prev, key, n, "std", min_periods=10)
    out["h_tod_volume_z"] = (vol - m) / sd.replace(0, np.nan)
    return out
