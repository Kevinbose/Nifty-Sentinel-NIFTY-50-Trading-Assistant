"""Primary-strategy interface shared by every rule set.

A strategy reads Track B rows (one row per closed bar, features known at `available_at`) and
emits candidate trades. It never looks at a bar after the signal bar, so the same call works
offline on years of history and live on "today's rows so far" (LiveEngine.features()).

Signal schema (one row per candidate):
    symbol, date, bar_start, signal_time (= available_at of the signal bar), strategy_id,
    side (+1 long / -1 short), ref_entry_price (signal-bar close, reference only; the fill is
    the NEXT bar's open), stop_price, target_price (indicative, from ref price), stop_dist_atr,
    atr_d, ca_cum, plus `ev_*` event features for the meta-model.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd

SIDES = {"long": 1, "short": -1}
SIGNAL_COLUMNS = ["symbol", "date", "bar_start", "signal_time", "strategy_id", "side",
                  "ref_entry_price", "stop_price", "target_price", "stop_dist_atr", "atr_d", "ca_cum"]


@dataclass
class SideCandidates:
    """Per-side output of a strategy: which bars trigger and where the structural stop sits."""
    mask: pd.Series                 # bool, aligned to the Track B frame
    stop: pd.Series                 # structural stop price (adjusted scale)
    features: dict[str, pd.Series]  # extra ev_* columns


def minutes_of_day(ts: pd.Series) -> pd.Series:
    return ts.dt.hour * 60 + ts.dt.minute


def hm_to_min(hm: str) -> int:
    h, m = hm.split(":")
    return int(h) * 60 + int(m)


class BaseStrategy(ABC):
    """Subclasses implement `candidates`; `generate` applies the shared rules: entry window,
    usable bars only, ATR-capped stops, max signals per (symbol, date, strategy, side) and a
    cool-down between them."""

    def __init__(self, strategy_id: str, cfg: dict, stops_cfg: dict, rr: float):
        self.id = strategy_id
        self.cfg = cfg
        self.stops = stops_cfg
        self.rr = rr

    @abstractmethod
    def candidates(self, tb: pd.DataFrame, side: int) -> SideCandidates: ...

    def required_columns(self) -> list[str]:
        return []

    def generate(self, tb: pd.DataFrame) -> pd.DataFrame:
        if tb.empty:
            return pd.DataFrame(columns=SIGNAL_COLUMNS)
        tb = tb.sort_values(["symbol", "bar_start"]).reset_index(drop=True)
        lo, hi = (hm_to_min(x) for x in self.cfg["entry_window"])
        t_end = minutes_of_day(tb["bar_end"])
        base_ok = tb["usable"].astype(bool) & (t_end > lo) & (t_end <= hi) & (tb["atr_d"] > 0)
        out = []
        for side_name in self.cfg.get("sides", ["long", "short"]):
            side = SIDES[side_name]
            c = self.candidates(tb, side)
            m = (c.mask.fillna(False).astype(bool) & base_ok)
            idx = self._limit_per_day(tb, m)
            if len(idx) == 0:
                continue
            s = tb.loc[idx]
            stop, capped = self._cap_stop(s["close"], c.stop.loc[idx], s["atr_d"], side)
            dist = side * (s["close"] - stop)
            f = pd.DataFrame({
                "symbol": s["symbol"].values, "date": s["date"].values,
                "bar_start": s["bar_start"].reset_index(drop=True),          # keep tz (IST)
                "signal_time": s["available_at"].reset_index(drop=True),
                "strategy_id": self.id, "side": side,
                "ref_entry_price": s["close"].values, "stop_price": stop.values,
                "target_price": (s["close"] + side * self.rr * dist).values,
                "stop_dist_atr": (dist / s["atr_d"]).values, "atr_d": s["atr_d"].values,
                "ca_cum": s["ca_cum"].values if "ca_cum" in s else 1.0,
                "ev_stop_dist_atr": (dist / s["atr_d"]).values, "ev_stop_capped": capped.values,
            })
            for k, v in c.features.items():
                f[k] = v.loc[idx].values
            out.append(f)
        if not out:
            return pd.DataFrame(columns=SIGNAL_COLUMNS)
        return pd.concat(out, ignore_index=True)

    # ------------------------------------------------------------------ shared rules
    def _cap_stop(self, ref: pd.Series, stop: pd.Series, atr: pd.Series, side: int):
        """Keep stop distance inside [min_atr, max_atr] * ATR. capped: -1 tightened, +1 widened."""
        dist = side * (ref - stop)
        lo, hi = self.stops["min_atr"] * atr, self.stops["max_atr"] * atr
        bad = ~np.isfinite(dist) | (dist < lo)
        wide = dist > hi
        new = dist.where(~bad, lo).where(~wide, hi)
        capped = pd.Series(np.select([wide, bad], [-1, 1], 0), index=ref.index)
        return ref - side * new, capped

    def _limit_per_day(self, tb: pd.DataFrame, mask: pd.Series) -> np.ndarray:
        """First `max_per_day` triggers per symbol-day, at least `cooldown_bars` bars apart.
        Depends only on earlier bars of the same day -> identical offline and live."""
        n_max = int(self.cfg.get("max_per_day", 1))
        cool = int(self.cfg.get("cooldown_bars", 0))
        hit = tb.index[mask.values]
        if len(hit) == 0:
            return hit.to_numpy()
        if n_max == 1:
            sub = tb.loc[hit, ["symbol", "date"]]
            return sub.groupby(["symbol", "date"], sort=False).head(1).index.to_numpy()
        pos = tb.groupby(["symbol", "date"]).cumcount()
        keep = []
        for _, g in tb.loc[hit, ["symbol", "date"]].groupby(["symbol", "date"], sort=False):
            last, n = None, 0
            for i in g.index:
                if n >= n_max:
                    break
                if last is None or pos[i] - pos[last] >= cool:
                    keep.append(i)
                    last, n = i, n + 1
        return np.array(keep, dtype=int)


def day_shift(s: pd.Series, tb: pd.DataFrame, n: int = 1) -> pd.Series:
    """Previous bar's value within the same symbol-day (NaN on the first bar)."""
    return s.groupby([tb["symbol"], tb["date"]]).shift(n)


def day_rolling(s: pd.Series, tb: pd.DataFrame, window: int, fn: str) -> pd.Series:
    """Trailing rolling stat within the same symbol-day (current bar included)."""
    r = getattr(s.groupby([tb["symbol"], tb["date"]]).rolling(window, min_periods=1), fn)()
    return r.reset_index(level=[0, 1], drop=True).reindex(s.index)
