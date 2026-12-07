"""Live feature engine: the SAME builders as training, fed incrementally.

Day lifecycle (IST)
  18:30-20:00  EOD refresh   download_free (bhavcopy, F&O, Yahoo daily/global) -> run_clean
  08:30-09:00  premarket     prepare_session(): Track A context + levels for today's session,
               (premarket.py) today's corporate-action factor, last ~25 sessions of history
                             bars (yesterday + day-before levels, ORB/ToD baselines)
  09:00-15:30  session       SmartAPI ticks -> BarAggregator(5m, 60m) -> LiveEngine.on_bars()
                             -> build_track_b() on (history + today) -> newest row per symbol
  15:30        close         bars persisted to data/live/<date>/ for tomorrow's history

Training/serving parity is guaranteed by construction: the engine calls
src.features.build.build_track_b and src.features.hourly.build, so any change to a feature is
picked up live with no second implementation; tests/test_live_parity.py checks bit-equality.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from ..features import build as fb
from ..features import hourly as g5

log = logging.getLogger("live")


@dataclass
class SessionContext:
    """Everything known before 09:15 of `session_date` (built by premarket.prepare_session)."""
    session_date: pd.Timestamp
    track_a: dict[str, pd.DataFrame]          # {"daily", "levels"} rows (any dates; filtered on use)
    history_bars: pd.DataFrame                # cleaned, adjusted intraday bars of previous sessions
    history_hourly: pd.DataFrame              # cleaned, adjusted 1h bars of previous sessions
    ca_cum: dict[str, float]                  # today's cumulative corporate-action factor per symbol
    kinds: dict[str, str] = field(default_factory=dict)   # symbol -> stock/index


class LiveEngine:
    def __init__(self, ctx: SessionContext):
        self.ctx = ctx
        self.today: dict[str, list[pd.DataFrame]] = {"intraday": [], "hourly": []}

    def _adjust(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Raw live bars -> the training scale: price / ca_cum, volume * ca_cum."""
        b = bars.copy()
        cum = b["symbol"].map(self.ctx.ca_cum).fillna(1.0)
        for c in ["open", "high", "low", "close"]:
            b[f"{c}_raw"] = b[c]
            b[c] = b[c] / cum
        b["volume_raw"] = b["volume"].astype(float)
        b["volume"] = b["volume_raw"] * cum
        b["ca_cum"] = cum
        b["kind"] = b["symbol"].map(self.ctx.kinds).fillna("stock")
        return b

    def on_bars(self, bars: pd.DataFrame, kind: str = "intraday") -> pd.DataFrame:
        """Add closed bars (training-schema frame from BarAggregator.to_frame) and return the
        newest feature row for every symbol that just got a bar."""
        if bars is None or bars.empty:
            return pd.DataFrame()
        self.today[kind].append(self._adjust(bars))
        if kind == "hourly":
            return pd.DataFrame()
        tb = self.features()
        self.last_tb = tb                     # today's rows so far (used by the signal scorer)
        latest = bars[["symbol", "bar_start"]]
        return tb.merge(latest, on=["symbol", "bar_start"], how="inner")

    def signals(self, scorer) -> pd.DataFrame:
        """Primary signals + meta-model decision for bars closed since the last call.
        `scorer` is src.model.inference.LiveScorer (holds the ModelBundle)."""
        tb = getattr(self, "last_tb", None)
        return scorer.on_features(tb) if tb is not None else pd.DataFrame()

    def features(self) -> pd.DataFrame:
        """Track B features for today's bars so far (history included only for baselines)."""
        intraday = pd.concat([self.ctx.history_bars, *self.today["intraday"]], ignore_index=True)
        hourly = pd.concat([self.ctx.history_hourly, *self.today["hourly"]], ignore_index=True)
        ta = {"daily": self.ctx.track_a["daily"], "levels": self.ctx.track_a["levels"],
              "hourly": g5.build(hourly)}
        tb = fb.build_track_b({"intraday_bars": intraday}, ta)
        return tb[tb["date"] == self.ctx.session_date].reset_index(drop=True)
