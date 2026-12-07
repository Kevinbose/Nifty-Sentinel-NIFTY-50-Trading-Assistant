"""Clocks: RealClock for live runs, ReplayClock to drive a past day at full speed."""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from .calendar import IST


class RealClock:
    def __call__(self) -> datetime:
        return pd.Timestamp.now(tz=IST).to_pydatetime()

    def set(self, t: datetime) -> None:          # no-op: real time moves by itself
        pass


class ReplayClock:
    def __init__(self, start: datetime):
        self.t = pd.Timestamp(start).tz_convert(IST).to_pydatetime() if pd.Timestamp(start).tzinfo \
            else pd.Timestamp(start).tz_localize(IST).to_pydatetime()

    def __call__(self) -> datetime:
        return self.t

    def set(self, t: datetime) -> None:
        t = pd.Timestamp(t)
        self.t = (t.tz_convert(IST) if t.tzinfo else t.tz_localize(IST)).to_pydatetime()
