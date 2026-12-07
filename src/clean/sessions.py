"""Bar tagging shared by the offline cleaner (Yahoo / SmartAPI files) and the live bar
aggregator, so training and serving bars carry identical timestamps and flags.

Conventions (IST)
  bar_start   = bar open time (vendor stamp), bar_end = min(bar_start + interval, 15:30)
  available_at= bar_end (a bar is usable only once it has closed)
  session_tag = regular 09:15-15:30 | pre_open 09:00-09:15 | post_close
  flag_open_auction  = the 09:15 bar (its volume is vendor-dependent: Yahoo reports 0, live
                       feeds include the call-auction print) -> excluded from volume stats
  flag_close_anomaly = bars from 15:15 for sub-hourly intervals (Yahoo stamps the closing
                       session volume there) -> not `usable`; same rule live for parity
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.config import pipeline_cfg
from ..common.market import IST, at_time, hhmm


def ohlc_flags(df: pd.DataFrame) -> pd.DataFrame:
    df["flag_ohlc_bad"] = (df["high"] < df[["open", "close"]].max(axis=1) - 1e-9) | (
        df["low"] > df[["open", "close"]].min(axis=1) + 1e-9) | df["close"].isna()
    df["flag_zero_volume"] = df["volume"].fillna(0) <= 0
    return df


def tag_bars(df: pd.DataFrame, interval_min: int) -> pd.DataFrame:
    """df needs bar_start (tz-aware), open/high/low/close/volume. Adds the shared columns."""
    s = pipeline_cfg()["session"]
    pre, op, cl = hhmm(s["pre_open_start"]), hhmm(s["open"]), hhmm(s["close"])
    anomaly_from = hhmm(s["close_anomaly_from"])
    df = df.copy()
    df["bar_start"] = pd.to_datetime(df["bar_start"]).dt.tz_convert(IST)
    df["date"] = df["bar_start"].dt.tz_localize(None).dt.normalize()
    t = df["bar_start"].dt.time
    df["session_tag"] = np.select(
        [(t >= op) & (t < cl), (t >= pre) & (t < op)], ["regular", "pre_open"], default="post_close")
    close_ts = at_time(df["date"], s["close"])
    end = df["bar_start"] + pd.Timedelta(minutes=interval_min)
    df["bar_end"] = end.where(end <= close_ts, close_ts)
    df["available_at"] = df["bar_end"]
    df = ohlc_flags(df)
    df["flag_open_auction"] = t == op
    df["flag_close_anomaly"] = (t >= anomaly_from) & (interval_min < 60)
    df["usable"] = (df["session_tag"] == "regular") & ~df["flag_ohlc_bad"] & ~df["flag_close_anomaly"]
    return df
