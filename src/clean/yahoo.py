"""Clean Yahoo bars: IST timestamps, session tagging, bar-time conventions, quality flags.

Bar convention (verified on the raw files): Yahoo stamps intraday bars at their OPEN time
(first bar 09:15, hourly bars 09:15, 10:15, ... 15:15). We therefore store
`bar_start`, `bar_end = min(bar_start + interval, session close)` and
`available_at = bar_end`: a bar's OHLCV is only known once it has closed. Every downstream
merge_asof keys on `available_at`, never on `bar_start`.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .sessions import ohlc_flags, tag_bars
from ..common.config import PATHS, pipeline_cfg
from ..common.market import IST, at_time, canonical, hhmm

log = logging.getLogger(__name__)

INTERVAL_MIN = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60}
PRICE_COLS = ["open", "high", "low", "close", "adj_close", "volume", "dividends", "splits"]


def _kind(name: str) -> str:
    cfg = pipeline_cfg()
    if name in cfg["global_series"]:
        return "global"
    if name in cfg["indian_indices"]:
        return "index"
    return "stock"


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close",
                            "Adj Close": "adj_close", "Volume": "volume", "Dividends": "dividends",
                            "Stock Splits": "splits"})
    for c in PRICE_COLS:
        if c not in df:
            df[c] = np.nan if c not in ("dividends", "splits") else 0.0
    return df


def load_daily(names: list[str] | None = None) -> pd.DataFrame:
    """Daily bars for NSE stocks/indices and global series, one long table.

    NSE rows: `date` = trading date, available_at = date 15:30 IST.
    Global rows: available_at = date <exchange close> in the exchange tz, converted to IST.
    """
    cfg = pipeline_cfg()
    frames = []
    for path in sorted((PATHS.raw / "yahoo" / "1d").glob("*.csv.gz")):
        name = path.name.removesuffix(".csv.gz")
        if names and name not in names:
            continue
        df = _read(path)
        local = df["datetime"].str.slice(0, 10)  # bar date in the exchange's own calendar
        df["date"] = pd.to_datetime(local)
        kind = _kind(name)
        if kind == "global":
            g = cfg["global_series"][name]
            df["available_at"] = at_time(df["date"], g["close"], tz=g["tz"])
        else:
            df["available_at"] = at_time(df["date"], cfg["availability"]["yahoo_daily_nse"])
        df["symbol"], df["kind"] = name, kind
        frames.append(df.drop(columns=["datetime"]))
    out = pd.concat(frames, ignore_index=True)
    out["symbol"] = canonical(out["symbol"])
    out = out.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last")
    # Yahoo sometimes emits a placeholder row for today with NaN OHLC: drop it.
    out = out.dropna(subset=["open", "high", "low", "close"], how="all")
    out = ohlc_flags(out)
    return out.reset_index(drop=True)


def load_intraday(interval: str, source: str = "yahoo") -> pd.DataFrame:
    """Intraday bars for NSE stocks/indices with IST session tagging and quality flags.

    `source` = folder under data/raw holding <SYMBOL>.csv.gz files in the vendor-neutral raw
    schema (datetime = bar OPEN time with tz offset, Open, High, Low, Close, Volume). Yahoo
    files and SmartAPI backfills (src/live/smartapi_feed.backfill) share it, so a 3-5 year
    5m drop only needs `intraday.source` changed in configs/features.yaml."""
    frames = []
    for path in sorted((PATHS.raw / source / interval).glob("*.csv.gz")):
        name = path.name.removesuffix(".csv.gz")
        if _kind(name) == "global":
            continue
        df = _read(path)
        df["symbol"], df["kind"] = name, _kind(name)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["bar_start"] = pd.to_datetime(df.pop("datetime"), utc=True).dt.tz_convert(IST)
    df["symbol"] = canonical(df["symbol"])
    df = df.sort_values(["symbol", "bar_start"]).drop_duplicates(["symbol", "bar_start"], keep="last")
    df = tag_bars(df, INTERVAL_MIN[interval])
    df["interval"] = interval
    return df.drop(columns=["dividends", "splits", "adj_close"]).reset_index(drop=True)


def audit_corporate_actions(daily: pd.DataFrame) -> pd.DataFrame:
    """Flag stock overnight/close-close jumps > threshold not matched by the benchmark."""
    cfg = pipeline_cfg()
    ca = cfg["corporate_actions"]
    bench = cfg["benchmark"]
    st = daily[daily["kind"] == "stock"].sort_values(["symbol", "date"]).copy()
    st["ret_cc"] = st.groupby("symbol")["close"].pct_change()
    st["ret_gap"] = st["open"] / st.groupby("symbol")["close"].shift() - 1
    b = daily[daily["symbol"] == bench].set_index("date")["close"].pct_change()
    st["bench_ret"] = st["date"].map(b)
    jump = (st["ret_cc"].abs() > ca["jump_threshold"]) | (st["ret_gap"].abs() > ca["jump_threshold"])
    calm = st["bench_ret"].abs().fillna(0) < ca["market_move_threshold"]
    out = st.loc[jump & calm, ["symbol", "date", "ret_cc", "ret_gap", "bench_ret", "splits", "dividends"]]
    out["explained_by_yahoo_split"] = out["splits"].fillna(0) > 0
    return out.reset_index(drop=True)
