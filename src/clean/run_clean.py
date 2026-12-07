"""Phase 1 orchestrator: raw -> data/processed (Snappy Parquet, schema-validated).

    .venv/Scripts/python -m src.clean.run_clean [--intervals 1h 15m 5m 1m]

Outputs
  processed/daily_prices.parquet           NSE stocks + indices + global, daily
  processed/intraday/interval=<i>.parquet  NSE intraday bars with session tags/flags
  processed/bhavcopy_eq/ (year=YYYY/)      equity bhavcopy, forward-adjusted, canonical symbols
  processed/fno_futures.parquet            futures with near/next/far buckets
  processed/fno_options_agg.parquet        CE/PE OI per underlying x expiry
  processed/fno_options_strikes/ (year=)   strike-level OI (|K/S-1| <= 25%, OI > 0)
  processed/calendar.parquet               NSE sessions (+ special-session flag)
  processed/corporate_actions.parquet      event table (manual / yahoo_split / bhav_gap)
  processed/corporate_action_audit.parquet raw Yahoo jumps vs market (diagnostic)
  processed/quality.json                   counts used by the EDA report
"""
from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from ..common.config import PATHS, pipeline_cfg
from ..common.io import validate, write_table
from . import nse, yahoo
from . import corporate_actions as ca

log = logging.getLogger("clean")


def main(intervals: list[str]) -> None:
    out = PATHS.processed
    q: dict = {}

    bhav = nse.load_bhavcopy()
    raw_daily = yahoo.load_daily()
    events = ca.build_events(raw_daily, bhav)
    write_table(events, out / "corporate_actions.parquet")
    daily = ca.build_stock_daily(raw_daily, bhav, events)
    bhav = nse.apply_adjustment(bhav, events)
    validate(bhav, "bhavcopy_eq", {"symbol": "O", "date": "M", "close": "f", "close_adj": "f",
                                   "deliv_pct": "f", "available_at": "M"}, key=["symbol", "date"])
    write_table(bhav, out / "bhavcopy_eq", partition_cols=["year"])
    sessions = pd.DatetimeIndex(sorted(bhav["date"].unique()))
    cal = pd.DataFrame({"date": sessions, "weekday": sessions.weekday})
    cal["special_session"] = cal["weekday"] >= 5
    cal["muhurat"] = cal["date"].isin(pd.to_datetime(pipeline_cfg()["session"].get("muhurat_dates", [])))
    write_table(cal, out / "calendar.parquet")
    q["bhavcopy"] = {"rows": len(bhav), "sessions": len(sessions), "symbols": int(bhav.symbol.nunique()),
                     "corporate_actions": int(bhav.flag_corporate_action.sum()),
                     "ca_events_by_source": events["source"].value_counts().to_dict(),
                     "deliv_missing_eq": int(bhav.flag_deliv_missing.sum()),
                     "special_sessions": [str(d.date()) for d in cal.loc[cal.special_session, "date"]]}

    audit = yahoo.audit_corporate_actions(raw_daily)
    validate(daily, "daily_prices", {"symbol": "O", "date": "M", "available_at": "M", "open": "f",
                                     "high": "f", "low": "f", "close": "f", "volume": "f"},
             key=["symbol", "date"])
    write_table(daily, out / "daily_prices.parquet")
    q["daily"] = {"rows": len(daily), "symbols": int(daily.symbol.nunique()),
                  "ohlc_bad": int(daily.flag_ohlc_bad.sum()),
                  "corporate_actions": int(daily.flag_corporate_action.sum()),
                  "yahoo_disagrees_vs_nse": int(daily.flag_yahoo_disagrees.sum())}

    write_table(audit, out / "corporate_action_audit.parquet")
    q["corporate_action_flags"] = len(audit)

    for itv in intervals:
        src = pipeline_cfg().get("intraday_source", {}).get(itv, "auto")
        if src == "auto":   # prefer the broker's multi-year history once it has been backfilled
            src = "smartapi" if any((PATHS.raw / "smartapi" / itv).glob("*.csv.gz")) else "yahoo"
        log.info("intraday %s source: %s", itv, src)
        bars = ca.adjust_intraday(yahoo.load_intraday(itv, source=src), daily, events)
        validate(bars, f"intraday_{itv}", {"symbol": "O", "bar_start": "M", "bar_end": "M",
                                          "available_at": "M", "close": "f", "volume": "f"},
                 key=["symbol", "bar_start"])
        write_table(bars, out / "intraday" / f"interval={itv}.parquet")
        q[f"intraday_{itv}"] = {
            "rows": len(bars), "session_tags": bars.session_tag.value_counts().to_dict(),
            "open_auction_zero_vol": int(bars.flag_open_auction.sum()),
            "close_anomaly": int(bars.flag_close_anomaly.sum()), "ohlc_bad": int(bars.flag_ohlc_bad.sum()),
            "source": src, "yahoo_backadjusted_bars": int(bars.flag_yahoo_backadjusted.sum()),
            "first": str(bars.bar_start.min()), "last": str(bars.bar_start.max())}

    fno = nse.load_fno()
    validate(fno["futures"], "fno_futures", {"underlying": "O", "date": "M", "XpryDt": "M",
                                             "OpnIntrst": "f", "ClsPric": "f"},
             key=["underlying", "date", "XpryDt", "FinInstrmTp"])
    write_table(fno["futures"], out / "fno_futures.parquet")
    write_table(fno["options_agg"], out / "fno_options_agg.parquet")
    q["fno"] = {"futures_rows": len(fno["futures"]), "options_agg_rows": len(fno["options_agg"]),
                "days": int(fno["futures"]["date"].nunique())}
    if "options_strikes" in fno:
        write_table(fno["options_strikes"], out / "fno_options_strikes", partition_cols=["year"])
        q["fno"]["strike_rows"] = len(fno["options_strikes"])
        q["fno"]["strike_days"] = int(fno["options_strikes"]["date"].nunique())

    (out / "quality.json").write_text(json.dumps(q, indent=2, default=str))
    log.info("phase 1 done: %s", json.dumps(q, default=str)[:400])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--intervals", nargs="+", default=["1h", "15m", "5m", "1m"])
    main(ap.parse_args().intervals)
