"""Clean NSE equity bhavcopy and F&O bhavcopy.

Equity bhavcopy
  * series filter (EQ/BE for breadth; EQ for stock features), canonical symbols (renames).
  * Corporate actions: NOT inferable from PREV_CLOSE (NSE leaves it unadjusted in this file);
    the shared event table from corporate_actions.py is applied by `apply_adjustment`
    (forward adjustment: no future information, bit-exact point-in-time safe).
  * Delivery %: '-' / missing on T2T or illiquid days -> NaN + flag (never forward-filled).

F&O bhavcopy (UDiFF, Jul-2024+)
  * Futures: expiry bucket per (date, underlying): near / next / far.
  * Options: CE/PE OI per expiry (all strikes) + strike-level table for OI walls.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..common.config import PATHS, pipeline_cfg
from ..common.market import IST, at_time, canonical
from .corporate_actions import attach_cum

log = logging.getLogger(__name__)

BHAV_COLS = ["SYMBOL", "SERIES", "DATE1", "PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE",
             "CLOSE_PRICE", "AVG_PRICE", "TTL_TRD_QNTY", "TURNOVER_LACS", "NO_OF_TRADES",
             "DELIV_QTY", "DELIV_PER"]


def _concat(files: list[Path], usecols: list[str] | None = None) -> pd.DataFrame:
    frames = [pd.read_csv(f, usecols=usecols) for f in files]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=usecols or [])


def load_bhavcopy() -> pd.DataFrame:
    cfg = pipeline_cfg()
    files = sorted((PATHS.raw / "nse_bhavcopy").glob("*/*.csv.gz"))
    df = _concat(files, BHAV_COLS)
    for c in ["SYMBOL", "SERIES", "DATE1"]:
        df[c] = df[c].astype(str).str.strip()
    df = df[df["SERIES"].isin(cfg["bhavcopy"]["series_for_breadth"])].copy()
    df["date"] = pd.to_datetime(df["DATE1"], format="%d-%b-%Y")
    df["raw_symbol"] = df["SYMBOL"]
    df["symbol"] = canonical(df["SYMBOL"])
    for c in ["DELIV_QTY", "DELIV_PER"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.rename(columns={"SERIES": "series", "PREV_CLOSE": "prev_close", "OPEN_PRICE": "open",
                            "HIGH_PRICE": "high", "LOW_PRICE": "low", "CLOSE_PRICE": "close",
                            "AVG_PRICE": "vwap", "TTL_TRD_QNTY": "volume", "TURNOVER_LACS": "turnover_lacs",
                            "NO_OF_TRADES": "trades", "DELIV_QTY": "deliv_qty", "DELIV_PER": "deliv_pct"})
    # one row per (symbol, date): prefer EQ over BE if both exist after a series switch
    df["_pri"] = (df["series"] != "EQ").astype(int)
    df = (df.sort_values(["symbol", "date", "_pri"]).drop_duplicates(["symbol", "date"])
            .drop(columns=["_pri", "SYMBOL", "DATE1"]))
    df["flag_deliv_missing"] = df["deliv_pct"].isna() & (df["series"] == "EQ")
    df["available_at"] = at_time(df["date"], cfg["availability"]["bhavcopy"])
    df["year"] = df["date"].dt.year
    return df.reset_index(drop=True)


def apply_adjustment(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Forward-adjust bhavcopy with the shared event table (see corporate_actions.py).

    Raw exchange columns are kept; *_adj columns are price / ca_cum, quantities * ca_cum."""
    df = attach_cum(df, events)
    for c in ["open", "high", "low", "close", "vwap"]:
        df[f"{c}_adj"] = df[c] / df["ca_cum"]
    for c in ["volume", "deliv_qty"]:
        df[f"{c}_adj"] = df[c].astype(float) * df["ca_cum"]
    df["ret_1d"] = np.log(df["close_adj"] / df.groupby("symbol")["close_adj"].shift())
    return df


# ----------------------------------------------------------------- F&O
def _expiry_bucket(df: pd.DataFrame, by: list[str]) -> pd.Series:
    """Rank distinct live expiries per group: 1=near, 2=next, 3=far (4+ = far as well)."""
    exp = df[by + ["XpryDt"]].drop_duplicates()
    exp = exp[exp["XpryDt"] >= exp["TradDt"]]
    exp["exp_rank"] = exp.groupby(by)["XpryDt"].rank(method="dense").astype(int)
    return df.merge(exp, on=by + ["XpryDt"], how="left")["exp_rank"].values


def load_fno() -> dict[str, pd.DataFrame]:
    cfg = pipeline_cfg()
    base = PATHS.raw / "nse_fo"
    out: dict[str, pd.DataFrame] = {}

    fut = _concat(sorted((base / "futures").glob("*.csv.gz")),
                  ["TradDt", "FinInstrmTp", "TckrSymb", "XpryDt", "OpnPric", "HghPric", "LwPric", "ClsPric",
                   "PrvsClsgPric", "UndrlygPric", "SttlmPric", "OpnIntrst", "ChngInOpnIntrst",
                   "TtlTradgVol", "TtlTrfVal", "NewBrdLotQty"])
    for c in ["TradDt", "XpryDt"]:
        fut[c] = pd.to_datetime(fut[c])
    fut["TckrSymb"] = canonical(fut["TckrSymb"])
    fut["exp_rank"] = _expiry_bucket(fut, ["TradDt", "TckrSymb"])
    fut["bucket"] = np.select([fut["exp_rank"] == 1, fut["exp_rank"] == 2], ["near", "next"], "far")
    fut["dte"] = (fut["XpryDt"] - fut["TradDt"]).dt.days
    fut["available_at"] = at_time(fut["TradDt"], cfg["availability"]["fno_bhavcopy"])
    out["futures"] = fut.rename(columns={"TradDt": "date", "TckrSymb": "underlying"})

    agg = _concat(sorted((base / "options_oi").glob("*.csv.gz")))
    for c in ["TradDt", "XpryDt"]:
        agg[c] = pd.to_datetime(agg[c])
    agg["TckrSymb"] = canonical(agg["TckrSymb"])
    agg["exp_rank"] = _expiry_bucket(agg, ["TradDt", "TckrSymb"])
    agg["available_at"] = at_time(agg["TradDt"], cfg["availability"]["fno_bhavcopy"])
    out["options_agg"] = agg.rename(columns={"TradDt": "date", "TckrSymb": "underlying"})

    stk_files = sorted((base / "options_strikes").glob("*.csv.gz"))
    if stk_files:
        stk = _concat(stk_files)
        for c in ["TradDt", "XpryDt"]:
            stk[c] = pd.to_datetime(stk[c])
        stk["TckrSymb"] = canonical(stk["TckrSymb"])
        stk["exp_rank"] = _expiry_bucket(stk, ["TradDt", "TckrSymb"])
        stk["dte"] = (stk["XpryDt"] - stk["TradDt"]).dt.days
        stk["available_at"] = at_time(stk["TradDt"], cfg["availability"]["fno_bhavcopy"])
        stk = stk.rename(columns={"TradDt": "date", "TckrSymb": "underlying"})
        stk["year"] = stk["date"].dt.year
        out["options_strikes"] = stk
    else:
        log.warning("no strike-level option files yet; OI-wall features will be empty")
    return out
