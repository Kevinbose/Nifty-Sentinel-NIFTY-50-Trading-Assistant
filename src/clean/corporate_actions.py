"""Corporate actions: one event table, one adjustment convention for every price table.

Why this module exists
  * NSE `sec_bhavdata_full` PREV_CLOSE is NOT adjusted on ex-dates (HDFCBANK 1:1 bonus on
    2025-08-26 shows PREV_CLOSE 1964.1 -> CLOSE 973.4), so it cannot be used to find actions.
  * Yahoo daily/5m/1h prices are BACK-adjusted for splits/bonuses (uses future information),
    Yahoo misses demergers (TMPV 2025-10-14) and occasionally applies an adjustment only
    partially (TRENT 2026-01-01..06-03). Yahoo 1m mixes raw and adjusted bars within a day.

Convention (all tables)
  factor f_t   = new-share price / old-share price on ex-date t (1:1 bonus -> 0.5), known at
                 the session open of t (actions are announced weeks ahead; demerger price is
                 discovered in the special pre-open).
  ca_cum_t     = prod_{d <= t} f_d per symbol (forward, uses no future information).
  *_raw        = as-traded price.  open/high/low/close = raw / ca_cum  (FORWARD-adjusted).
  volume       = raw volume * ca_cum.
  Live: adjusted_live = raw_live / ca_cum_today, so live ticks and history share one scale.

Event sources (priority: manual override > bhavcopy opening gap > Yahoo split record)
  * Yahoo "Stock Splits" column: s -> f = 1/s. Used where the exchange gap is too small to
    detect (1:10 bonus) and before bhavcopy coverage. Not trusted over the exchange: Yahoo
    records BAJFINANCE 2025-06-16 as 2:1 although the price factor was 1/10 (split + bonus).
  * Bhavcopy opening gap |log(open_t / close_{t-1})| > jump_threshold (no EQ stock can gap that
    far on news: price bands / F&O dynamic bands), snapped to a simple ratio when within 2.5%.
    Dates where >20% of symbols gap are a missing session in our files, not actions.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..common.config import pipeline_cfg
from .sessions import ohlc_flags as _ohlc_flags

log = logging.getLogger(__name__)

PRICE = ["open", "high", "low", "close"]
_SNAP = np.array(sorted({1 / n for n in range(2, 21)} | {n / (n + 1) for n in range(1, 11)}
                        | {2 / 3, 3 / 4, 2 / 5, 3 / 5, 4 / 5, 3 / 10} | {float(n) for n in range(2, 11)}))


def _snap(g: np.ndarray, tol: float = 0.025) -> tuple[np.ndarray, np.ndarray]:
    idx = np.abs(np.log(g[:, None] / _SNAP[None, :])).argmin(axis=1)
    near = _SNAP[idx]
    ok = np.abs(g / near - 1) < tol
    return np.where(ok, near, g), ok


def yahoo_split_events(raw_daily: pd.DataFrame) -> pd.DataFrame:
    s = raw_daily[(raw_daily["kind"] == "stock") & (raw_daily["splits"].fillna(0) > 0)]
    return pd.DataFrame({"symbol": s["symbol"].values, "date": s["date"].values,
                         "factor": 1.0 / s["splits"].values, "source": "yahoo_split"})


def bhav_gap_events(bhav: pd.DataFrame, threshold: float) -> pd.DataFrame:
    b = bhav.sort_values(["symbol", "date"])
    prev = b.groupby("symbol")["close"].shift()
    g = (b["open"] / prev).replace([np.inf, -np.inf], np.nan)
    jump = np.log(g).abs() > threshold
    share = jump.groupby(b["date"]).transform("mean")
    ev = b.loc[jump & (share <= 0.2), ["symbol", "date"]].copy()
    if ev.empty:
        return ev.assign(factor=[], source=[])
    f, ok = _snap(g[ev.index].to_numpy())
    ev["factor"] = f
    ev["source"] = np.where(ok, "bhav_gap_snapped", "bhav_gap_raw")
    return ev.reset_index(drop=True)


def build_events(raw_daily: pd.DataFrame, bhav: pd.DataFrame) -> pd.DataFrame:
    cfg = pipeline_cfg()
    thr = cfg["corporate_actions"]["jump_threshold"]
    manual = pd.DataFrame(cfg["corporate_actions"].get("overrides", []),
                          columns=["symbol", "date", "factor", "note"])
    manual["date"] = pd.to_datetime(manual["date"])
    manual["source"] = "manual"
    ys = yahoo_split_events(raw_daily)
    ev = pd.concat([manual.drop(columns="note"), ys, bhav_gap_events(bhav, thr)], ignore_index=True)
    pri = ev["source"].map({"manual": 0, "bhav_gap_snapped": 1, "bhav_gap_raw": 1, "yahoo_split": 2})
    ev = (ev.assign(_p=pri).sort_values(["symbol", "date", "_p"])
            .drop_duplicates(["symbol", "date"]).drop(columns="_p").reset_index(drop=True))
    ev["factor"] = ev["factor"].astype(float)
    # what Yahoo itself recorded (it back-adjusts its own bars with this, right or wrong)
    ev = ev.merge(ys[["symbol", "date", "factor"]].rename(columns={"factor": "yahoo_factor"}),
                  on=["symbol", "date"], how="left")
    return ev


def attach_cum(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Add ca_factor / ca_cum per (symbol, date) to a table with one row per symbol-date.

    Events falling on a date the symbol did not trade apply on its next traded date."""
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    ev = events[events["symbol"].isin(df["symbol"].unique())]
    keys = df[["symbol", "date"]]
    if len(ev):
        e = pd.merge_asof(ev.sort_values("date"), keys.sort_values("date").rename(columns={"date": "d"}),
                          left_on="date", right_on="d", by="symbol", direction="forward")
        e = e.dropna(subset=["d"]).groupby(["symbol", "d"])["factor"].prod().rename("ca_factor")
        df = df.merge(e.reset_index().rename(columns={"d": "date"}), on=["symbol", "date"], how="left")
    else:
        df["ca_factor"] = np.nan
    df["ca_factor"] = df["ca_factor"].fillna(1.0)
    df["flag_corporate_action"] = df["ca_factor"] != 1.0
    df["ca_cum"] = df.groupby("symbol")["ca_factor"].cumprod()
    return df


def forward_adjust(df: pd.DataFrame, events: pd.DataFrame, extra_price: tuple[str, ...] = (),
                   qty: tuple[str, ...] = ("volume",)) -> pd.DataFrame:
    """Raw OHLC -> *_raw columns; OHLC (+extra) become forward-adjusted; qty scaled by ca_cum."""
    df = attach_cum(df, events)
    for c in [*PRICE, *extra_price]:
        df[f"{c}_raw"] = df[c]
        df[c] = df[c] / df["ca_cum"]
    for c in qty:
        df[f"{c}_raw"] = df[c]
        df[c] = df[c].astype(float) * df["ca_cum"]
    return df


def build_stock_daily(raw_daily: pd.DataFrame, bhav_raw: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Daily table: indices/global untouched; stocks = Yahoo (un-adjusted, junction-scaled)
    before bhavcopy coverage, NSE bhavcopy (exchange record) inside it; then forward-adjusted."""
    cfg = pipeline_cfg()
    start = pd.Timestamp(cfg.get("daily_history_start", "2015-01-01"))
    keep = ["symbol", "date", "kind", "available_at", *PRICE, "volume"]
    other = raw_daily[raw_daily["kind"] != "stock"].copy()
    other["source"] = "yahoo"

    y = raw_daily[(raw_daily["kind"] == "stock") & (raw_daily["date"] >= start)].sort_values(["symbol", "date"]).copy()
    s = y["splits"].where(y["splits"] > 0, 1.0)
    s_ge = s.iloc[::-1].groupby(y["symbol"].iloc[::-1]).cumprod().iloc[::-1]
    y["_S_gt"] = s_ge / s                       # Yahoo divided prices before each later split by this
    for c in PRICE:
        y[c] = y[c] * y["_S_gt"]
    y["volume"] = y["volume"].astype(float) / y["_S_gt"]

    syms = y["symbol"].unique()
    b = bhav_raw[bhav_raw["symbol"].isin(syms)]
    b0 = b["date"].min()
    # junction scale: Yahoo history sometimes carries a partial/stale adjustment; anchor it to NSE
    ov = y[(y["date"] >= b0)].merge(b[["symbol", "date", "close"]], on=["symbol", "date"], suffixes=("", "_b"))
    ov = ov.groupby("symbol").head(20)
    k = (ov["close_b"] / ov["close"]).groupby(ov["symbol"]).median()
    odd = k[(k - 1).abs() > 0.01]
    if len(odd):
        log.warning("junction rescale of pre-bhav Yahoo history: %s", odd.round(4).to_dict())
    pre = y[y["date"] < b0].copy()
    kk = pre["symbol"].map(k).fillna(1.0)
    for c in PRICE:
        pre[c] = pre[c] * kk
    pre["volume"] = pre["volume"] / kk
    pre["source"] = "yahoo"
    nse = b.assign(kind="stock", source="nse_bhavcopy")[keep + ["source"]]
    st = pd.concat([pre[keep + ["source"]], nse], ignore_index=True)
    st = forward_adjust(st, events)

    yr = raw_daily.loc[raw_daily["kind"] == "stock", ["symbol", "date", "close"]].rename(columns={"close": "_yc"})
    st = st.merge(yr, on=["symbol", "date"], how="left")
    yret = np.log(st["_yc"] / st.groupby("symbol")["_yc"].shift())
    ret = np.log(st["close"] / st.groupby("symbol")["close"].shift())
    st["flag_yahoo_disagrees"] = (st["source"] == "nse_bhavcopy") & ((yret - ret).abs() > 0.02)
    st = st.drop(columns="_yc")

    for c in PRICE:
        other[f"{c}_raw"] = other[c]
    other["volume_raw"] = other["volume"]
    other["ca_factor"], other["ca_cum"], other["flag_corporate_action"] = 1.0, 1.0, False
    other["flag_yahoo_disagrees"] = False
    cols = list(st.columns)
    out = pd.concat([st, other[[c for c in cols if c in other.columns]]], ignore_index=True)
    out["volume"] = out["volume"].astype(float)
    out = _ohlc_flags(out)
    return out.sort_values(["symbol", "date"]).reset_index(drop=True)


def adjust_intraday(bars: pd.DataFrame, daily: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Yahoo intraday -> raw (per-bar detection of Yahoo's split back-adjustment) -> forward-adjusted.

    Candidate raw prices per bar: p, p * S_true, p * S_yahoo, where S_* = product of later
    split ratios (true exchange factors / what Yahoo recorded). The candidate closest (log
    distance) to that day's exchange raw close wins. Raw prices are then divided by the day's
    ca_cum. The exchange close is only a scale reference (ratios differ by >=10%), so this does
    not leak same-day information into the bar values."""
    st = daily[daily["kind"] == "stock"][["symbol", "date", "close_raw", "ca_cum"]].rename(
        columns={"close_raw": "_ref_close"})
    # Candidate scales Yahoo may have applied: the true split factors, or its own records
    ys = events[events["source"].isin(["yahoo_split", "bhav_gap_snapped"]) | events["yahoo_factor"].notna()]
    b = bars.merge(st, on=["symbol", "date"], how="left")
    S_true, S_yahoo = np.ones(len(b)), np.ones(len(b))
    for sym, e in ys.groupby("symbol"):
        m = (b["symbol"] == sym).to_numpy()
        if not m.any():
            continue
        d = b.loc[m, "date"].to_numpy()
        for dt, f, yf in zip(e["date"].to_numpy(), e["factor"].to_numpy(), e["yahoo_factor"].to_numpy()):
            before = d < dt
            S_true[m] *= np.where(before, 1.0 / f, 1.0)
            S_yahoo[m] *= np.where(before, 1.0 / (yf if yf == yf else f), 1.0)
    ref = b["_ref_close"]
    cands = np.vstack([np.ones(len(b)), S_true, S_yahoo])
    dist = np.abs(np.log(b["close"].to_numpy()[None, :] * cands / ref.to_numpy()[None, :]))
    dist = np.where(np.isnan(dist), np.inf, dist)
    pick = dist.argmin(axis=0)
    k = cands[pick, np.arange(len(b))]
    use = k != 1.0
    b["flag_yahoo_backadjusted"] = use
    cum = b["ca_cum"].fillna(1.0)
    for c in PRICE:
        b[f"{c}_raw"] = b[c] * k
        b[c] = b[f"{c}_raw"] / cum
    b["volume_raw"] = b["volume"].astype(float) / k
    b["volume"] = b["volume_raw"] * cum
    b["ca_cum"] = cum
    return b.drop(columns=["_ref_close"])
