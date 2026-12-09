"""Track M: the extra per-bar features the bar-level model reads on top of Track N.

    add_bar_features(tn, cfg)   # same call offline (whole history) and live (40 days + today)

Families (all known at the bar's close; nothing from a later bar):
  m_*    momentum / volatility on 5-min bars: returns over 1-24 bars in daily-ATR units, RSI14,
         EMA 9/21 distance and slope, ADX14, realised vol, range expansion, higher-high/lower-low
         counts, position in today's range, first-30-minute return (Gao et al. 2018)
  t15_*, t60_*  the same ideas on COMPLETED 15-min and 60-min bars (FreqAI-style timeframes); a
         row only sees a higher-timeframe bar once its last 5-min bar has closed
  c_*    candlestick shape + pattern flags (src/features/candles.py), and patterns at a level
  pat_*  the former rule conditions (ORB break, VWAP pullback, level break/reject, gap, opening
         drive) as +1/-1/0 flags WITHOUT windows or daily caps; they trigger nothing now
  b_*    breadth / heavyweight changes over 1 and 3 bars (lagged constituents, Huddleston et al. 2023)
  k_*    calendar: weekday, minutes to close, expiry-regime (Tuesday expiry from Sep 2025)

Finite look-backs only (<= 1 day of bars) or fast-converging Wilder smoothing, so 40 history
sessions live give the same numbers as the offline run (tests/test_track_m.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .candles import at_level, candle_features

SESSION_OPEN_MIN = 9 * 60 + 15
EXPIRY_TUESDAY_FROM = pd.Timestamp("2025-09-01")


WEEKLY_FROM = pd.Timestamp("2019-02-11")         # NIFTY weekly options start


def approx_dte(dates: pd.Series) -> pd.Series:
    """Calendar days from each session to the next NIFTY option expiry, from the exchange schedule
    (monthly last Thursday before weekly options; weekly Thursday; weekly Tuesday from Sep 2025).
    Used where the F&O bhavcopy (which gives the exact expiry) does not exist yet (before Jul 2024).
    Holiday shifts are ignored (at most a day off)."""
    u = pd.DatetimeIndex(pd.to_datetime(dates).unique())
    out = {}
    for d in u:
        if d < WEEKLY_FROM:
            def last_thu(y, m):
                end = pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)
                return end - pd.Timedelta(days=(end.dayofweek - 3) % 7)
            e = last_thu(d.year, d.month)
            if e < d:
                nm = d + pd.offsets.MonthBegin(1)
                e = last_thu(nm.year, nm.month)
        else:
            wd = 1 if d >= EXPIRY_TUESDAY_FROM else 3
            e = d + pd.Timedelta(days=(wd - d.dayofweek) % 7)
        out[d] = float((e - d).days)
    return pd.to_datetime(dates).map(out).astype(float)


def _wilder(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up, dn = _wilder(d.clip(lower=0), n), _wilder((-d).clip(lower=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _adx(h: pd.Series, l: pd.Series, c: pd.Series, n: int = 14) -> pd.Series:
    up, dn = h.diff(), -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = _wilder(tr, n)
    pdi, mdi = 100 * _wilder(pdm, n) / atr, 100 * _wilder(mdm, n) / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return _wilder(dx, n), (pdi - mdi)


def _osc(o, h, l, c, atr, prefix: str) -> pd.DataFrame:
    """Oscillators on any bar series (5m or a higher timeframe), price moves in daily-ATR units."""
    f = pd.DataFrame(index=c.index)
    for k in (1, 3, 6, 12):
        f[f"{prefix}ret_{k}"] = (c - c.shift(k)) / atr
    f[f"{prefix}rsi14"] = _rsi(c)
    e9, e21 = c.ewm(span=9, adjust=False).mean(), c.ewm(span=21, adjust=False).mean()
    f[f"{prefix}ema9_dist"] = (c - e9) / atr
    f[f"{prefix}ema21_dist"] = (c - e21) / atr
    f[f"{prefix}ema9_21"] = (e9 - e21) / atr
    f[f"{prefix}ema9_slope"] = (e9 - e9.shift(3)) / atr
    adx, di = _adx(h, l, c)
    f[f"{prefix}adx14"], f[f"{prefix}di_diff"] = adx, di
    f[f"{prefix}hh6"] = (h > h.shift(1)).astype(float).rolling(6).sum()
    f[f"{prefix}ll6"] = (l < l.shift(1)).astype(float).rolling(6).sum()
    hi12, lo12 = h.rolling(12).max(), l.rolling(12).min()
    f[f"{prefix}pos12"] = (c - lo12) / (hi12 - lo12).replace(0, np.nan)
    return f


def _bin_of(ts: pd.Series, minutes: int) -> pd.Series:
    m = ts.dt.hour * 60 + ts.dt.minute - SESSION_OPEN_MIN
    return (m // minutes).astype(int)


def higher_tf(tb: pd.DataFrame, minutes: int, prefix: str) -> pd.DataFrame:
    """Completed `minutes`-bars from the 5-min rows, their oscillators, mapped back to each 5-min row
    by `bar_end` (a 5-min row sees the last higher-timeframe bar that ENDED at or before it)."""
    b = tb[["date", "bar_start", "bar_end", "open", "high", "low", "close", "atr_d"]].copy()
    b["bin"] = _bin_of(b["bar_start"], minutes)
    g = b.groupby(["date", "bin"], sort=True)
    agg = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                tf_end=("bar_end", "max"), atr=("atr_d", "last"), n=("close", "size")).reset_index()
    # complete = the bin's planned last 5-min bar exists (the session's last bin may be shorter)
    planned_end = (agg["date"] + pd.to_timedelta(SESSION_OPEN_MIN + (agg["bin"] + 1) * minutes, unit="min"))
    planned_end = planned_end.dt.tz_localize(agg["tf_end"].dt.tz) if planned_end.dt.tz is None else planned_end
    close_at = agg["date"].dt.tz_localize(agg["tf_end"].dt.tz) + pd.Timedelta(hours=15, minutes=30)
    agg = agg[agg["tf_end"] >= np.minimum(planned_end, close_at)].reset_index(drop=True)
    f = _osc(agg["open"], agg["high"], agg["low"], agg["close"], agg["atr"], prefix)
    f["tf_end"] = agg["tf_end"]
    left = tb[["bar_end"]].reset_index().sort_values("bar_end")
    m = pd.merge_asof(left, f.sort_values("tf_end"), left_on="bar_end", right_on="tf_end", direction="backward")
    return m.set_index("index").drop(columns=["bar_end", "tf_end"]).reindex(tb.index)


def rule_flags(tb: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """The old rule conditions as +1/-1/0 columns (no entry window, no daily cap, no trigger)."""
    from ..strategy import build_strategies
    s = tb.copy()
    out = pd.DataFrame(index=tb.index)
    for strat in build_strategies(cfg):
        flag = pd.Series(0.0, index=tb.index)
        for side in (1, -1):
            try:
                m = strat.candidates(s, side).mask.reindex(tb.index).fillna(False).astype(bool)
            except KeyError:                      # a needed column is missing (e.g. no proxy yet)
                continue
            flag = flag + side * m.astype(float)
        out[f"pat_{strat.id}"] = flag.clip(-1, 1)
    return out


def add_bar_features(tn: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """tn: Track N rows of ONE symbol (any number of days, any order). Returns a copy sorted by
    bar_start with Track M columns added."""
    tb = tn.sort_values("bar_start").reset_index(drop=True)
    o, h, l, c, atr = tb["open"], tb["high"], tb["low"], tb["close"], tb["atr_d"].replace(0, np.nan)
    day = tb["date"]
    new = [_osc(o, h, l, c, atr, "m_")]
    m = pd.DataFrame(index=tb.index)
    m["m_ret_24"] = (c - c.shift(24)) / atr
    lr = np.log(c).diff()
    m["m_rv12"] = lr.rolling(12).std() / tb["ctx_atr_pct"] if "ctx_atr_pct" in tb else lr.rolling(12).std()
    hi_d, lo_d = h.groupby(day).cummax(), l.groupby(day).cummin()
    m["m_day_pos"] = (c - lo_d) / (hi_d - lo_d).replace(0, np.nan)
    m["m_dist_day_high"] = (hi_d - c) / atr
    m["m_dist_day_low"] = (c - lo_d) / atr
    m["m_day_range"] = (hi_d - lo_d) / atr
    mins = tb["bar_end"].dt.hour * 60 + tb["bar_end"].dt.minute - SESSION_OPEN_MIN
    first_open = o.groupby(day).transform("first")
    c30 = c.where(mins == 30).groupby(day).transform("max")
    m["m_first30_ret"] = ((c30 - first_open) / atr).where(mins >= 30)
    new.append(m)
    new.append(higher_tf(tb, 15, "t15_"))
    new.append(higher_tf(tb, 60, "t60_"))
    cand = candle_features(tb)
    cand["c_at_level"] = at_level(tb, cand)
    new.append(cand)
    new.append(rule_flags(tb, cfg))
    b = pd.DataFrame(index=tb.index)
    for col, name in (("nx_up_pct", "up"), ("nx_above_vwap_pct", "above"), ("nx_heavy_ret", "heavy"),
                      ("nx_vix", "vix")):
        if col in tb:
            for k in (1, 3):
                b[f"b_{name}_chg{k}"] = tb[col] - tb[col].groupby(day).shift(k)
    new.append(b)
    k = pd.DataFrame(index=tb.index)
    k["k_dow"] = tb["date"].dt.dayofweek.astype(float)
    k["k_min_to_close"] = (15 * 60 + 30 - SESSION_OPEN_MIN - mins).astype(float)
    k["k_tuesday_expiry"] = (tb["date"] >= EXPIRY_TUESDAY_FROM).astype(float)
    dte = approx_dte(tb["date"])
    if "ctx_days_to_expiry" in tb:                       # exact from the bhavcopy where it exists
        dte = tb["ctx_days_to_expiry"].where(tb["ctx_days_to_expiry"].notna(), dte)
    k["k_dte"] = dte.to_numpy()
    k["k_expiry_day"] = (k["k_dte"] == 0).astype(float)
    new.append(k)
    out = pd.concat([tb] + new, axis=1)
    return out.replace([np.inf, -np.inf], np.nan)
