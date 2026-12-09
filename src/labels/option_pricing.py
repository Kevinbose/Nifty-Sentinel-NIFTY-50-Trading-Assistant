"""Black-Scholes pricing for the ATM Nifty option a signal would buy (calls for BUY, puts for SELL).

Why: the old estimate moved the premium by a fixed delta of 0.5 per index point. That ignores gamma
(the option's delta grows as the move goes your way and shrinks against you), so it judged big
moves too harshly. Repricing the option at entry and exit captures delta, gamma, time decay and,
with the VIX at the exit bar, the change in implied volatility.

Implied volatility = ratio(days to expiry) x India VIX. The ratio is fitted from the real NSE F&O
bhavcopy (ATM call and put closes, Jul 2024 onward) and stored in configs/iv_ratio.json:

    .venv/Scripts/python -m src.labels.option_pricing --fit      # refit + print the validation

Time to expiry (days) at `m` minutes into the session (09:15 = 0, 15:30 = 375) = dte + s x (1 - m/375):
    session  (default, cautious): s = 1     -> one full day of decay per trading session
    calendar (optimistic check):  s = 0.26  -> decay by clock time (6h15m of 24h)
    measured:                     s = the share measured from Nifty option open/last prices
                                  (configs/iv_ratio.json "clock"; see reports/index_decay_clock_plan.md)
All equal `dte` (calendar days from today to the expiry date) at the 15:30 close, where the ratio
is fitted.

    .venv/Scripts/python -m src.labels.option_pricing --clock    # measure s (needs data/raw/nse_fo/nifty_options_ohlc)
"""
from __future__ import annotations

import argparse
import json
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

log = logging.getLogger("option_pricing")
ROOT = Path(__file__).resolve().parents[2]
RATIO_FILE = ROOT / "configs" / "iv_ratio.json"
BHAV_DIR = ROOT / "data" / "raw" / "nse_fo" / "options_strikes"
OHLC_DIR = ROOT / "data" / "raw" / "nse_fo" / "nifty_options_ohlc"
TRACK_N = ROOT / "data" / "features" / "track_n_5m"
RISK_FREE = 0.065
SESSION_OPEN_MIN = 9 * 60 + 15                  # 09:15 in minutes after midnight
SESSION_MIN = 375.0
BUCKETS = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (8, 14), (15, 31), (32, 400)]
MIN_T_DAYS = 1e-4


def bs_price(S, K, T, iv, cp, r: float = RISK_FREE) -> np.ndarray:
    """European Black-Scholes price, vectorised. T in years; cp = +1 call, -1 put."""
    S, K, T, iv, cp = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (S, K, T, iv, cp)))
    T = np.maximum(T, MIN_T_DAYS / 365.0)
    iv = np.maximum(iv, 1e-4)
    sq = iv * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * iv * iv) * T) / sq
    d2 = d1 - sq
    disc = K * np.exp(-r * T)
    call = S * ndtr(d1) - disc * ndtr(d2)
    put = disc * ndtr(-d2) - S * ndtr(-d1)
    return np.where(cp > 0, call, put)


def implied_vol(price, S, K, T, cp, r: float = RISK_FREE, lo: float = 0.005, hi: float = 3.0) -> np.ndarray:
    """Vectorised bisection. NaN where the price is at/below intrinsic or above the hi-vol price."""
    price, S, K, T, cp = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (price, S, K, T, cp)))
    a, b = np.full(price.shape, lo), np.full(price.shape, hi)
    ok = (price > bs_price(S, K, T, lo, cp, r) + 1e-6) & (price < bs_price(S, K, T, hi, cp, r))
    for _ in range(60):
        m = 0.5 * (a + b)
        up = bs_price(S, K, T, m, cp, r) < price
        a, b = np.where(up, m, a), np.where(up, b, m)
    return np.where(ok, 0.5 * (a + b), np.nan)


CALENDAR_SHARE = SESSION_MIN / 1440.0


def session_share(mode: str = "session", dte=None):
    """Share of one day's time decay that happens during the 6h15m session (s in the docstring).
    measured: per days-to-expiry value from NSE open/last prices (configs/iv_ratio.json 'clock'
    'by_dte'), the overall value beyond the measured range."""
    if mode == "calendar":
        return CALENDAR_SHARE
    if mode == "measured":
        ck = iv_ratio_table().get("clock") or {}
        s_all = float(ck.get("session_share", 1.0))
        by = {int(k): float(v["s"]) for k, v in (ck.get("by_dte") or {}).items() if "s" in v}
        if dte is None or not by:
            return s_all
        d = np.asarray(dte, dtype=float)
        out = np.full(d.shape, s_all)
        for k, v in by.items():
            out = np.where(np.round(d) == k, v, out)
        return out
    return 1.0


def days_left(dte, minute, mode: str = "session") -> np.ndarray:
    """Days to expiry at `minute` minutes into today's session (see module docstring)."""
    dte = np.asarray(dte, dtype=float)
    m = np.clip(np.asarray(minute, dtype=float), 0.0, SESSION_MIN)
    return np.maximum(dte + session_share(mode, dte) * (1.0 - m / SESSION_MIN), MIN_T_DAYS)


@lru_cache(maxsize=1)
def iv_ratio_table() -> dict:
    if RATIO_FILE.exists():
        return json.loads(RATIO_FILE.read_text(encoding="utf-8"))
    return {"buckets": [[a, b, 1.0] for a, b in BUCKETS], "source": "default (not fitted)"}


def iv_ratio(dte) -> np.ndarray:
    """IV / VIX for the given calendar days to expiry (step table; outside the table -> nearest)."""
    d = np.asarray(dte, dtype=float)
    out = np.full(d.shape, np.nan)
    tab = iv_ratio_table()["buckets"]
    for a, b, v in tab:
        out = np.where((d >= a) & (d <= b), v, out)
    out = np.where(np.isnan(out) & (d < tab[0][0]), tab[0][2], out)
    out = np.where(np.isnan(out), tab[-1][2], out)
    return out


VIX_REF = 14.0


ELASTIC_GROUPS = [(1, 7), (8, 400)]       # weeklies vs longer expiries


def elasticity(dte) -> np.ndarray:
    """Fitted b per days-to-expiry group (0 when not fitted; expiry day uses the weekly value)."""
    d = np.asarray(dte, dtype=float)
    tab = iv_ratio_table().get("vix_elasticity") or []
    out = np.zeros(d.shape)
    for a, z, b in tab:
        out = np.where((d >= a) & (d <= z), b, out)
    if tab:
        out = np.where(d < tab[0][0], tab[0][2], out)
    return out


def vix_adjust(vix, dte) -> np.ndarray:
    """Weekly ATM implied vol moves MORE than India VIX (a 30-day index): IV = ratio(dte) x VIX x
    (VIX/14)^b(dte), VIX clipped to the range seen in the fit for the adjustment."""
    lo, hi = iv_ratio_table().get("vix_clip", [9.0, 35.0])
    v = np.clip(np.asarray(vix, dtype=float), lo, hi)
    return (v / VIX_REF) ** elasticity(dte)


def atm_iv(vix, dte) -> np.ndarray:
    return iv_ratio(dte) * np.asarray(vix, dtype=float) / 100.0 * vix_adjust(vix, dte)


def atm_strike(spot, step: float = 50.0) -> np.ndarray:
    return np.round(np.asarray(spot, dtype=float) / step) * step


def option_prices(side, entry, exit_px, vix0, vix1, dte, m0, m1, mode: str = "session", itm: float = 0.0):
    """Premium of the option bought at `entry` (minute m0, VIX vix0) and sold at `exit_px` (minute m1,
    VIX vix1). Strike = ATM, or `itm` points in the money (call strike lower, put strike higher).
    Returns (strike, p0, p1) in premium points."""
    side = np.asarray(side, dtype=float)
    K = atm_strike(entry) - side * float(itm)
    t0 = days_left(dte, m0, mode) / 365.0
    t1 = days_left(dte, m1, mode) / 365.0
    p0 = np.maximum(bs_price(entry, K, t0, atm_iv(vix0, dte), side), 0.05)
    p1 = np.maximum(bs_price(exit_px, K, t1, atm_iv(vix1, dte), side), 0.05)
    return K, p0, p1


def sell_prices(side, entry, exit_px, vix0, vix1, dte, m0, m1, mode: str = "session", wing: float = 0.0):
    """Option SELLING on a signal: BUY index -> sell the ATM put, SELL index -> sell the ATM call
    (both gain when the index goes the signal's way, and from time decay). With wing > 0 a
    protective option of the same type `wing` points further out of the money is bought too
    (a credit spread: the worst case is capped). Returns (strike, p0, p1, w0, w1); w* = 0 without a wing.
    The wing uses the ATM implied vol (no skew): its premium is small, and the bias is modest."""
    side = np.asarray(side, dtype=float)
    cp = -side
    K = atm_strike(entry) + 0.0 * side
    t0 = days_left(dte, m0, mode) / 365.0
    t1 = days_left(dte, m1, mode) / 365.0
    iv0, iv1 = atm_iv(vix0, dte), atm_iv(vix1, dte)
    p0 = np.maximum(bs_price(entry, K, t0, iv0, cp), 0.05)
    p1 = np.maximum(bs_price(exit_px, K, t1, iv1, cp), 0.05)
    if wing and wing > 0:
        Kw = K + cp * float(wing)
        w0 = np.maximum(bs_price(entry, Kw, t0, iv0, cp), 0.05)
        w1 = np.maximum(bs_price(exit_px, Kw, t1, iv1, cp), 0.05)
    else:
        w0 = w1 = np.zeros_like(p0)
    return K, p0, p1, w0, w1


def option_idea(side: int, entry: float, stop: float, target: float, vix: float, dte: float, minute: float,
                mode: str = "session", itm: float = 0.0, sell: bool = False) -> dict:
    """For the card: strike and premium now, and the premium if the index were at the stop or the
    target a moment later (no extra decay). Premium points per unit. sell=True: the option SOLD on
    the signal's side (put for BUY, call for SELL), ATM; 'cp' says which."""
    cp = -side if sell else side
    K = float(atm_strike(entry)) - (0.0 if sell else side * float(itm))
    T = float(days_left(dte, minute, mode)) / 365.0
    iv = float(atm_iv(vix, dte))
    f = lambda s: float(max(bs_price(s, K, T, iv, cp), 0.05))
    return {"strike": int(K), "cp": int(cp), "premium": f(entry), "at_stop": f(stop), "at_target": f(target)}


# ------------------------------------------------------------------ fit + validation (bhavcopy)
def _vix_close() -> pd.Series:
    parts = []
    for y in sorted({int(p.name.split("=")[1]) for p in TRACK_N.glob("year=*")}):
        if y < 2024:
            continue
        t = pd.read_parquet(TRACK_N / f"year={y}", columns=["date", "bar_start", "nx_vix"])
        parts.append(t)
    t = pd.concat(parts).sort_values("bar_start")
    t["date"] = pd.to_datetime(t["date"]).dt.normalize()
    return t.groupby("date")["nx_vix"].last()


def load_bhav(max_dte: int = 45, band: float = 0.08) -> pd.DataFrame:
    """NIFTY index options within `band` of the close, every listed expiry up to max_dte. One row per
    (date, expiry, type, strike) with close, spot, dte, vix and an `atm` flag (strike nearest the close)."""
    rows = []
    for f in sorted(BHAV_DIR.glob("*.csv.gz")):
        d = pd.read_csv(f, usecols=["TradDt", "TckrSymb", "FinInstrmTp", "XpryDt", "StrkPric", "OptnTp",
                                    "ClsPric", "UndrlygPric", "TtlTradgVol"])
        d = d[(d["TckrSymb"] == "NIFTY") & (d["FinInstrmTp"] == "IDO")
              & ((d["StrkPric"] / d["UndrlygPric"] - 1).abs() <= band)]
        if len(d):
            rows.append(d)
    b = pd.concat(rows, ignore_index=True)
    b["date"] = pd.to_datetime(b["TradDt"]).dt.normalize()
    b["expiry"] = pd.to_datetime(b["XpryDt"]).dt.normalize()
    b["dte"] = (b["expiry"] - b["date"]).dt.days
    b = b[(b["dte"] >= 1) & (b["dte"] <= max_dte)]
    b["cp"] = np.where(b["OptnTp"] == "CE", 1.0, -1.0)
    b["vix"] = b["date"].map(_vix_close())
    b["atm"] = b["StrkPric"] == atm_strike(b["UndrlygPric"])
    b["traded"] = b["TtlTradgVol"] > 0
    b = b.rename(columns={"ClsPric": "close", "UndrlygPric": "spot", "StrkPric": "strike"})
    return b[["date", "expiry", "dte", "cp", "strike", "spot", "close", "vix", "atm", "traded"]].dropna().reset_index(drop=True)


def atm_rows(b: pd.DataFrame) -> pd.DataFrame:
    return b[b["atm"] & b["traded"]].reset_index(drop=True)


VIX_BINS = [0, 11, 12, 13, 14, 15, 16, 18, 20, 999]


def fit_elasticity(b: pd.DataFrame, clip=(9.0, 35.0)) -> list[list[float]]:
    """b per days-to-expiry group in IV = ratio(dte) x VIX x (VIX/14)^b: weighted slope of the
    median log(IV / (ratio(dte) x VIX)) per VIX bin against the bin's median log(VIX/14) (robust to
    outliers), iterated with ratio(dte) re-estimated. Uses ATM closes."""
    iv = implied_vol(b["close"], b["spot"], b["strike"], b["dte"] / 365.0, b["cp"])
    vix = b["vix"].to_numpy(dtype=float)
    dte = b["dte"].to_numpy(dtype=float)
    x = np.log(np.clip(vix, *clip) / VIX_REF)
    out = []
    for lo, hi in ELASTIC_GROUPS:
        g = (dte >= lo) & (dte <= hi) & np.isfinite(iv)
        el = 0.0
        for _ in range(4):
            r = iv / (vix / 100.0 * np.exp(el * x))
            med = np.full(len(b), np.nan)
            for a, z in BUCKETS:
                m = g & (dte >= a) & (dte <= z)
                if m.sum():
                    med[m] = np.median(r[m])
            y = np.log(r / med)
            t = pd.DataFrame({"vb": pd.cut(vix[g], VIX_BINS), "x": x[g], "y": y[g]})
            q = t.groupby("vb", observed=True).agg(x=("x", "median"), y=("y", "median"), n=("y", "size"))
            q = q[q["n"] >= 30]
            if len(q) < 3:
                break
            el += float(np.polyfit(q["x"], q["y"], 1, w=np.sqrt(q["n"]))[0])
        out.append([lo, hi, round(el, 4)])
    return out


def fit_ratio(b: pd.DataFrame, elasticity=None, clip=(9.0, 35.0)) -> list[list[float]]:
    iv = implied_vol(b["close"], b["spot"], b["strike"], b["dte"] / 365.0, b["cp"])
    vix = b["vix"].to_numpy(dtype=float)
    el = np.zeros(len(b))
    for a, z, e in elasticity or []:
        el = np.where((b["dte"] >= a) & (b["dte"] <= z), e, el)
    adj = (np.clip(vix, *clip) / VIX_REF) ** el
    r = pd.Series(iv / (vix / 100.0 * adj), index=b.index)
    out = []
    for a, z in BUCKETS:
        m = (b["dte"] >= a) & (b["dte"] <= z) & r.notna()
        out.append([a, z, round(float(r[m].median()), 4) if m.sum() >= 20 else np.nan])
    # fill gaps from the nearest fitted bucket
    vals = [v for _, _, v in out]
    for i, v in enumerate(vals):
        if not np.isfinite(v):
            near = min((j for j, w in enumerate(vals) if np.isfinite(w)), key=lambda j: abs(j - i))
            out[i][2] = vals[near]
    return out


def validate(b: pd.DataFrame) -> dict:
    """(a) ATM premium level vs the real close; (b) next trading day's change of the SAME contract
    (yesterday's ATM strike, wherever the market went) vs Black-Scholes and vs the old linear
    estimate (delta 0.5 minus decay). Uses whatever ratio table is loaded."""
    a = atm_rows(b)
    model = bs_price(a["spot"], a["strike"], a["dte"] / 365.0, atm_iv(a["vix"], a["dte"]), a["cp"])
    lvl_err = (model - a["close"]) / a["close"]
    near = (a["dte"] <= 7).to_numpy()
    days = np.sort(b["date"].unique())
    nxt_day = pd.Series(days[1:], index=days[:-1])
    k = ["expiry", "cp", "strike"]
    t0 = a.assign(date1=a["date"].map(nxt_day)).dropna(subset=["date1"])
    t1 = b[k + ["date", "close", "spot", "vix", "dte"]].rename(
        columns={"date": "date1", "close": "close1", "spot": "spot1", "vix": "vix1", "dte": "dte1"})
    nxt = t0.merge(t1, on=k + ["date1"])
    nxt = nxt[(nxt["dte1"] >= 1) & ((nxt["date1"] - nxt["date"]).dt.days <= 4)]
    act = (nxt["close1"] - nxt["close"]).to_numpy()
    p0 = bs_price(nxt["spot"], nxt["strike"], nxt["dte"] / 365.0, atm_iv(nxt["vix"], nxt["dte"]), nxt["cp"])
    p1 = bs_price(nxt["spot1"], nxt["strike"], nxt["dte1"] / 365.0, atm_iv(nxt["vix1"], nxt["dte1"]), nxt["cp"])
    bs_chg = p1 - p0
    a0 = 0.4 * nxt["spot"] * (nxt["vix"] / 100) * np.sqrt(np.maximum(nxt["dte"], 0.25) / 365)
    gap = (nxt["dte"] - nxt["dte1"]).astype(float)
    theta = a0 * (1 - np.sqrt(np.maximum(nxt["dte"] - gap, 0.25) / np.maximum(nxt["dte"], 0.25)))
    lin_chg = (0.5 * nxt["cp"] * (nxt["spot1"] - nxt["spot"]) - theta).to_numpy()
    fav = (nxt["cp"] * (nxt["spot1"] - nxt["spot"])).to_numpy()      # index move in the option's favour
    groups = {"all": np.ones(len(nxt), bool), "move_lt_60": np.abs(fav) < 60,
              "big_in_favour_ge_120": fav >= 120, "big_against_ge_120": fav <= -120}
    vb = pd.cut(a["vix"], [0, 12, 14, 16, 20, 999]).astype(str).to_numpy()
    wk = (a["dte"] <= 7).to_numpy()
    by_vix = {k: round(100 * float(np.median(lvl_err[(vb == k) & wk])), 1) for k in np.unique(vb)
              if ((vb == k) & wk).sum() >= 20}
    out = {"atm_rows": int(len(a)), "days": int(a["date"].nunique()), "level_bias_%_by_vix_weeklies": by_vix,
           "level_median_abs_err_%": round(100 * float(np.median(np.abs(lvl_err))), 1),
           "level_median_abs_err_%_dte_le7": round(100 * float(np.median(np.abs(lvl_err[near]))), 1),
           "level_bias_%": round(100 * float(np.median(lvl_err)), 1), "next_day_pairs": int(len(nxt)),
           "next_day_corr_bs": round(float(np.corrcoef(bs_chg, act)[0, 1]), 3),
           "next_day_corr_linear": round(float(np.corrcoef(lin_chg, act)[0, 1]), 3)}
    for g, m in groups.items():
        if m.sum() < 5:
            continue
        out[f"{g}_n"] = int(m.sum())
        for name, pred in (("bs", bs_chg), ("linear", lin_chg)):
            e = (pred - act)[m]
            out[f"{g}_mae_pts_{name}"] = round(float(np.median(np.abs(e))), 1)
            out[f"{g}_bias_pts_{name}"] = round(float(np.median(e)), 1)
    return out


# ------------------------------------------------------------------ intraday clock (open / last prices)
def _spot_vix_open_close() -> pd.DataFrame:
    """Per day: index at 09:15 (first 5-min bar's open) and at the last trade (last bar's close), and
    India VIX on the first and last bar."""
    parts = []
    for y in sorted({int(p.name.split("=")[1]) for p in TRACK_N.glob("year=*")}):
        if y >= 2024:
            parts.append(pd.read_parquet(TRACK_N / f"year={y}", columns=["date", "bar_start", "open", "close", "nx_vix"]))
    t = pd.concat(parts).sort_values("bar_start")
    t["date"] = pd.to_datetime(t["date"]).dt.normalize()
    g = t.groupby("date")
    return pd.DataFrame({"s_open": g["open"].first(), "s_close": g["close"].last(),
                         "v_open": g["nx_vix"].first(), "v_close": g["nx_vix"].last()})


def load_ohlc(max_dte: int = 7, near: float = 100.0) -> pd.DataFrame:
    """Nifty option contracts with 1..max_dte days to expiry (never expiry day), strike within `near`
    points of the 09:15 index, traded that day, with open and last-trade prices."""
    b = pd.concat([pd.read_csv(f) for f in sorted(OHLC_DIR.glob("*.csv.gz"))], ignore_index=True)
    b["date"] = pd.to_datetime(b["TradDt"]).dt.normalize()
    b["dte"] = (pd.to_datetime(b["XpryDt"]).dt.normalize() - b["date"]).dt.days
    b = b[(b["dte"] >= 1) & (b["dte"] <= max_dte) & (b["TtlNbOfTxsExctd"] > 0)
          & (b["OpnPric"] > 0) & (b["LastPric"] > 0)]
    b = b.join(_spot_vix_open_close(), on="date").dropna(subset=["s_open", "s_close", "v_open", "v_close"])
    b = b[(b["StrkPric"] - b["s_open"]).abs() <= near]
    b["cp"] = np.where(b["OptnTp"] == "CE", 1.0, -1.0)
    return b.reset_index(drop=True)


def _zero_cross(grid, drift) -> float:
    sign = np.where(np.diff(np.sign(drift)) != 0)[0]
    if len(sign):
        i = int(sign[0])
        return float(grid[i] + (grid[i + 1] - grid[i]) * drift[i] / (drift[i] - drift[i + 1]))
    return float(grid[int(np.argmin(np.abs(drift)))])


def fit_clock(b: pd.DataFrame, grid=None) -> dict:
    """s* = the session share that makes the median open->last change of (implied vol / VIX) zero,
    i.e. the clock under which ratio x VIX prices both ends of the day right on average. Also the
    median error (points) of the predicted open->last premium change at s = 1, 0.66, 0.26 and s*."""
    grid = np.round(np.arange(0.10, 1.81, 0.02), 2) if grid is None else np.asarray(grid, dtype=float)
    K, cp, dte = b["StrkPric"].to_numpy(), b["cp"].to_numpy(), b["dte"].to_numpy(float)
    iv_c = implied_vol(b["LastPric"], b["s_close"], K, dte / 365.0, cp)
    rc = iv_c / (b["v_close"].to_numpy() / 100.0)
    drift = []
    for s_ in grid:
        iv_o = implied_vol(b["OpnPric"], b["s_open"], K, (dte + s_) / 365.0, cp)
        d = np.log(rc / (iv_o / (b["v_open"].to_numpy() / 100.0)))
        drift.append(float(np.nanmedian(d)))
    drift = np.array(drift)
    s_star = float(np.clip(_zero_cross(grid, drift), CALENDAR_SHARE, 1.0))
    act = (b["LastPric"] - b["OpnPric"]).to_numpy()
    flat = (np.abs(b["s_close"] - b["s_open"]) < 25).to_numpy()
    checks = {}
    for name, s_ in (("session", 1.0), ("variance", 0.66), ("calendar", CALENDAR_SHARE), ("measured", s_star)):
        p0 = bs_price(b["s_open"], K, (dte + s_) / 365.0, atm_iv(b["v_open"], dte), cp)
        p1 = bs_price(b["s_close"], K, dte / 365.0, atm_iv(b["v_close"], dte), cp)
        e = (p1 - p0) - act
        checks[name] = {"s": round(float(s_), 3), "bias_pts": round(float(np.median(e)), 2),
                        "bias_pts_flat_days": round(float(np.median(e[flat])), 2) if flat.sum() >= 20 else None}
    by_dte = {}
    for d in range(1, int(b["dte"].max()) + 1):
        m = (dte == d)
        if m.sum() >= 50:
            dd = [float(np.nanmedian(np.log(rc[m] / (implied_vol(b["OpnPric"][m], b["s_open"][m], K[m], (d + s_) / 365.0,
                                                                     cp[m]) / (b["v_open"][m].to_numpy() / 100.0)))))
                  for s_ in grid]
            sd = float(np.clip(_zero_cross(grid, np.array(dd)), CALENDAR_SHARE, float(grid[-1])))
            by_dte[d] = {"n": int(m.sum()), "s": round(sd, 3)}
    return {"session_share": round(s_star, 3), "rows": int(len(b)), "days": int(b["date"].nunique()),
            "period": [str(b["date"].min().date()), str(b["date"].max().date())],
            "drift_curve": [[float(g), round(float(v), 4)] for g, v in zip(grid, drift)],
            "price_checks": checks, "by_dte": by_dte, "flat_days": int(b.loc[flat, "date"].nunique())}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true", help="refit configs/iv_ratio.json from the bhavcopy")
    ap.add_argument("--vix-elastic", action="store_true",
                    help="with --fit: also fit how much more than VIX the weekly IV moves")
    ap.add_argument("--clock", action="store_true",
                    help="measure the intraday decay clock from option open/last prices -> iv_ratio.json 'clock'")
    a = ap.parse_args()
    if a.clock:
        res = fit_clock(load_ohlc())
        tab = dict(iv_ratio_table())
        tab["clock"] = {k: res[k] for k in ("session_share", "rows", "days", "period", "price_checks", "by_dte",
                                            "flat_days")}
        RATIO_FILE.write_text(json.dumps(tab, indent=2), encoding="utf-8")
        iv_ratio_table.cache_clear()
        log.info("measured session share s* = %.3f (1 = session clock, 0.26 = calendar clock)", res["session_share"])
        log.info("price checks: %s", res["price_checks"])
        log.info("by days to expiry: %s", res["by_dte"])
        return
    b = load_bhav()
    if a.fit:
        days = np.sort(b["date"].unique())
        half = days[len(days) // 2]
        keep = {k: v for k, v in iv_ratio_table().items() if k == "clock"}     # the measured intraday clock
        h1 = atm_rows(b[b["date"] < half])
        el1 = fit_elasticity(h1) if a.vix_elastic else []
        RATIO_FILE.write_text(json.dumps({"buckets": fit_ratio(h1, el1), "vix_elasticity": el1,
                                          "vix_clip": [9.0, 35.0]}), encoding="utf-8")
        iv_ratio_table.cache_clear()
        oos = validate(b[b["date"] >= half])           # fitted on the first half only
        al = atm_rows(b)
        el = fit_elasticity(al) if a.vix_elastic else []
        tab = fit_ratio(al, el)
        RATIO_FILE.write_text(json.dumps({
            "buckets": tab, "vix_elasticity": el, "vix_clip": [9.0, 35.0],
            "source": "NSE F&O bhavcopy, NIFTY ATM closes: IV = ratio(days to expiry) x VIX x (VIX/14)^vix_elasticity",
            "period": [str(pd.Timestamp(days[0]).date()), str(pd.Timestamp(days[-1]).date())],
            "rows": int(len(al)), "out_of_sample_check": oos, **keep}, indent=2), encoding="utf-8")
        iv_ratio_table.cache_clear()
        log.info("ratio table: %s", tab)
        log.info("second-half check with first-half ratios: %s", oos)
    log.info("validation (current table): %s", validate(b))


if __name__ == "__main__":
    main()
