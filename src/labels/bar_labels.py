"""Per-bar labels for the bar-level model: "if a trade were opened after THIS bar, what happened?"

For every eligible signal bar and BOTH sides, under every payoff profile (stop k x daily ATR from the
signal close, target rr x actual risk from the next bar's open, max hold = the profile's `hold` bars
(default bar_model.max_hold_bars), 15:10 time exit), the
outcome follows exactly the rules of `resolve_path` (src/labels/profiles.py), which the live tracker
also uses -- tests/test_bar_labels.py checks the vectorised result against it row by row.

Costs per 1 lot: Nifty futures (Zerodha charges + slippage) and the ATM option repriced with
Black-Scholes at entry and exit (`FnoCosts.option_net`, src/labels/option_pricing.py). The trader
buys options, so the primary net is the option net; on expiry day it falls back to the futures net.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..strategy.base import hm_to_min, minutes_of_day
from .option_pricing import SESSION_OPEN_MIN
from .profiles import FnoCosts

SIDES = {"L": 1, "S": -1}


def profiles_cfg(cfg: dict) -> dict:
    return cfg["bar_model"]["profiles"]


def eligible(tb: pd.DataFrame, cfg: dict) -> np.ndarray:
    """Signal bars the model may act on: bar end inside the signal window, usable, ATR known."""
    bc = cfg["bar_model"]
    lo, hi = hm_to_min(bc["signal_window"][0]), hm_to_min(bc["signal_window"][1])
    t = minutes_of_day(tb["bar_end"]).to_numpy()
    return (t >= lo) & (t <= hi) & tb["usable"].to_numpy(dtype=bool) & (tb["atr_d"].to_numpy() > 0)


def _option_net(costs: FnoCosts, side, entry, exit_px, vix0, vix1, dte, m0, m1, slip_mult=1.0):
    """ATM option bought at entry, sold at exit (Black-Scholes by default; see FnoCosts.option_net)."""
    return costs.option_net(np.full(np.shape(entry), side, dtype=float), entry, exit_px, vix0, vix1, dte, m0, m1,
                            slip_mult)


def _futures_net(costs: FnoCosts, side, entry, exit_px, slip_mult=1.0):
    q = costs.lot
    buy = np.where(side > 0, entry, exit_px) * q
    sell = np.where(side > 0, exit_px, entry) * q
    ch = costs.fut.charges(buy, sell)["total"]
    return side * (exit_px - entry) * q - ch - 2 * costs.fut_slip * slip_mult * q


def label_bars(tb: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """tb: Track N/M rows of one symbol. Returns one row per eligible signal bar with, for every
    profile p and side s in {L, S}: {p}_{s}_reason / exit_px / bars / pts / fut / opt / net / net2
    (rupees per lot; `net` = option net, futures on expiry day; `net2` = at 2x slippage),
    plus entry_price, entry_time, exit_time_{p}_{s} and stop distance per profile."""
    bc = cfg["bar_model"]
    costs = FnoCosts(cfg)
    vert = hm_to_min(cfg["barriers"]["vertical"])
    max_hold = int(bc["max_hold_bars"])
    profs = profiles_cfg(cfg)
    holds = {n: int(p.get("hold", max_hold)) for n, p in profs.items()}
    widest = max([max_hold, *holds.values()])
    tb = tb.sort_values("bar_start").reset_index(drop=True)
    elig = eligible(tb, cfg)
    o, h, l, c = (tb[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    atr = tb["atr_d"].to_numpy(dtype=float)
    usable = tb["usable"].to_numpy(dtype=bool)
    vix = tb["nx_vix"].to_numpy(dtype=float) if "nx_vix" in tb else np.full(len(tb), np.nan)
    if "k_dte" in tb:                                     # bhavcopy expiry where known, else exchange schedule
        dte = tb["k_dte"].to_numpy(dtype=float)
    elif "ctx_days_to_expiry" in tb:
        dte = tb["ctx_days_to_expiry"].to_numpy(dtype=float)
    else:
        dte = np.full(len(tb), np.nan)
    bs_min = minutes_of_day(tb["bar_start"]).to_numpy()
    be_min = minutes_of_day(tb["bar_end"]).to_numpy()
    day = tb["date"].to_numpy()
    tz = tb["bar_start"].dt.tz
    bs_ns = tb["bar_start"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()       # once, not per day
    be_ns = tb["bar_end"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
    path_bad = np.r_[0, np.cumsum(~usable)]                                           # prefix count of unusable bars
    starts = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    ends = np.r_[starts[1:], len(tb)]
    rows = []
    for a, z in zip(starts, ends):
        idx = np.arange(a, z)
        ok_end = idx[be_min[a:z] <= vert]
        if len(ok_end) == 0:
            continue
        last = ok_end[-1]                                      # last bar ending at/before 15:10
        sig = idx[elig[a:z] & (idx + 1 <= last)]
        if len(sig) == 0:
            continue
        e = sig + 1
        v_def = np.minimum(last, e + max_hold - 1)                 # default window (global path_ok)
        v_all = np.minimum(last, e + widest - 1)
        K = int((v_all - e).max()) + 1
        J = e[:, None] + np.arange(K)[None, :]
        Jc = np.minimum(J, z - 1)
        H, L, O = h[Jc], l[Jc], o[Jc]
        entry = o[e]
        m0 = (bs_min[e] - SESSION_OPEN_MIN).astype(float)
        path_ok = (path_bad[v_def + 1] - path_bad[e]) == 0
        rec = {"bar_start": bs_ns[sig], "entry_price": entry, "entry_time": bs_ns[e], "path_ok": path_ok}
        for pname, p in profs.items():
            v = np.minimum(last, e + holds[pname] - 1)
            valid = J <= v[:, None]
            p_path = (path_bad[v + 1] - path_bad[e]) == 0
            for sname, side in SIDES.items():
                stop = c[sig] - side * p["k"] * atr[sig]
                risk = side * (entry - stop)
                good = (risk > 0) & p_path
                tgt = entry + side * p["rr"] * risk
                if side > 0:
                    sl, tp, gap = L <= stop[:, None], H >= tgt[:, None], O <= stop[:, None]
                else:
                    sl, tp, gap = H >= stop[:, None], L <= tgt[:, None], O >= stop[:, None]
                sl &= valid
                tp &= valid
                f_sl = np.where(sl.any(1), sl.argmax(1), K)
                f_tp = np.where(tp.any(1), tp.argmax(1), K)
                is_sl = (f_sl < K) & (f_sl <= f_tp)
                is_tp = ~is_sl & (f_tp < K)
                r = np.arange(len(sig))
                fs = np.minimum(f_sl, K - 1)
                gap_hit = gap[r, fs] & (fs > 0)
                px_sl = np.where(gap_hit, O[r, fs], stop)
                off = np.where(is_sl, f_sl, np.where(is_tp, f_tp, v - e))
                px = np.where(is_sl, px_sl, np.where(is_tp, tgt, c[v]))
                reason = np.where(is_sl, "sl", np.where(is_tp, "tp", "vertical"))
                x = e + off
                m1 = (be_min[x] - SESSION_OPEN_MIN).astype(float)
                fut = _futures_net(costs, side, entry, px)
                fut2 = _futures_net(costs, side, entry, px, 2.0)
                opt, prem = _option_net(costs, side, entry, px, vix[sig], vix[x], dte[e], m0, m1)
                opt2, _ = _option_net(costs, side, entry, px, vix[sig], vix[x], dte[e], m0, m1, 2.0)
                k = f"{pname}_{sname}"
                rec.update({f"{k}_ok": good, f"{k}_stop": stop, f"{k}_risk": risk, f"{k}_reason": reason,
                            f"{k}_exit_px": px, f"{k}_bars": off + 1, f"{k}_pts": side * (px - entry),
                            f"{k}_exit_time": be_ns[x], f"{k}_fut": fut, f"{k}_opt": opt,
                            f"{k}_net": np.where(np.isfinite(opt), opt, fut),
                            f"{k}_net2": np.where(np.isfinite(opt2), opt2, fut2), f"{k}_premium": prem})
        rows.append(pd.DataFrame(rec))
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    for col in [c_ for c_ in out.columns if c_.endswith("_time") or c_ == "bar_start"]:
        out[col] = pd.to_datetime(out[col]).dt.tz_localize("UTC").dt.tz_convert(tz)
    return out
