"""Index labels under several payoff profiles, in index points, with futures and option P&L.

`resolve_path` is the single source of truth for "what happened after entry": the offline
labeller and the live trade tracker (src/ops/tracker.py) both call it, so an alert's
"stop hit / target hit / time exit" is exactly what the backtest counted.

Rules (same as src/labels/triple_barrier.py): entry = next bar's OPEN; the entry bar itself is
scanned; stop first when both barriers sit inside one bar; a bar opening through the stop fills at
that open; a bar opening through the target fills at the target; otherwise exit at the close of
the last bar ending at/before the vertical barrier.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..backtest.costs import CostModel
from ..strategy.base import hm_to_min, minutes_of_day
from .option_pricing import SESSION_OPEN_MIN, option_prices, sell_prices


def resolve_path(side: int, entry: float, stop: float, target: float | None,
                 o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray) -> dict:
    """Walk bars [entry bar .. last allowed bar]. Returns offset of the exit bar (0 = entry bar),
    exit price, reason ('sl' | 'tp' | 'vertical' | 'open'), MFE/MAE in points up to the exit."""
    n = len(o)
    mfe = mae = 0.0
    for j in range(n):
        fav = (h[j] - entry) if side > 0 else (entry - l[j])
        adv = (entry - l[j]) if side > 0 else (h[j] - entry)
        sl = (l[j] <= stop) if side > 0 else (h[j] >= stop)
        tp = target is not None and ((h[j] >= target) if side > 0 else (l[j] <= target))
        if sl:
            gap = j > 0 and ((o[j] <= stop) if side > 0 else (o[j] >= stop))
            px = o[j] if gap else stop
            mae = max(mae, side * (entry - px))
            mfe = max(mfe, fav) if not gap else mfe
            return {"offset": j, "exit_px": float(px), "reason": "sl", "mfe": mfe, "mae": mae}
        mfe, mae = max(mfe, fav), max(mae, adv)
        if tp:
            return {"offset": j, "exit_px": float(target), "reason": "tp", "mfe": mfe,
                    "mae": mae}
    return {"offset": n - 1, "exit_px": float(c[-1]), "reason": "vertical", "mfe": mfe, "mae": mae}


class FnoCosts:
    """Per-trade rupee costs for 1+ lots of Nifty futures, and the ATM option a signal would buy.

    Option P&L (instrument.option_model):
      bs     (default) Black-Scholes repricing of the ATM call/put at entry and exit, IV = fitted
             ratio x India VIX at each moment (src/labels/option_pricing.py, configs/iv_ratio.json)
      linear (old)     premium change = 0.5 x index move - time decay (kept for comparison)
    instrument.option_dir: buy (default; call for BUY, put for SELL) or sell (put for BUY, call for
    SELL: collects time decay), with instrument.option_wing_pts > 0 buying a protective option that
    far out of the money (credit spread, capped worst case).
    """

    def __init__(self, cfg: dict):
        ins = cfg["instrument"]
        self.lot = int(ins["lot_size"]) * int(ins.get("lots", 1))
        self.fut = CostModel.from_cfg(cfg["costs"], None, "nifty_fut")
        self.opt = CostModel.from_cfg(cfg["costs"], None, "nifty_opt")
        self.fut_slip = float(ins["fut_slip_pts"])
        self.opt_slip = float(ins["opt_slip_rs"])
        self.delta = float(ins["opt_delta"])
        self.min_dte = int(ins["opt_min_dte"])
        self.day_min = float(ins["trading_minutes"])
        self.option_model = str(ins.get("option_model", "bs"))
        self.option_time = str(ins.get("option_time", "session"))
        self.option_itm = float(ins.get("option_itm_pts", 0.0))
        self.option_dir = str(ins.get("option_dir", "buy"))
        self.option_wing = float(ins.get("option_wing_pts", 0.0) or 0.0)

    def futures(self, side: int, entry: float, exit_px: float, slip_mult: float = 1.0) -> dict:
        q = self.lot
        gross = side * (exit_px - entry) * q
        buy, sell = (entry, exit_px) if side > 0 else (exit_px, entry)
        ch = float(self.fut.charges(buy * q, sell * q)["total"])
        slip = 2 * self.fut_slip * slip_mult * q
        return {"gross_rs": gross, "cost_rs": ch + slip, "net_rs": gross - ch - slip}

    @staticmethod
    def atm_premium(spot: float, vix: float, dte_days: float) -> float:
        """Brenner-Subrahmanyam: ATM premium ~ 0.4 * S * sigma * sqrt(T) (old quick estimate)."""
        return 0.4 * spot * (vix / 100.0) * math.sqrt(max(dte_days, 0.25) / 365.0)

    def _option_parts(self, side, entry, exit_px, vix0, vix1, dte, m0, m1):
        side, entry, exit_px, vix0, vix1, dte, m0, m1 = (
            np.asarray(x, dtype=float) for x in (side, entry, exit_px, vix0, vix1, dte, m0, m1))
        ok = np.isfinite(vix0) & np.isfinite(dte) & (dte >= self.min_dte)
        v0 = np.where(ok, vix0, 15.0)
        v1 = np.where(np.isfinite(vix1), vix1, v0)
        d = np.where(ok, dte, 5.0)
        q = self.lot
        if self.option_dir == "sell":
            _, p0, p1, w0, w1 = sell_prices(side, entry, exit_px, v0, v1, d, m0, m1, self.option_time, self.option_wing)
            gross = (p0 - p1) + (w1 - w0)
            ch = np.asarray(self.opt.charges(p1 * q, p0 * q)["total"], dtype=float)
            if self.option_wing > 0:
                ch = ch + np.asarray(self.opt.charges(w0 * q, w1 * q)["total"], dtype=float)
            return ok, gross, p0, ch, (2 if self.option_wing > 0 else 1)
        if self.option_model == "linear":
            p0 = 0.4 * entry * (v0 / 100.0) * np.sqrt(np.maximum(d, 0.25) / 365.0)
            held = np.maximum(m1 - m0, 0.0) / self.day_min
            theta = p0 * (1 - np.sqrt(np.maximum(d - held, 0.25) / np.maximum(d, 0.25)))
            p1 = np.maximum(p0 + self.delta * side * (exit_px - entry) - theta, 0.05)
        else:
            _, p0, p1 = option_prices(side, entry, exit_px, v0, v1, d, m0, m1, self.option_time, self.option_itm)
        ch = np.asarray(self.opt.charges(p0 * q, p1 * q)["total"], dtype=float)
        return ok, p1 - p0, p0, ch, 1

    def option_net(self, side, entry, exit_px, vix0, vix1, dte, m0, m1, slip_mult: float = 1.0):
        """Vectorised. Rupee net of buying the ATM option (call for side +1, put for -1) at `entry`
        (m0 minutes after 09:15, VIX vix0) and selling it at `exit_px` (m1, VIX vix1), after charges
        and slippage. NaN where VIX/DTE are unknown or on expiry day (dte < opt_min_dte).
        Returns (net_rs, premium_at_entry)."""
        ok, gross, p0, ch, legs = self._option_parts(side, entry, exit_px, vix0, vix1, dte, m0, m1)
        q = self.lot
        net = gross * q - ch - 2 * legs * self.opt_slip * slip_mult * q
        return np.where(ok, net, np.nan), np.where(ok, p0, np.nan)

    def option(self, side: int, entry: float, exit_px: float, vix: float, dte: float,
               minutes_held: float, slip_mult: float = 1.0, vix_exit: float | None = None,
               minute_entry: float = 0.0) -> dict:
        """Scalar version of `option_net` (same maths). minute_entry = minutes after 09:15."""
        if not np.isfinite(vix) or not np.isfinite(dte) or dte < self.min_dte:
            return {"gross_rs": np.nan, "cost_rs": np.nan, "net_rs": np.nan, "premium": np.nan}
        v1 = vix if vix_exit is None or not np.isfinite(vix_exit) else vix_exit
        _, g, p0, ch, legs = self._option_parts(side, entry, exit_px, vix, v1, dte, minute_entry,
                                                minute_entry + minutes_held)
        g, p0, ch = float(np.ravel(g)[0]), float(np.ravel(p0)[0]), float(np.ravel(ch)[0])
        q = self.lot
        slip = 2 * legs * self.opt_slip * slip_mult * q
        gross = g * q
        return {"gross_rs": gross, "cost_rs": ch + slip, "net_rs": gross - ch - slip, "premium": p0}


def label_profiles(signals: pd.DataFrame, bars: pd.DataFrame, cfg: dict, slip_mult: float = 1.0) -> pd.DataFrame:
    """signals: index strategy output; bars: Track N rows. One output row per enterable signal,
    with `<profile>_*` columns for every profile in cfg['profiles']."""
    if signals.empty:
        return signals.copy()
    bc = cfg["barriers"]
    costs = FnoCosts(cfg)
    b = bars.sort_values("bar_start").reset_index(drop=True)
    o, h, l, c = (b[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    day = b["date"].to_numpy()
    bs_min = minutes_of_day(b["bar_start"]).to_numpy()
    be_min = minutes_of_day(b["bar_end"]).to_numpy()
    usable = b["usable"].to_numpy(dtype=bool)
    vix = b["nx_vix"].to_numpy(dtype=float) if "nx_vix" in b else np.full(len(b), np.nan)
    dte = b["ctx_days_to_expiry"].to_numpy(dtype=float) if "ctx_days_to_expiry" in b else np.full(len(b), np.nan)
    cutoff, vert = hm_to_min(bc["entry_cutoff"]), hm_to_min(bc["vertical"])
    pos = pd.Series(np.arange(len(b)), index=b["bar_start"])
    r = pos.reindex(signals["bar_start"]).to_numpy()
    rows, keep = [], []
    for i, ri in enumerate(r):
        if not np.isfinite(ri):
            continue
        e = int(ri) + 1
        if e >= len(b) or day[e] != day[int(ri)] or bs_min[e] >= cutoff:
            continue
        s = signals.iloc[i]
        side, stop, entry = int(s["side"]), float(s["stop_price"]), o[e]
        risk = side * (entry - stop)
        if risk <= 0:
            continue
        v = e
        while v + 1 < len(b) and day[v + 1] == day[e] and be_min[v + 1] <= vert:
            v += 1
        seg = slice(e, v + 1)
        rec = {"entry_time": b["bar_start"].iloc[e], "entry_price": entry, "risk_pts": risk,
               "path_ok": bool(usable[seg].all()), "vix_at_entry": vix[e], "dte": dte[e]}
        for name, p in cfg["profiles"].items():
            tgt = None if p.get("rr") is None else entry + side * p["rr"] * risk
            res = resolve_path(side, entry, stop, tgt, o[seg], h[seg], l[seg], c[seg])
            x = e + res["offset"]
            mins = float(be_min[x] - bs_min[e])
            fut = costs.futures(side, entry, res["exit_px"], slip_mult)
            opt = costs.option(side, entry, res["exit_px"], vix[int(ri)], dte[e], mins, slip_mult,
                               vix_exit=vix[x], minute_entry=float(bs_min[e] - SESSION_OPEN_MIN))
            rec.update({f"{name}_reason": res["reason"], f"{name}_exit_price": res["exit_px"],
                        f"{name}_exit_time": b["bar_end"].iloc[x], f"{name}_bars": res["offset"] + 1,
                        f"{name}_pts": side * (res["exit_px"] - entry),
                        f"{name}_mfe_pts": res["mfe"], f"{name}_mae_pts": res["mae"],
                        f"{name}_fut_net_rs": fut["net_rs"], f"{name}_fut_cost_rs": fut["cost_rs"],
                        f"{name}_opt_net_rs": opt["net_rs"], f"{name}_opt_premium": opt["premium"]})
        rows.append(rec)
        keep.append(i)
    out = signals.iloc[keep].reset_index(drop=True)
    return pd.concat([out, pd.DataFrame(rows)], axis=1)
