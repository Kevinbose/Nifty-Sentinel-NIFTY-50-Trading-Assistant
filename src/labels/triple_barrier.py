"""Path-dependent triple-barrier labels for primary signals (Phase 6).

Timeline for a signal on bar t (known at t's close = available_at):
    entry   bar t+1 OPEN (same symbol and session). No next bar, entry bar starting at/after
            `entry_cutoff`, or an entry gap already through the stop -> the event is dropped.
    stop    the strategy's structural stop (already ATR-capped).
    target  entry + side * rr * |entry - stop|   (tp_mode rr)   or entry + side * k * ATR (atr)
    vertical  close of the last bar ending at/before `vertical` (15:10 IST).
Path scan starts with the entry bar itself (its high/low after the open) and walks forward:
    * a later bar that OPENS through the stop fills at that open (gap-through, worse than stop)
    * a later bar that opens through the target fills at the target (no gap windfall)
    * stop and target both inside one bar's [low, high] -> stop (worst case)
Prices are on the adjusted scale; raw rupees = adjusted * ca_cum of that session (constant
within a day), used for exact costs. Net return is computed for a reference notional.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..backtest.costs import CostModel
from ..strategy.base import hm_to_min, minutes_of_day

BAR_COLUMNS = ["symbol", "date", "bar_start", "bar_end", "open", "high", "low", "close", "usable", "ca_cum", "atr_d"]
LABEL_COLUMNS = ["entry_time", "exit_time", "exit_reason", "entry_price", "exit_price", "tp_price", "sl_price",
                 "entry_raw", "exit_raw", "risk_raw", "qty_ref", "gross_ret", "net_ret", "r_multiple_net",
                 "bars_held", "path_ok", "slip_entry_frac", "slip_exit_frac", "entry_bar_range_atr", "y"]


def label_events(signals: pd.DataFrame, bars: pd.DataFrame, cfg: dict,
                 cost_model: CostModel | None = None) -> pd.DataFrame:
    """signals: strategy output; bars: Track B rows (at least BAR_COLUMNS) covering the signal
    sessions. Returns the signals that could be entered, with label columns appended."""
    if signals.empty:
        return signals.assign(**{c: [] for c in LABEL_COLUMNS})
    bc, lc = cfg["barriers"], cfg["labels"]
    cm = cost_model or CostModel.from_cfg(cfg["costs"])
    b = bars[BAR_COLUMNS].sort_values(["symbol", "bar_start"]).reset_index(drop=True)
    n = len(b)
    sym = b["symbol"].to_numpy()
    day = b["date"].to_numpy()
    o, h, l, c = (b[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    usable = b["usable"].to_numpy(dtype=bool)
    cac = b["ca_cum"].to_numpy(dtype=float)
    bs_min = minutes_of_day(b["bar_start"]).to_numpy()
    be_min = minutes_of_day(b["bar_end"]).to_numpy()
    bs_ns = b["bar_start"].astype("int64").to_numpy()
    step_ns = np.median(np.diff(bs_ns[:min(n, 1000)])) if n > 1 else 0
    cutoff, vert = hm_to_min(bc["entry_cutoff"]), hm_to_min(bc["vertical"])
    # last row of each symbol-day whose bar ends at/before the vertical barrier
    idx = pd.Series(np.arange(n, dtype=float)).where(be_min <= vert)
    last_v = idx.groupby([b["symbol"], b["date"]]).transform("max").to_numpy()

    # position of each signal bar
    key = pd.MultiIndex.from_arrays([b["symbol"], b["bar_start"]])
    pos = pd.Series(np.arange(n), index=key)
    sk = pd.MultiIndex.from_arrays([signals["symbol"], signals["bar_start"]])
    r = pos.reindex(sk).to_numpy()

    m = len(signals)
    res = {k: np.full(m, np.nan) for k in ("entry_price", "exit_price", "tp_price", "sl_price", "entry_raw",
                                             "exit_raw", "risk_raw", "bars_held", "slip_entry_frac",
                                             "slip_exit_frac", "entry_bar_range_atr", "e_idx", "x_idx")}
    reason = np.full(m, "", dtype=object)
    path_ok = np.zeros(m, dtype=bool)
    side_a = signals["side"].to_numpy(dtype=int)
    stop_a = signals["stop_price"].to_numpy(dtype=float)
    atr_a = signals["atr_d"].to_numpy(dtype=float)
    keep = np.zeros(m, dtype=bool)

    for i in range(m):
        ri = r[i]
        if not np.isfinite(ri):
            continue
        ri = int(ri)
        e = ri + 1
        if e >= n or sym[e] != sym[ri] or day[e] != day[ri] or bs_min[e] >= cutoff or not np.isfinite(o[e]):
            continue
        side, stop, entry = side_a[i], stop_a[i], o[e]
        if side * (entry - stop) <= 0:                       # gapped through the stop at entry
            continue
        risk = side * (entry - stop)
        tp = entry + side * (bc["rr"] * risk if bc["tp_mode"] == "rr" else bc["tp_atr_mult"] * atr_a[i])
        # last bar of the path: same symbol-day, bar_end <= vertical
        if not np.isfinite(last_v[e]) or last_v[e] < e:
            continue
        v = int(last_v[e])
        sl_hit = (l[e:v + 1] <= stop) if side > 0 else (h[e:v + 1] >= stop)
        tp_hit = (h[e:v + 1] >= tp) if side > 0 else (l[e:v + 1] <= tp)
        any_hit = sl_hit | tp_hit
        if any_hit.any():
            j = int(np.argmax(any_hit))
            x = e + j
            if sl_hit[j]:                                     # stop first, also on ties
                gap = j > 0 and (o[x] <= stop if side > 0 else o[x] >= stop)
                exit_px, why = (o[x] if gap else stop), "sl"
            else:
                exit_px, why = tp, "tp"
        else:
            x, exit_px, why = v, c[v], "vertical"
        seg = slice(e, x + 1)
        contiguous = (x == e) or np.all(np.diff(bs_ns[seg]) == step_ns)
        path_ok[i] = bool(usable[seg].all() and contiguous)
        keep[i] = True
        reason[i] = why
        f = cac[e]
        res["entry_price"][i], res["exit_price"][i] = entry, exit_px
        res["tp_price"][i], res["sl_price"][i] = tp, stop
        res["entry_raw"][i], res["exit_raw"][i], res["risk_raw"][i] = entry * f, exit_px * f, risk * f
        res["bars_held"][i] = x - e + 1
        res["slip_entry_frac"][i] = (h[e] - l[e]) / entry if entry > 0 else np.nan
        res["slip_exit_frac"][i] = (h[x] - l[x]) / exit_px if exit_px > 0 else np.nan
        res["entry_bar_range_atr"][i] = (h[e] - l[e]) / atr_a[i] if atr_a[i] > 0 else np.nan
        res["e_idx"][i], res["x_idx"][i] = e, x

    out = signals.loc[keep].reset_index(drop=True)
    sel = {k: v[keep] for k, v in res.items()}
    e_idx, x_idx = sel.pop("e_idx").astype(int), sel.pop("x_idx").astype(int)
    for k, v in sel.items():
        out[k] = v
    out["slip_entry_frac"] = cm.slip_frac(out["slip_entry_frac"])
    out["slip_exit_frac"] = cm.slip_frac(out["slip_exit_frac"])
    out["exit_reason"] = reason[keep]
    out["path_ok"] = path_ok[keep]
    out["entry_time"] = b["bar_start"].iloc[e_idx].reset_index(drop=True)
    out["exit_time"] = b["bar_end"].iloc[x_idx].reset_index(drop=True)
    side = out["side"].to_numpy()
    out["gross_ret"] = side * (out["exit_price"] / out["entry_price"] - 1)
    qty = np.maximum(np.floor(lc["reference_notional"] / out["entry_raw"]), 1.0)
    pnl = cm.net_pnl(side, qty, out["entry_raw"], out["exit_raw"], out["slip_entry_frac"], out["slip_exit_frac"])
    notional = qty * out["entry_raw"]
    out["qty_ref"] = qty
    out["net_ret"] = pnl["net"] / notional
    out["cost_ret"] = (pnl["charges"] + pnl["slippage"]) / notional
    out["r_multiple_net"] = pnl["net"] / (qty * out["risk_raw"])
    out["y"] = (out["net_ret"] > lc["min_net_return"]).astype(int)
    return out
