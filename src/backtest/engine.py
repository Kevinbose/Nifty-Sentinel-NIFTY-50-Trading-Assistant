"""Portfolio-aware, event-driven intraday backtester (Phase 7).

Input: labelled events (entry/exit already resolved by the triple-barrier path) plus, per event,
the meta-model decision: `take` (bool), `size_mult` (bet size, 1.0 = base risk) and `p`
(calibrated probability, used for ranking). Trades are replayed in time order with real
constraints - finite capital, leverage cap, max open positions, max per sector, max trades per
day, a daily loss circuit-breaker, one open position per symbol, and hard safety filters
(corporate-action ex-dates, broken bar paths, abnormal entry-bar range). When several signals
share an entry bar they are filled in order of calibrated expected value
    EV = p * avg_win_net - (1 - p) * avg_loss_net        (family payoffs from training data).
Quantity = floor(min(equity * risk_per_trade * size_mult / risk_per_share, free notional / price)).
Costs: exact statutory charges on the actual quantity + slippage (x stress multiplier).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .costs import CostModel


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    daily: pd.DataFrame            # date, start_equity, pnl, ret, equity, n_trades
    skipped: pd.Series             # reason -> count
    params: dict


def run_backtest(events: pd.DataFrame, cfg: dict, slip_mult: float = 1.0,
                 cost_model: CostModel | None = None, capital: float | None = None) -> BacktestResult:
    bt = cfg["backtest"]
    cm = cost_model or CostModel.from_cfg(cfg["costs"])
    cap0 = float(capital or bt["capital"])
    ev = events.copy()
    if "take" not in ev:
        ev["take"] = True
    if "size_mult" not in ev:
        ev["size_mult"] = 1.0
    if "ev_score" not in ev:
        ev["ev_score"] = ev.get("p", pd.Series(0.5, index=ev.index))
    ev = ev[ev["take"].astype(bool) & (ev["size_mult"] > 0)]
    ev = ev.sort_values(["entry_time", "ev_score", "symbol"], ascending=[True, False, True])

    skipped: dict[str, int] = {}

    def skip(r: str) -> None:
        skipped[r] = skipped.get(r, 0) + 1

    equity = cap0
    open_pos: list[dict] = []
    trades: list[dict] = []
    day, day_start, day_pnl, day_trades, halted = None, cap0, 0.0, 0, False
    daily_rows: list[dict] = []

    def close_until(t) -> None:
        nonlocal equity, day_pnl
        still = []
        for p in sorted(open_pos, key=lambda z: z["exit_time"]):
            if t is None or p["exit_time"] <= t:
                equity += p["net"]
                day_pnl += p["net"]
            else:
                still.append(p)
        open_pos[:] = still

    for t, grp in ev.groupby("entry_time", sort=True):
        d = pd.Timestamp(t).normalize()
        if day is None or d != day:
            close_until(None)                       # intraday: everything is flat by the vertical
            if day is not None:
                daily_rows.append({"date": day.tz_localize(None), "start_equity": day_start, "pnl": day_pnl,
                                   "n_trades": day_trades})
            day, day_start, day_pnl, day_trades, halted = d, equity, 0.0, 0, False
        close_until(t)
        if not halted and day_pnl <= -bt["daily_loss_limit"] * day_start:
            halted = True
        for r in grp.itertuples(index=False):
            if halted:
                skip("daily_loss_halt"); continue
            if bt.get("block_ca_exdates", True) and bool(getattr(r, "ca_block", False)):
                skip("ca_exdate"); continue
            if not bool(getattr(r, "path_ok", True)):
                skip("bad_bars"); continue
            rng = getattr(r, "entry_bar_range_atr", np.nan)
            if np.isfinite(rng) and rng > bt["max_entry_bar_range_atr"]:
                skip("entry_bar_range"); continue
            if day_trades >= bt["max_trades_per_day"]:
                skip("max_trades_day"); continue
            if len(open_pos) >= bt["max_positions"]:
                skip("max_positions"); continue
            if any(p["symbol"] == r.symbol for p in open_pos):
                skip("symbol_open"); continue
            if sum(p["sector"] == r.sector for p in open_pos) >= bt["max_per_sector"]:
                skip("sector_cap"); continue
            used = sum(p["notional"] for p in open_pos)
            free = max(equity * bt["leverage"] - used, 0.0)
            risk_budget = equity * bt["risk_per_trade"] * float(r.size_mult)
            qty = np.floor(min(risk_budget / r.risk_raw, free / r.entry_raw)) if r.risk_raw > 0 else 0
            if qty < 1:
                skip("no_capital"); continue
            pn = cm.net_pnl(r.side, qty, r.entry_raw, r.exit_raw, r.slip_entry_frac, r.slip_exit_frac, slip_mult)
            pos = {"symbol": r.symbol, "sector": r.sector, "exit_time": r.exit_time,
                   "notional": qty * r.entry_raw, "net": float(pn["net"])}
            open_pos.append(pos)
            day_trades += 1
            trades.append({
                "symbol": r.symbol, "date": d.tz_localize(None), "strategy_id": r.strategy_id, "family": r.family,
                "side": r.side, "sector": r.sector, "entry_time": r.entry_time, "exit_time": r.exit_time,
                "exit_reason": r.exit_reason, "qty": qty, "entry_raw": r.entry_raw, "exit_raw": r.exit_raw,
                "notional": qty * r.entry_raw, "risk_rs": qty * r.risk_raw, "size_mult": r.size_mult,
                "p": getattr(r, "p", np.nan), "gross": float(pn["gross"]), "charges": float(pn["charges"]),
                "slippage": float(pn["slippage"]), "net": float(pn["net"]),
                "r_net": float(pn["net"]) / (qty * r.risk_raw), "vix_pct": getattr(r, "vix_pct", np.nan),
                "equity_before": equity,
            })
    close_until(None)
    if day is not None:
        daily_rows.append({"date": day.tz_localize(None), "start_equity": day_start, "pnl": day_pnl, "n_trades": day_trades})
    daily = pd.DataFrame(daily_rows, columns=["date", "start_equity", "pnl", "n_trades"])
    daily["ret"] = daily["pnl"] / daily["start_equity"]
    daily["equity"] = cap0 + daily["pnl"].cumsum()
    return BacktestResult(trades=pd.DataFrame(trades), daily=daily, skipped=pd.Series(skipped, dtype=int),
                          params={"capital": cap0, "slip_mult": slip_mult, **bt})


def calendar_daily(res: BacktestResult, days: pd.DatetimeIndex) -> pd.Series:
    """Daily returns on every trading day of the evaluated period (0 on no-trade days)."""
    r = res.daily.set_index("date")["ret"] if len(res.daily) else pd.Series(dtype=float)
    return r.reindex(pd.DatetimeIndex(days).tz_localize(None) if getattr(days, "tz", None) else days).fillna(0.0)
