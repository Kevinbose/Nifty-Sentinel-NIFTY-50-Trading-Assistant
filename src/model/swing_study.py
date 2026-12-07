"""Multi-day (swing) rules on the Nifty index, daily bars since 2008.

    .venv/Scripts/python -m src.model.swing_study      # -> reports/index_swing_study.md

Each rule x hold is one trial. Trades never overlap within a rule (a new signal is ignored while a
trade is open). The "every day" baseline (long N days from every open) shows how much of a long
rule's result is just Nifty's upward drift: a long rule must beat it, not just be positive.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..common.config import PATHS
from ..labels.profiles import FnoCosts
from ..strategy import model_cfg

log = logging.getLogger("swing")


def daily_index(start: str) -> pd.DataFrame:
    d = pd.read_parquet(PATHS.processed / "daily_prices.parquet", filters=[("symbol", "==", "NIFTY50")])
    d = d.sort_values("date").reset_index(drop=True)
    c = d["close"]
    d["ema20"] = c.ewm(span=20, adjust=False).mean()
    d["ema50"] = c.ewm(span=50, adjust=False).mean()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - c.shift()).abs(), (d["low"] - c.shift()).abs()], axis=1).max(axis=1)
    d["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d["hi20"] = d["high"].rolling(20).max().shift(1)
    d["lo20"] = d["low"].rolling(20).min().shift(1)
    rng = d["high"] - d["low"]
    d["nr7"] = rng <= rng.rolling(7).min()
    d["clv"] = ((c - d["low"]) / rng.replace(0, np.nan)).fillna(0.5)
    return d[d["date"] >= start].reset_index(drop=True)


def signals(d: pd.DataFrame, rule: str) -> np.ndarray:
    c = d["close"]
    m = {"pullback_long": (c > d["ema50"]) & (c < d["ema20"]),
         "rally_short": (c < d["ema50"]) & (c > d["ema20"]),
         "breakout20_long": c > d["hi20"],
         "breakdown20_short": c < d["lo20"],
         "nr7_long": d["nr7"] & (d["clv"] >= 0.5) & (c > d["ema50"]),
         "nr7_short": d["nr7"] & (d["clv"] < 0.5) & (c < d["ema50"]),
         "every_day": pd.Series(True, index=d.index)}[rule]
    return m.fillna(False).to_numpy()


def trades(d: pd.DataFrame, sig: np.ndarray, side: int, hold: int, stop_atr: float | None,
           costs: FnoCosts, slip_mult: float = 1.0) -> pd.DataFrame:
    o, h, l, c, atr = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "atr14"))
    out, busy_until = [], -1
    for i in np.flatnonzero(sig):
        e = i + 1
        if e <= busy_until or e + hold - 1 >= len(d):
            continue
        entry = o[e]
        stop = entry - side * stop_atr * atr[i] if stop_atr else None
        x, px, why = e + hold - 1, c[e + hold - 1], "time"
        if stop is not None:
            for j in range(e, e + hold):
                if (l[j] <= stop) if side > 0 else (h[j] >= stop):
                    gap = j > e and ((o[j] <= stop) if side > 0 else (o[j] >= stop))
                    x, px, why = j, (o[j] if gap else stop), "stop"
                    break
        f = costs.futures(side, entry, px, slip_mult)
        out.append({"date": d["date"].iloc[i], "entry": entry, "exit": px, "reason": why, "days": x - e + 1,
                    "pts": side * (px - entry), "net_pts": f["net_rs"] / costs.lot, "net_rs": f["net_rs"],
                    "net_pct": f["net_rs"] / (entry * costs.lot) * 100})
        busy_until = x
    return pd.DataFrame(out)


def summarize(t: pd.DataFrame, t2: pd.DataFrame) -> dict:
    if t.empty:
        return {"n": 0}
    net = t["net_pct"]
    win, loss = net[net > 0], -net[net <= 0]
    wr = len(win) / len(net)
    be = loss.mean() / (win.mean() + loss.mean()) if len(win) and len(loss) else np.nan
    yearly = t.groupby(pd.to_datetime(t["date"]).dt.year)["net_pct"].sum()
    return {"n": len(t), "win_%": 100 * wr, "breakeven_%": 100 * be, "edge_pp": 100 * (wr - be),
            "net_pct": net.mean(), "net_pts": t["net_pts"].mean(),
            "t_stat": net.mean() / (net.std(ddof=1) / np.sqrt(len(net))) if len(net) > 2 else np.nan,
            "net_pct_2x": t2["net_pct"].mean(), "rs_per_lot": t["net_rs"].mean(),
            "pos_years_%": 100 * (yearly > 0).mean(), "stops_%": 100 * (t["reason"] == "stop").mean()}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = model_cfg("index.yaml")
    sw = cfg["swing"]
    costs = FnoCosts(cfg)
    d = daily_index(sw["start"])
    cut = d["date"].iloc[int(len(d) * (1 - cfg["model"]["holdout_frac"]))]
    rows, hold_rows = [], []
    side_of = {"long": 1, "short": -1}
    for hold in sw["holds"]:
        base = {}
        for side in (1, -1):
            t = trades(d, signals(d, "every_day"), side, hold, sw["stop_atr"], costs)
            base[side] = t[t["date"] < cut]["net_pct"].mean()
        for rule, rc in sw["rules"].items():
            side = side_of[rc["side"]]
            t = trades(d, signals(d, rule), side, hold, sw["stop_atr"], costs)
            t2 = trades(d, signals(d, rule), side, hold, sw["stop_atr"], costs, slip_mult=2.0)
            dev, dev2 = t[t["date"] < cut], t2[t2["date"] < cut]
            s = {"rule": rule, "hold_days": hold, **summarize(dev, dev2), "baseline_net_pct": base[side]}
            s["beats_baseline"] = s.get("net_pct", np.nan) > base[side]
            s["pass"] = (s["n"] >= sw["min_trades"]) and s["net_pct_2x"] > 0 and s["t_stat"] > 2.0 and s["beats_baseline"]
            rows.append(s)
            if s["pass"]:
                ho, ho2 = t[t["date"] >= cut], t2[t2["date"] >= cut]
                hold_rows.append({"rule": rule, "hold_days": hold, **summarize(ho, ho2)})
    td = pd.DataFrame(rows)
    k = len(td)
    t_needed = float(np.sqrt(2 * np.log(k)))
    cols = ["rule", "hold_days", "n", "win_%", "breakeven_%", "edge_pp", "net_pct", "net_pts", "t_stat",
            "net_pct_2x", "rs_per_lot", "pos_years_%", "stops_%", "baseline_net_pct", "beats_baseline", "pass"]
    lines = ["# Nifty swing rules study (1-10 day holds)", "",
             f"Daily Nifty {d['date'].iloc[0].date()} → {d['date'].iloc[-1].date()}. Dev before {cut.date()}, "
             f"holdout from {cut.date()} (opened only for rules that pass on dev).", "",
             f"Costs: 1 lot Nifty futures (Zerodha charges at the entry price + {cfg['instrument']['fut_slip_pts']} pt "
             f"slippage per leg); stop {sw['stop_atr']} x ATR14; rollover cost ignored. `net_pct` = net return per "
             "trade on the contract value, in %.", "",
             f"Pass on dev = >= {sw['min_trades']} trades, positive at 2x slippage, t > 2 and better than the "
             f"'every day' baseline for that side. {k} trials, so ~{t_needed:.1f} is the t a pure-luck best "
             "row would reach; treat t between 2 and that with caution.", "",
             "## Dev", "", td[cols].to_markdown(index=False, floatfmt=".2f"), ""]
    if hold_rows:
        lines += ["## Holdout (rules that passed on dev)", "",
                  pd.DataFrame(hold_rows).to_markdown(index=False, floatfmt=".2f"), ""]
    else:
        lines += ["## Holdout", "", "Not opened: no rule passed on dev.", ""]
    (PATHS.reports / "index_swing_study.md").write_text("\n".join(lines), encoding="utf-8")
    print(td[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if hold_rows:
        print("\nHOLDOUT\n" + pd.DataFrame(hold_rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\ntrials={k}, luck t~{t_needed:.2f}")


if __name__ == "__main__":
    main()
