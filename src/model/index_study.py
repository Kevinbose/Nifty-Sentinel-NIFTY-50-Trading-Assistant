"""Decision point 1: do the index rules make money ON THEIR OWN (no model), after costs?

    .venv/Scripts/python -m src.model.index_study      # -> reports/index_rules_study.md

Every rule x payoff profile is evaluated on the DEV period only (first 80% of days). The locked
holdout (last 20%) is shown only for combinations that pass on dev, so the choice cannot be fitted
to it. Results are in index points per trade and in rupees for 1 lot of futures / an ATM option.

"Win %" alone means little: a small target and a wide stop win often and still lose money. So each
row also shows the break-even win % (avg loss / (avg win + avg loss)) and the edge = win % minus
break-even %. A rule passes when its mean net futures P&L stays positive at 2x slippage with at
least `min_trades` dev trades.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..common.config import PATHS
from ..labels.profiles import label_profiles
from ..strategy import generate_signals, model_cfg

log = logging.getLogger("index_study")
MIN_TRADES = 100


def load_track_n(cfg: dict) -> pd.DataFrame:
    tn = pd.read_parquet(PATHS.features / cfg["data"]["track"])
    return tn.sort_values("bar_start").reset_index(drop=True)


def build_index_events(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or model_cfg("index.yaml")
    tn = load_track_n(cfg)
    sig = generate_signals(tn, cfg)
    ev = label_profiles(sig, tn, cfg)
    ev2 = label_profiles(sig, tn, cfg, slip_mult=2.0)
    for p in cfg["profiles"]:
        ev[f"{p}_fut_net_rs_2x"] = ev2[f"{p}_fut_net_rs"].values
    # model features: the signal bar's Track N row
    feat = tn.drop(columns=["open", "high", "low", "close"]).rename(columns={"available_at": "signal_time"})
    ev = ev.merge(feat.drop(columns=["date", "symbol", "bar_end"]), on=["bar_start", "signal_time"],
                  how="left", suffixes=("", "_f"))
    out = PATHS.features.parent / "model" / cfg["data"]["events_file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(out, index=False)
    log.info("%d index events -> %s", len(ev), out)
    return ev


def stats(df: pd.DataFrame, p: str, lot: int) -> dict:
    net = df[f"{p}_fut_net_rs"] / lot                       # net points per unit after costs
    win, loss = net[net > 0], -net[net <= 0]
    wr = len(win) / len(net) if len(net) else np.nan
    aw, al = (win.mean() if len(win) else 0.0), (loss.mean() if len(loss) else 0.0)
    be = al / (aw + al) if (aw + al) > 0 else np.nan
    sd = net.std(ddof=1)
    opt = df[f"{p}_opt_net_rs"].dropna()
    return {"n": len(net), "win_%": 100 * wr, "breakeven_%": 100 * be, "edge_pp": 100 * (wr - be),
            "avg_win_pts": aw, "avg_loss_pts": al, "gross_pts": df[f"{p}_pts"].mean(),
            "net_pts": net.mean(), "t_stat": net.mean() / (sd / np.sqrt(len(net))) if len(net) > 1 and sd > 0 else np.nan,
            "net_pts_2x": (df[f"{p}_fut_net_rs_2x"] / lot).mean(),
            "fut_rs_per_lot": df[f"{p}_fut_net_rs"].mean(), "opt_rs_per_lot": opt.mean() if len(opt) else np.nan,
            "mfe_pts": df[f"{p}_mfe_pts"].mean(), "mae_pts": df[f"{p}_mae_pts"].mean()}


def table(ev: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    lot = int(cfg["instrument"]["lot_size"]) * int(cfg["instrument"].get("lots", 1))
    rows = []
    for p in cfg["profiles"]:
        for sid, g in list(ev.groupby("strategy_id")) + [("ALL", ev)]:
            for side_name, gg in [("both", g), ("long", g[g.side > 0]), ("short", g[g.side < 0])]:
                if len(gg) < 10:
                    continue
                rows.append({"profile": p, "rule": sid, "side": side_name, **stats(gg, p, lot)})
    t = pd.DataFrame(rows)
    t["pass"] = (t["n"] >= MIN_TRADES) & (t["net_pts_2x"] > 0)
    return t


def fmt(t: pd.DataFrame) -> str:
    cols = ["profile", "rule", "side", "n", "win_%", "breakeven_%", "edge_pp", "avg_win_pts", "avg_loss_pts",
            "gross_pts", "net_pts", "t_stat", "net_pts_2x", "fut_rs_per_lot", "opt_rs_per_lot", "pass"]
    return t[cols].to_markdown(index=False, floatfmt=".1f")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = model_cfg("index.yaml")
    ev = build_index_events(cfg)
    ev = ev[ev["path_ok"]].copy()
    days = np.sort(ev["date"].unique())
    all_days = np.sort(load_track_n(cfg)["date"].unique())
    cut = all_days[int(len(all_days) * (1 - cfg["model"]["holdout_frac"]))]
    dev, hold = ev[ev["date"] < cut], ev[ev["date"] >= cut]
    td = table(dev, cfg)
    passed = td[td["pass"] & (td["side"] == "both") & (td["rule"] != "ALL")]
    lines = ["# Nifty index rules study (decision point 1)", "",
             f"Events: {len(ev):,} on {len(days)} days with a signal. Dev {pd.Timestamp(all_days[0]).date()} → "
             f"{pd.Timestamp(cut).date()} ({len(dev):,} trades); holdout from {pd.Timestamp(cut).date()} "
             f"({len(hold):,} trades, opened only for rules that pass on dev).", "",
             f"Costs: 1 lot ({cfg['instrument']['lot_size']}) Nifty futures with Zerodha charges "
             f"+ {cfg['instrument']['fut_slip_pts']} pt slippage per leg; options = ATM buy, delta "
             f"{cfg['instrument']['opt_delta']}, premium from VIX and days to expiry, minus time decay, "
             "skipped on expiry day. Win = net futures P&L > 0.", "",
             f"Trials in this study: {td[(td.rule != 'ALL') & (td.side == 'both')].shape[0]} "
             "(rule x profile). With this many tries, one or two rows looking good by luck is expected.", "",
             "## Dev period: all rules, sides together", "",
             fmt(td[td["side"] == "both"]), "",
             "## Dev period: by side", "",
             fmt(td[td["side"] != "both"]), ""]
    if len(passed):
        th = table(hold, cfg)
        keep = th.merge(passed[["profile", "rule"]], on=["profile", "rule"])
        lines += ["## Holdout for the rules that passed on dev", "", fmt(keep[keep["side"] == "both"]), ""]
    else:
        lines += ["## Holdout", "", "Not opened: no rule x profile passed on dev "
                  f"(needs >= {MIN_TRADES} trades and positive mean net futures P&L at 2x slippage).", ""]
    out = PATHS.reports / "index_rules_study.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    log.info("wrote %s; %d dev combos passed", out, len(passed))
    print(td[(td.side == "both")][["profile", "rule", "n", "win_%", "breakeven_%", "edge_pp", "gross_pts",
                                    "net_pts", "t_stat", "net_pts_2x", "opt_rs_per_lot", "pass"]]
          .to_string(index=False, float_format=lambda x: f"{x:.1f}"))


if __name__ == "__main__":
    main()
