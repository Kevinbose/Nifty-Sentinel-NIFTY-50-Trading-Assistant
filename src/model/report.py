"""reports/model_report.md from the results dict of src.model.train.run()."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest import metrics as M
from ..common.config import PATHS


def _f(x, nd=3, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    return f"{100 * x:.{nd - 1}f}%" if pct else f"{x:,.{nd}f}"


def _md(df: pd.DataFrame, nd: int = 3) -> str:
    if df is None or len(df) == 0:
        return "_(empty)_\n"
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "n/a" if not np.isfinite(v) else f"{v:,.{nd}f}")
    return d.to_markdown(index=False) + "\n"


def _ladder_table(ladder: dict) -> pd.DataFrame:
    rows = []
    for name, e in ladder.items():
        bt = e["bt"]
        rows.append({"level": name, "auc": e.get("auc", np.nan), "logloss": e.get("logloss", np.nan),
                     "brier": e.get("brier", np.nan), "signals_taken": e["n_taken"],
                     "exp_net_bps/trade": 1e4 * e["exp_net_taken"], "bt_trades": bt["trades"],
                     "net_pnl_rs": bt.get("net_pnl", 0.0), "costs_rs": bt.get("costs", 0.0),
                     "total_ret": bt["total_return"], "sharpe": bt["sharpe"], "max_dd": bt["max_dd"],
                     "profit_factor": bt.get("profit_factor", np.nan)})
    return pd.DataFrame(rows)


def _summary_table(s: dict) -> pd.DataFrame:
    keys = ["days", "trades", "total_return", "cagr", "sharpe", "sortino", "calmar", "max_dd", "max_dd_days",
            "net_pnl", "gross_pnl", "costs", "cost_drag_of_gross_wins", "win_rate", "avg_win", "avg_loss",
            "profit_factor", "expectancy_rs", "expectancy_r", "turnover_x_capital_per_yr", "psr"]
    return pd.DataFrame([{"metric": k, "value": s.get(k, np.nan)} for k in keys])


def write_report(R: dict, cfg: dict) -> Path:
    L = []
    w = L.append
    w("# Model report (Phases 5-9: strategies, labels, costs, backtest, meta-model)\n")
    w(f"Run `{R['run_id']}` | config sha256 `{R['config_hash'][:16]}...` | bundle `models/{Path(R['bundle_dir']).name}` | "
      f"{R['elapsed_s']:.0f}s\n")
    if R["prototype"]:
        w(f"> **PROTOTYPE MODE - {R['n_days']} trading days (< {cfg['data']['prototype_min_days']}).** "
          "This run verifies code, schema, leakage controls, costs and live parity. It is NOT evidence of an "
          "edge. With this little data: walk-forward folds hold ~"
          f"{R['oof_days'][2] // cfg['model']['cv']['n_folds']} days each, the holdout has "
          f"{R['hold_days'][2] if R['hold_days'] else 0} days, CPCV groups are a handful of days, and "
          "PSR / DSR / PBO / CPCV path Sharpes have very wide error bars. Re-run after the 3-year SmartAPI "
          "backfill (`python -m src.run_all --train`) before drawing any trading conclusion.\n")
    w("## 1. Data and protocol\n")
    w(f"* Events (primary signals that could be entered): **{R['n_events']:,}** over {R['n_days']} sessions; "
      f"{R['n_features']} candidate features (pruned inside each fold).\n"
      f"* Dev {R['dev_days'][0]} -> {R['dev_days'][1]} ({R['dev_days'][2]} days); locked holdout "
      f"{R['hold_days'][0] if R['hold_days'] else '-'} -> {R['hold_days'][1] if R['hold_days'] else '-'} "
      f"({R['hold_days'][2] if R['hold_days'] else 0} days), scored once.\n"
      f"* Walk-forward OOF period {R['oof_days'][0]} -> {R['oof_days'][1]} ({R['oof_days'][2]} days); "
      f"fold sizes (train events, test events): {R['folds']}.\n"
      f"* Entry = next bar open; barriers: stop = structural (capped {cfg['stops']['min_atr']}-{cfg['stops']['max_atr']} ATR), "
      f"target = {cfg['barriers']['rr']}R, vertical {cfg['barriers']['vertical']} IST; same-bar tie = stop. "
      f"Label y = 1 iff net return after Zerodha charges + {cfg['costs']['slippage']['base_bps']} bps/leg slippage "
      f"(+{cfg['costs']['slippage']['range_frac']} x bar range) on Rs {cfg['labels']['reference_notional']:,} > 0.\n"
      f"* Mean label uniqueness (AFML 4.4): {R['mean_uniqueness']:.3f}. Exit mix: "
      + ", ".join(f"{k} {100 * v:.0f}%" for k, v in R["exit_reasons"].items()) + "\n")
    eb = R["events_by_strategy"].copy()
    eb["side"] = eb["side"].map({1: "long", -1: "short"})
    eb["net"] = 1e4 * eb["net"]
    eb = eb.rename(columns={"hit": "label_rate", "net": "mean_net_bps"})
    w("\nPrimary signals (every one taken, before any portfolio constraint):\n\n" + _md(eb, 3))

    w("\n## 2. Model ladder (identical purged walk-forward folds, out-of-fold)\n")
    w("AUC / log-loss / Brier on raw model probabilities; `exp_net_bps/trade` = mean net return of the signals the "
      "policy takes (label level, no portfolio limits); backtest columns = portfolio simulation with capital, "
      f"leverage {cfg['backtest']['leverage']}x, max {cfg['backtest']['max_positions']} positions, sector cap, "
      "daily loss halt.\n\n")
    w(_md(_ladder_table(R["ladder"]), 4))
    if not R["lgbm_beats_logistic"]:
        w("\n> **FLAG: LightGBM does not beat the L2-logistic baseline out of sample after costs** "
          "(log-loss and net P&L). Prefer the simpler model until the full dataset says otherwise.\n")
    w(f"\nProduction model chosen by OOF log-loss on dev only: **{R['production_choice']}**. "
      f"Best LightGBM params: `{R['best_params']}`\n")
    w("\nLightGBM random search (each row is one logged trial):\n\n" + _md(R["search"], 4))

    lb = R["ladder"]["L2 LightGBM pooled"]
    tr = lb["res"].trades
    w("\n## 3. Best pooled LightGBM policy - OOF backtest detail\n")
    w(_md(_summary_table(lb["bt"]), 4))
    if len(tr):
        t = tr.copy()
        t["side"] = t["side"].map({1: "long", -1: "short"})
        t["year"] = pd.to_datetime(t["date"]).dt.year
        t["vix_regime"] = M.vix_regime(t["vix_pct"], cfg["backtest"]["vix_regime_bins"])
        for by in ("side", "strategy_id", "year", "vix_regime"):
            b = M.breakdown(t, by).reset_index()
            w(f"\nBy {by}:\n\n" + _md(b, 2))
    w(f"\nLong vs short: {lb.get('n_taken_long', 0)} long signals taken (mean net "
      f"{_f(1e4 * lb.get('exp_net_taken_long', np.nan), 1)} bps), {lb.get('n_taken_short', 0)} short "
      f"(mean net {_f(1e4 * lb.get('exp_net_taken_short', np.nan), 1)} bps). Thresholds per fold (inner-slice optimised):\n\n"
      + _md(pd.DataFrame(R["thresholds"]), 2))
    sk = lb["res"].skipped
    if len(sk):
        w("\nSignals the portfolio could not take: " + ", ".join(f"{k} {v}" for k, v in sk.items()) + "\n")

    w("\n## 4. Slippage stress (OOF period)\n\n" + _md(R["stress"], 2))
    w("\n## 5. Calibration (fitted on each fold's inner slice, scored on the outer test fold)\n\n"
      + _md(R["calibration"], 4) + "\nReliability of the production calibrator (OOF):\n\n" + _md(R["reliability"], 3))
    w("\n## 6. Bet sizing (same OOF probabilities and thresholds)\n\n" + _md(R["sizing"], 3))
    w("\n## 7. Feature-group ablation (cumulative, best params)\n\n" + _md(R["ablation"], 4))
    st = R["symbol_test"]
    w(f"\nSymbol-ID test: without symbol log-loss {_f(st['without']['logloss'], 4)} / net P&L "
      f"{_f(st['without']['bt'].get('net_pnl', 0.0), 0)}; with symbol log-loss {_f(st['with']['logloss'], 4)} / net P&L "
      f"{_f(st['with']['bt'].get('net_pnl', 0.0), 0)}. A gain only with the symbol ID means stock memorisation. "
      f"Symbols with >= {cfg['model']['features']['symbol_min_count']} dev events (the rest share one 'rare' level): "
      f"{st['qualified']}" + (" - the test is vacuous until there is more data." if st["qualified"] == 0 else ".") + "\n")
    w("\n## 8. Feature importance (out-of-fold)\n")
    mda = R["mda"].head(15).rename("logloss_increase").reset_index().rename(columns={"index": "cluster"})
    w("Clustered MDA (permute each correlated cluster jointly on the test fold; > 0 = useful):\n\n" + _md(mda, 5))
    sh = R["shap"].head(15).rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"})
    w("\nTreeSHAP mean |contribution| (log-odds):\n\n" + _md(sh, 4))
    w(f"\nCollinearity pruning on the production fit dropped {len(R['pruned'])} features "
      f"(|rho| > {cfg['model']['preprocess']['corr_threshold']}), e.g. "
      + ", ".join(f"{k}->{v}" for k, v in list(R["pruned"].items())[:8]) + ".\n")

    w("\n## 9. Robustness: CPCV, PSR, DSR, PBO\n")
    if len(R["cpcv"]):
        c = R["cpcv"]
        w(f"CPCV({cfg['model']['cpcv']['n_groups']}, {cfg['model']['cpcv']['k_test']}) -> {len(c)} full OOS paths. "
          f"Path Sharpe mean {c['sharpe'].mean():.2f}, min {c['sharpe'].min():.2f}, max {c['sharpe'].max():.2f} "
          f"(take-all baseline {c['L0_sharpe'].iloc[0]:.2f}).\n\n" + _md(c, 3))
    else:
        w(f"CPCV not run: {R.get('cpcv_error', 'n/a')}\n")
    rb = R["robust"]
    w(f"\n* Cumulative trials in `reports/experiment_registry.jsonl`: **{rb['n_trials_cumulative']}**; "
      f"expected max daily SR under the null SR* = {_f(rb['sr_star_daily'], 4)}.\n"
      f"* PSR (P[SR > 0]) of the best OOF policy: {_f(rb['psr'], 3)}; **DSR** (P[SR > SR*]): {_f(rb['dsr'], 3)}.\n"
      f"* PBO across the LightGBM search (CSCV, {rb['pbo']['n_combos']} combinations): {_f(rb['pbo']['pbo'], 3)} "
      "(> 0.5 = the in-sample winner is usually below median out of sample).\n")

    w("\n## 10. Locked holdout (scored once with the production bundle)\n")
    if R["holdout"]:
        h = R["holdout"]
        w(_md(_ladder_table({"L0 all signals": h["L0"], f"production ({R['production_choice']})": h["model"]}), 4))
    else:
        w("No holdout days.\n")
    w("\n## 11. Reading this report\n")
    w("* The model only filters and sizes the four primary strategies; L0 is the honest benchmark.\n"
      "* Trust order: holdout and CPCV path distribution > walk-forward OOF > anything in-sample.\n"
      "* A positive OOF/holdout result is a candidate for paper trading, not for capital: the DSR must stay high as "
      "trials accumulate, and the 3-year run must agree.\n")
    path = PATHS.reports / "model_report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
