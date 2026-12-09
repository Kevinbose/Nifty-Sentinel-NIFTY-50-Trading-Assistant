"""Frequency study: can the bar-level model give about N trades a day that make money after costs?

    .venv/Scripts/python -m src.model.bar_model --study frequency
        -> reports/index_frequency_study.md, docs/images/frequency_frontier.png
           (and, only if a configuration passes every gate incl. the one-time holdout:
            models/index_m/<run>/bundle.pkl + LATEST + models/index/gate_status.json)

Design (fixed before any result; see Trading_Plan.md "Frequency study"):
  * every payoff profile in bar_model.profiles (9 small-move + 9 bigger-move, held to 15:10)
  * every trade rate in bar_model.rates (cut-offs set on the last 25% of each TRAINING window)
  * one open trade at a time (a trader holds one position)
  * option P&L by Black-Scholes repricing (FnoCosts.option_net), futures shown alongside
  * dev days only for the search; 3-fold walk-forward per profile; luck baseline = random entries on
    the same days at the same rate (20 draws); finalists also get a shuffled-outcome training null
  * finalists (best 3 by option Rs/trade with >= 0.5 trades/day): 5-fold walk-forward, CPCV,
    deflated Sharpe over EVERY configuration ever tried (models/index_m/trials.json), PBO across
    all configurations; holdout opened once, only for a finalist that passes everything else
"""
from __future__ import annotations

import json
import logging
import pickle
import time

import numpy as np
import pandas as pd

from ..backtest import metrics as M
from ..common.config import PATHS
from ..labels.bar_labels import profiles_cfg
from .bar_model import (BUNDLE_DIR, GATE_FILE, _clean, build_dataset, cpcv_paths, daily, evaluate, fit_pair,
                        flat_only, score, select_signals, trade_stats, trades_from, walk_forward)
from .gates import evaluate_gates

log = logging.getLogger("bar_frequency")
LEDGER = BUNDLE_DIR / "trials.json"
CHART = PATHS.reports.parent / "docs" / "images" / "frequency_frontier.png"
REPORT = PATHS.reports / "index_frequency_study.md"


def out_paths(variant: str):
    """Report + chart per study variant ('base' keeps the original names), so runs don't overwrite."""
    if variant == "base":
        return REPORT, CHART
    return (REPORT.with_name(f"{REPORT.stem}_{variant}.md"), CHART.with_name(f"{CHART.stem}_{variant}.png"))


def ledger_load() -> dict:
    return json.loads(LEDGER.read_text(encoding="utf-8")) if LEDGER.exists() else {}


def ledger_save(d: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(d, indent=1), encoding="utf-8")


def split_dev(ds: pd.DataFrame, cfg: dict):
    days = np.sort(ds["date"].unique())
    cut = pd.Timestamp(days[int(len(days) * (1 - cfg["model"]["holdout_frac"]))])
    m = (ds["date"] < cut).to_numpy()
    return cut, ds[m].reset_index(drop=True), ds[~m].reset_index(drop=True)


def random_null(t: pd.DataFrame, dev: pd.DataFrame, prof: str, by_day: dict, n_rep: int = 20, seed: int = 11) -> dict:
    """Luck at the same rate: on each day the model traded, the same number of random bars with a
    random side (same profile, same costs). Returns mean win %, mean Rs/trade and the 95th
    percentile of Rs/trade over the draws."""
    if not len(t):
        return {"rand_win_%": np.nan, "rand_net_rs": np.nan, "rand_net_p95": np.nan}
    rng = np.random.default_rng(seed)
    counts = t.groupby("date").size()
    wins, nets = [], []
    for _ in range(n_rep):
        rows, sides = [], []
        for d, c in counts.items():
            idx = by_day.get(pd.Timestamp(d))
            if idx is None or not len(idx):
                continue
            pick = rng.choice(idx, size=min(int(c), len(idx)), replace=False)
            rows.extend(pick)
            sides.extend(rng.choice([1, -1], size=len(pick)))
        tt = trades_from(pd.DataFrame({"row": rows, "side": sides, "p": 0.0}), dev, prof)
        wins.append(100 * float((tt["net"] > 0).mean()))
        nets.append(float(tt["net"].mean()))
    return {"rand_win_%": float(np.mean(wins)), "rand_net_rs": float(np.mean(nets)),
            "rand_net_p95": float(np.percentile(nets, 95))}


def run_study(cfg: dict, variant: str = "base", profiles: list[str] | None = None, finalists: int = 3) -> dict:
    t0 = time.time()
    bm, g = cfg["bar_model"], cfg.get("gates") or {}
    rates = [float(r) for r in bm["rates"]]
    ds, feats = build_dataset(cfg)
    cut, dev, hold = split_dev(ds, cfg)
    Xd, Xh = dev[feats].astype("float32"), hold[feats].astype("float32")
    pc = profiles_cfg(cfg)
    names = profiles or list(pc)
    by_day = {pd.Timestamp(d): g.index.to_numpy() for d, g in dev.groupby("date")}
    rows, mat = [], {}
    for prof in names:
        oof = walk_forward(dev, Xd, prof, cfg, feats, bm["select_folds"], rates=rates)
        odays = np.sort(oof["date"].unique())
        for r in rates:
            t, st = evaluate(oof, dev, prof, cfg, rate=r)
            rn = random_null(t, dev, prof, by_day)
            key = f"{variant}|{prof}@{r:g}"
            mat[key] = daily(t, odays)
            rows.append({"variant": variant, "profile": prof, "k": pc[prof]["k"], "rr": pc[prof]["rr"],
                         "hold": int(pc[prof].get("hold", bm["max_hold_bars"])), "rate": r, **st, **rn,
                         "sharpe_d": M.sharpe(mat[key], ann=False)})
            log.info("%s @ %g/day: trades %d (%.2f/day) win %.1f%% needs %.1f%% net Rs %.0f (2x %.0f) | random "
                     "win %.1f%% net %.0f (p95 %.0f)", prof, r, st["trades"], st["per_day"], st.get("win_%", np.nan),
                     st.get("breakeven_%", np.nan), st.get("net_rs", np.nan), st.get("net_rs_2x", np.nan),
                     rn["rand_win_%"], rn["rand_net_rs"], rn["rand_net_p95"])
    table = pd.DataFrame(rows)
    ledger = ledger_load()
    ledger.update({k: float(M.sharpe(v, ann=False)) for k, v in mat.items()})
    ledger_save(ledger)
    trial_srs, n_trials = list(ledger.values()), len(ledger)
    pbo = M.pbo(pd.DataFrame(mat))["pbo"]
    log.info("trials so far %d, PBO across this study %.2f (%.0fs)", n_trials, pbo, time.time() - t0)

    cand = table[(table["per_day"] >= 0.5) & (table["trades"] >= g.get("min_oof_trades", 150))]
    cand = cand.sort_values("net_rs", ascending=False).head(finalists)
    finals = []
    for _, c in cand.iterrows():
        prof, r = c["profile"], float(c["rate"])
        log.info("finalist %s @ %g/day: 5-fold walk-forward + CPCV", prof, r)
        oof5 = walk_forward(dev, Xd, prof, cfg, feats, bm["n_folds"], rates=[r])
        t5, st5 = evaluate(oof5, dev, prof, cfg, rate=r)
        d5 = daily(t5, np.sort(oof5["date"].unique()))
        paths = cpcv_paths(dev, Xd, prof, cfg, feats, rate=r)
        sh = walk_forward(dev, Xd, prof, cfg, feats, bm["select_folds"], shuffle_seed=7, rates=[r])
        _, shs = evaluate(sh, dev, prof, cfg, rate=r)                 # leakage check: should be useless
        res = {"oof_trades": st5["trades"], "oof_net_2x": st5["net_rs_2x"],
               "cpcv_pos_frac": float(np.mean(np.array(paths) > 0)) if paths else np.nan,
               "dsr": M.dsr_null(d5.to_numpy(), n_trials), "dsr_pooled": M.dsr(d5.to_numpy(), trial_srs, n_trials),
               "sharpe_d": M.sharpe(d5.to_numpy(), ann=False), "pbo": pbo, "dev_net": st5["net_rs"],
               "holdout_trades": 0, "holdout_net": np.nan}
        pre = evaluate_gates(res, None, g)["model_checks"]
        finals.append({"profile": prof, "rate": r, "stats": st5, "paths": paths, "res": res, "checks": pre,
                       "trades": t5, "shuffled": shs})
        log.info("  -> %s", {k: ("pass" if v else "FAIL") for k, v in pre.items()})

    winner, gate, hs = None, {"status": "NO_GO", "paper": True}, None
    passing = [f for f in finals if all(v for k, v in f["checks"].items() if k != "holdout")]
    if passing:
        w = max(passing, key=lambda f: f["stats"]["net_rs"])
        wcfg = {**cfg, "bar_model": {**bm, "rates": [w["rate"]]}}
        final = fit_pair(dev, Xd, w["profile"], wcfg, feats, np.arange(len(dev)))
        hsc = score(final, Xh, hold["date"], w["rate"])            # the holdout, opened once
        ht = trades_from(select_signals(hsc, bm), hold, w["profile"])
        if bm.get("one_position") and len(ht):
            ht = flat_only(ht)
        hs = trade_stats(ht)
        hs["per_day"] = len(ht) / max(hold["date"].nunique(), 1)
        w["res"].update(holdout_trades=hs["trades"], holdout_net=hs["net_rs"])
        gate = evaluate_gates(w["res"], None, g)
        w["checks"] = gate["model_checks"]
        winner = {**w, "final": final, "holdout": hs}
        log.info("holdout: %s -> %s", {k: hs.get(k) for k in ("trades", "win_%", "net_rs", "per_day")}, gate["status"])

    run_id = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y%m%d-%H%M%S")
    out = {"run_id": run_id, "variant": variant, "status": gate["status"], "cut": str(cut.date()),
           "n_trials": n_trials, "pbo": pbo, "table": table, "finals": finals, "winner": winner,
           "dev_days": int(dev["date"].nunique()), "secs": time.time() - t0}
    if winner and gate["status"] != "NO_GO":
        save_bundle(out, cfg, feats)
    write_chart(table, variant)
    write_report(out, cfg)
    return out


def save_bundle(out: dict, cfg: dict, feats: list[str]) -> None:
    """Only called when a configuration passed every gate including the holdout."""
    w, bm = out["winner"], cfg["bar_model"]
    t = w["trades"]
    hist = (t.assign(bucket=-1.0).groupby(["side", "bucket"])
            .agg(n=("net", "size"), win=("y", "mean"), net_rs=("net", "mean")).reset_index())
    prof = w["profile"]
    bundle = {"run_id": out["run_id"], "profile": prof, "profile_cfg": profiles_cfg(cfg)[prof], "feats": feats,
              "models": w["final"], "hist": hist, "oof_stats": w["stats"], "status": out["status"],
              "paper": False, "bar_model_cfg": {**bm, "rates": [w["rate"]]}, "cut": out["cut"], "rate": w["rate"],
              "instrument": dict(cfg["instrument"]), "variant": out["variant"]}
    d = BUNDLE_DIR / out["run_id"]
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "bundle.pkl", "wb") as fh:
        pickle.dump(bundle, fh)
    (BUNDLE_DIR / "LATEST").write_text(out["run_id"], encoding="utf-8")
    gate = {"status": out["status"], "paper": False, "source": "bar_model_frequency", "run_id": out["run_id"],
            "profile": prof, "rate": w["rate"], "asof": str(pd.Timestamp.now(tz="Asia/Kolkata").floor("s")),
            "cut": out["cut"], "model": {**w["res"], "stats": w["stats"], "checks": w["checks"]},
            "holdout": w["holdout"], "n_trials": out["n_trials"]}
    GATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    GATE_FILE.write_text(json.dumps(_clean(gate), indent=2), encoding="utf-8")


# ------------------------------------------------------------------ chart + report
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def write_chart(table: pd.DataFrame, variant: str = "base") -> None:
    """Small multiples (one panel per target size): x = trades a day actually taken, y = Rs per trade
    after costs (1 lot ATM option), one line per stop size. Zero line = break-even."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if table.empty:
        return
    ks = sorted(table["k"].unique())
    rrs = sorted(table["rr"].unique())
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": "#cccccc",
                         "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                         "text.color": "#191919"})
    fig, axes = plt.subplots(1, len(rrs), figsize=(4.0 * len(rrs), 3.6), sharey=True, dpi=150)
    axes = np.atleast_1d(axes)
    for ax, rr in zip(axes, rrs):
        ax.axhline(0, color="#999999", lw=1, zorder=1)
        for i, k in enumerate(ks):
            d = table[(table["rr"] == rr) & (table["k"] == k)].sort_values("per_day")
            if d.empty:
                continue
            ax.plot(d["per_day"], d["net_rs"], color=SERIES[i % len(SERIES)], lw=2, marker="o", ms=4,
                    mec="white", mew=1, label=f"stop {k:g} x ATR", zorder=3)
        ax.set_title(f"target = {rr:g} x stop", fontsize=10, color="#191919", loc="left")
        ax.set_xlabel("trades a day (one at a time)")
        ax.grid(axis="y", color="#eeeeee", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Rs per trade after costs (1 lot option)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(ks), frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.01, -0.02, "Above the grey line = makes money after costs. Dev days 2016-Oct 2024, out-of-fold "
                          "(3-fold walk-forward).", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    chart = out_paths(variant)[1]
    chart.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _f(v, d=1):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (
        f"{v:,.{d}f}" if isinstance(v, (float, np.floating)) else str(v))


def write_report(out: dict, cfg: dict) -> None:
    from ..labels.option_pricing import iv_ratio_table
    t = out["table"].copy()
    bm = cfg["bar_model"]
    status = out["status"]
    report, chart = out_paths(out["variant"])
    ins = cfg["instrument"]
    itm = float(ins.get("option_itm_pts", 0) or 0)
    strike = "ATM option" if not itm else f"option {itm:g} points in the money"
    selling = str(ins.get("option_dir", "buy")) == "sell"
    wing = float(ins.get("option_wing_pts", 0) or 0)
    if selling:
        strike = ("ATM option on the signal's side, SOLD (put for BUY, call for SELL)"
                  + (f", with a protective option {wing:g} points further out bought" if wing else ", no hedge"))
    from ..labels.option_pricing import session_share
    decay = {"calendar": "time decay by clock time, 6h15m of a 24h day per session (optimistic check)",
             "session": "one full day of time decay per session (cautious)",
             "measured": f"measured time decay: {session_share('measured'):.2f} of a day per session, from NSE "
                         "option open/last prices"}.get(str(ins.get("option_time", "session")), str(ins.get("option_time")))
    objective = {"regress": "expected rupees after costs (regression)",
                 "classify": "chance of a win after costs (classification)"}.get(
        str(bm.get("objective", "classify")), str(bm.get("objective")))
    verdict = ("a configuration passed every gate including the one-time holdout: its cards may drop the "
               "PAPER tag." if status != "NO_GO" else
               "no configuration makes money after costs on days it never saw at the required confidence. "
               "Cards stay PAPER.")
    lines = [f"# Frequency study — **{status}**", "",
             f"Run `{out['run_id']}` · variant `{out['variant']}` · dev days before {out['cut']} "
             f"({out['dev_days']} days) · configurations tried so far (all count against the result): "
             f"{out['n_trials']} · {out['secs'] / 60:.0f} min", "",
             f"**What this means:** {verdict}", "",
             "**Question:** can the model give about 0.5 / 1 / 2 trades a day (one open trade at a time) that make "
             f"money after costs, {'trading' if selling else 'buying'} 1 lot of the {strike}? Option P&L is Black-Scholes repricing at entry "
             f"and exit (implied volatility = fitted ratio x India VIX, {decay}). The model scores "
             f"{objective}.", "",
             "## Best configurations (dev days, 3-fold walk-forward, out-of-fold)", ""]
    show = t.sort_values("net_rs", ascending=False)
    cols = ["profile", "k", "rr", "rate", "trades", "per_day", "win_%", "breakeven_%", "net_rs", "net_rs_2x",
            "fut_net_rs", "months_pos_%", "rand_win_%", "rand_net_rs", "rand_net_p95"]
    nice = {"profile": "Profile", "k": "Stop x ATR", "rr": "Target x stop", "rate": "Aimed /day",
            "trades": "Trades", "per_day": "Got /day", "win_%": "Win %", "breakeven_%": "Needs %",
            "net_rs": "Rs/trade (option)", "net_rs_2x": "Rs/trade 2x slip", "fut_net_rs": "Rs/trade (futures)",
            "months_pos_%": "Months +ve %", "rand_win_%": "Random win %", "rand_net_rs": "Random Rs/trade",
            "rand_net_p95": "Random Rs/trade (luckiest 5%)"}
    # per-column number formats: stop size as 0.35 (not 0.3), trades/day with 2 decimals
    fmt = ("", "g", "g", "g", ".0f", ".2f") + (".1f",) * (len(cols) - 6)
    lines += [show[cols].rename(columns=nice).head(15).to_markdown(index=False, floatfmt=fmt), "",
              f"![frequency frontier](../docs/images/{chart.name})", "",
              "## Every configuration", "",
              show[cols].rename(columns=nice).to_markdown(index=False, floatfmt=fmt), ""]
    lines += ["## Finalists (5-fold walk-forward, CPCV, deflated Sharpe, PBO)", ""]
    if not out["finals"]:
        lines += ["No configuration reached 0.5 trades a day with at least "
                  f"{(cfg.get('gates') or {}).get('min_oof_trades', 150)} trades, so none was a finalist.", ""]
    for f in out["finals"]:
        st, r = f["stats"], f["res"]
        lines += [f"### `{f['profile']}` at {f['rate']:g} trades/day", "",
                  f"- Trades {st['trades']} ({_f(st['per_day'], 2)}/day) · win {_f(st['win_%'])}% vs needs "
                  f"{_f(st['breakeven_%'])}% · Rs/trade {_f(st['net_rs'])} (2x slippage {_f(st['net_rs_2x'])}, futures "
                  f"{_f(st['fut_net_rs'])}) · months positive {_f(st.get('months_pos_%'))}%",
                  f"- CPCV path totals (Rs): {', '.join(f'{x:,.0f}' for x in f['paths'])} · daily Sharpe "
                  f"{_f(r.get('sharpe_d'), 3)} · deflated Sharpe {_f(r['dsr'], 3)} (vs the luck hurdle for "
                  f"{out['n_trials']} trials; old pooled form {_f(r.get('dsr_pooled'), 3)}) · PBO {_f(r['pbo'], 2)}",
                  f"- Same model trained on shuffled outcomes (leakage check): {f['shuffled']['trades']} trades, win "
                  f"{_f(f['shuffled'].get('win_%'))}%, Rs/trade {_f(f['shuffled'].get('net_rs'))}",
                  "- Gates: " + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in f["checks"].items()), ""]
    if out["winner"]:
        h = out["winner"]["holdout"]
        lines += ["## Holdout (opened once)", "",
                  f"Trades {h['trades']} ({_f(h['per_day'], 2)}/day) · win {_f(h.get('win_%'))}% · Rs/trade "
                  f"{_f(h.get('net_rs'))} · futures {_f(h.get('fut_net_rs'))}", ""]
    else:
        lines += ["## Holdout", "", "Not opened: no finalist passed every other gate.", ""]
    tab = iv_ratio_table()
    oos = tab.get("out_of_sample_check", {})
    lines += ["## How the option money is computed (and checked)", "",
              f"- Strike = nearest 50 to the entry price{f' minus/plus {itm:g} (in the money)' if itm else ''}; "
              "call for BUY, put for SELL; 1 lot = "
              f"{cfg['instrument']['lot_size']} units; charges as Zerodha's calculator; slippage "
              f"₹{cfg['instrument']['opt_slip_rs']} of premium per leg (2x in the stress column).",
              "- Implied volatility = ratio x India VIX at entry and at exit; ratio by days to expiry: "
              + ", ".join(f"{a}-{b}d {v:.2f}" if a != b else f"{a}d {v:.2f}" for a, b, v in tab["buckets"]) + ".",
              f"- Checked on NSE bhavcopy closes the ratio was NOT fitted on (second half of {tab.get('period')}): "
              f"ATM premium level within {oos.get('level_median_abs_err_%', '–')}% (median); next-day change of the "
              f"same contract: correlation {oos.get('next_day_corr_bs', '–')} (old estimate "
              f"{oos.get('next_day_corr_linear', '–')}); on 120+ pt days in the option's favour Black-Scholes is "
              f"{oos.get('big_in_favour_ge_120_bias_pts_bs', '–')} pts high (old estimate "
              f"{oos.get('big_in_favour_ge_120_bias_pts_linear', '–')}), against it "
              f"{oos.get('big_against_ge_120_bias_pts_bs', '–')} pts (old {oos.get('big_against_ge_120_bias_pts_linear', '–')}).",
              "- Expiry day: no option estimate (premiums collapse intraday); futures money is used instead.",
              f"- Rates: cut-offs chosen on the last 25% of each training window to give about {bm['rates']} trades a "
              "day; 'Got /day' is what actually happened on the test days. One open trade at a time.",
              "- Random = on each day the model traded, the same number of random bars with a random side, same "
              "stop/target/costs (20 draws): what luck looks like at the same rate.", ""]
    report.write_text("\n".join(lines), encoding="utf-8")
