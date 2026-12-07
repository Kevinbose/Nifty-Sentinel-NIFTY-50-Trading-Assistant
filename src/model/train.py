"""Meta-labeling model ladder, validation, importance and final bundle (Phase 8).

    .venv/Scripts/python -m src.model.train            # full run -> reports/model_report.md, models/<run_id>/
    .venv/Scripts/python -m src.model.train --fast     # tiny search (smoke test)

Protocol (all on the DEV set; the last `holdout_frac` of days is touched once, at the end):
  L0  every primary signal taken                         (the bar to beat, same OOF days)
  L1  L2-logistic (median impute + robust scale)         inside-fold preprocessing
  L2  LightGBM, random search over a regularised grid    early stopping on the inner slice
  L3  pooled model vs one model per strategy family      identical folds
  then: feature-group ablation, symbol-ID test, calibration comparison, bet-sizing comparison,
  slippage 1x/2x/3x, clustered MDA + TreeSHAP, CPCV(N, k) path Sharpes, PSR/DSR/PBO, holdout.
Every fit follows fit_meta(): inner train | inner validation (last days of the training fold) ->
early stopping, calibration and the long/short thresholds all come from the inner slice, so the
outer test fold is never used for any choice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from ..backtest import metrics as M
from ..backtest.engine import calendar_daily, run_backtest
from ..strategy import model_cfg
from . import purged_cv as CV
from .calibration import (Calibrator, bet_size, choose_threshold, ece, payoff_stats,
                          reliability)
from .dataset import load_events, model_feature_list
from .meta import MetaModel, SubModel
from .pipeline import Preprocessor
from . import registry
from .registry import load_trials, log_trial, trial_srs
from .sample_weights import average_uniqueness, normalize, sample_weights

log = logging.getLogger("train")
EPS = 1e-6
LGB_MAP = {"min_child_samples": "min_data_in_leaf", "reg_alpha": "lambda_l1", "reg_lambda": "lambda_l2",
           "colsample_bytree": "feature_fraction", "subsample": "bagging_fraction"}


# ====================================================================== fitting
def _lgb_params(params: dict, cfg: dict) -> dict:
    p = {"objective": "binary", "metric": "binary_logloss", "verbosity": -1, "seed": cfg["model"]["seed"],
         "deterministic": True, "force_row_wise": True, "bagging_freq": 1, "num_threads": 4}
    for k, v in params.items():
        p[LGB_MAP.get(k, k)] = v
    return p


def fit_sub(tr: pd.DataFrame, va: pd.DataFrame, feats: list[str], cfg: dict, kind: str, params: dict) -> SubModel:
    mc, pc = cfg["model"], cfg["model"]["preprocess"]
    cats = [c for c in feats if c in set(mc["features"]["categorical"]) | {"symbol"}]
    num = [c for c in feats if c not in cats]
    pre = Preprocessor(num, cats, tuple(pc["winsor_q"]), pc["corr_threshold"], pc["max_missing"],
                       mc["features"]["symbol_min_count"], seed=mc["seed"]).fit(tr, tr["y"])
    wtr = normalize(tr["w"].to_numpy())
    wva = normalize(va["w"].to_numpy()) if len(va) else None
    best = None
    if kind == "lgbm":
        lp = _lgb_params(params, cfg)
        dtr = lgb.Dataset(pre.transform_tree(tr), tr["y"].to_numpy(), weight=wtr,
                          categorical_feature=pre.categorical_columns, free_raw_data=False)
        if len(va) >= 50 and va["y"].nunique() == 2:
            dva = lgb.Dataset(pre.transform_tree(va), va["y"].to_numpy(), weight=wva, reference=dtr,
                              categorical_feature=pre.categorical_columns)
            model = lgb.train(lp, dtr, num_boost_round=mc["lgbm"]["n_estimators"], valid_sets=[dva],
                              callbacks=[lgb.early_stopping(mc["lgbm"]["early_stopping_rounds"], verbose=False)])
            best = max(int(model.best_iteration), 1)
        else:
            model = lgb.train(lp, dtr, num_boost_round=200)
            best = 200
    else:
        lc = mc["logistic"]
        model = LogisticRegression(C=params.get("C", lc["C"]), max_iter=lc["max_iter"])
        model.fit(pre.transform_linear(tr), tr["y"].to_numpy(), sample_weight=wtr)
    sub = SubModel(kind, pre, model, {}, mc["calibration"]["default"], {}, {}, best)
    payoffs = payoff_stats(pd.concat([tr["net_ret"], va["net_ret"]]), pd.concat([tr["family"], va["family"]]))
    sub.payoffs = payoffs
    aw, al = payoffs["_all"]["avg_win"], payoffs["_all"]["avg_loss"]
    fallback = al / (aw + al) if aw + al > 0 else 0.5            # break-even probability
    if len(va):
        pr = sub.raw(va)
        for meth in mc["calibration"]["methods"]:
            sub.calibrators[meth] = Calibrator(meth).fit(pr, va["y"].to_numpy(), wva)
        p = sub.calibrators[sub.cal_default].predict(pr)
        tcfg = mc["thresholds"]
        for s in (1, -1):
            m = va["side"].to_numpy() == s
            sub.thresholds[s] = choose_threshold(p[m], va["net_ret"].to_numpy()[m], tuple(tcfg["grid"]),
                                                 tcfg["min_trades"], fallback)
    else:
        sub.calibrators = {m: Calibrator("none") for m in mc["calibration"]["methods"]}
        sub.thresholds = {1: fallback, -1: fallback}
    return sub


def fit_meta(train: pd.DataFrame, feats: list[str], cfg: dict, kind: str = "lgbm", params: dict | None = None,
             route: str = "pooled") -> MetaModel:
    """Inner split = last `inner_val_frac` of the training days (purged)."""
    mc = cfg["model"]
    days = CV.trading_days(train)
    n_val = max(1, int(round(len(days) * mc["cv"]["inner_val_frac"])))
    d = pd.to_datetime(train["date"])
    va_idx = np.flatnonzero(d.isin(days[-n_val:]))
    tr_idx = CV.purge_embargo(train, np.flatnonzero(~d.isin(days[-n_val:])), va_idx, 0, days)
    tr, va = train.iloc[tr_idx], train.iloc[va_idx]
    keys = ["all"] if route == "pooled" else sorted(train["family"].unique())
    subs = {}
    for k in keys:
        trk = tr if k == "all" else tr[tr["family"] == k]
        vak = va if k == "all" else va[va["family"] == k]
        if len(trk) < 50 or trk["y"].nunique() < 2:
            continue
        subs[k] = fit_sub(trk, vak, feats, cfg, kind, params or {})
    return MetaModel(route, subs, mc["sizing"], cfg["backtest"]["risk_per_trade"], feats,
                     {"kind": kind, "params": params or {}, "train_days": [str(days[0].date()), str(days[-1].date())]})


def oof_scores(ev: pd.DataFrame, splits: list, feats: list[str], cfg: dict, kind: str, params: dict | None,
               route: str = "pooled", keep_models: bool = False):
    parts, models = [], []
    for k, sp in enumerate(splits):
        mm = fit_meta(ev.iloc[sp.train], feats, cfg, kind, params, route)
        sc = mm.score(ev.iloc[sp.test])
        sc["fold"] = k
        parts.append(sc)
        if keep_models:
            models.append(mm)
    return pd.concat(parts).sort_index(), models


# ====================================================================== evaluation
def policy_backtest(ev: pd.DataFrame, sc: pd.DataFrame | None, cfg: dict, days, slip_mult: float = 1.0,
                    size_col: str = "size_mult"):
    x = ev.copy()
    if sc is None:                                  # L0: every signal, base size
        x["take"], x["size_mult"], x["p"], x["ev_score"] = True, 1.0, np.nan, 0.0
    else:
        x["take"], x["size_mult"], x["p"], x["ev_score"] = sc["take"], sc[size_col], sc["p"], sc["ev_score"]
    res = run_backtest(x, cfg, slip_mult=slip_mult)
    r = calendar_daily(res, days)
    return res, r, M.summarize(res.trades, r, cfg["backtest"]["capital"])


def classif_metrics(y, p) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(np.unique(y)) < 2:
        return {"auc": np.nan, "logloss": np.nan, "brier": np.nan}
    return {"auc": roc_auc_score(y, p), "logloss": log_loss(y, p), "brier": brier_score_loss(y, p)}


def evaluate(ev: pd.DataFrame, sc: pd.DataFrame | None, cfg: dict, days) -> dict:
    res, r, summ = policy_backtest(ev, sc, cfg, days)
    out = {"bt": summ, "sr_daily": M.sharpe(r, ann=False), "daily": r, "res": res}
    if sc is not None:
        out.update(classif_metrics(ev["y"], sc["p_raw"]))
        out["cal"] = classif_metrics(ev["y"], sc["p"])
        t = sc["take"].astype(bool)
        out["n_taken"], out["take_rate"] = int(t.sum()), float(t.mean())
        out["exp_net_taken"] = float(ev.loc[t, "net_ret"].mean()) if t.any() else np.nan
        for s, nm in ((1, "long"), (-1, "short")):
            ts = t & (ev["side"] == s)
            out[f"exp_net_taken_{nm}"] = float(ev.loc[ts, "net_ret"].mean()) if ts.any() else np.nan
            out[f"n_taken_{nm}"] = int(ts.sum())
    else:
        out["n_taken"], out["take_rate"] = len(ev), 1.0
        out["exp_net_taken"] = float(ev["net_ret"].mean())
    return out


def _trial_metrics(e: dict) -> dict:
    keys = ["auc", "logloss", "brier", "n_taken", "exp_net_taken"]
    m = {k: e.get(k) for k in keys if k in e}
    m.update({"sr_daily": e["sr_daily"], "sharpe": e["bt"]["sharpe"], "total_return": e["bt"]["total_return"],
              "trades": e["bt"]["trades"]})
    return m


def sample_params(grid: dict, n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < n and len(seen) < 10_000:
        p = {k: v[int(rng.integers(len(v)))] for k, v in grid.items()}
        key = json.dumps(p, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def group_features(feats: list[str], cfg: dict, groups: list[str]) -> list[str]:
    import re
    gdef = cfg["model"]["features"]["groups"]
    pats = {g: [re.compile(p) for p in ps] for g, ps in gdef.items()}
    def member(c, g): return any(p.search(c) for p in pats[g])
    assigned = {c for c in feats for g in gdef if member(c, g)}
    keep = [c for c in feats if member(c, "event") or c not in assigned or any(member(c, g) for g in groups)]
    return keep


def feature_clusters(pre: Preprocessor, dist_threshold: float = 0.5) -> dict[str, list[str]]:
    cols = list(pre.features_)
    if len(cols) < 2:
        return {c: [c] for c in cols}
    dist = (1 - pre.corr_.loc[cols, cols].abs()).clip(lower=0).to_numpy()
    np.fill_diagonal(dist, 0)
    lab = fcluster(linkage(squareform(dist, checks=False), "average"), t=dist_threshold, criterion="distance")
    cl: dict[str, list[str]] = {}
    for c, l in zip(cols, lab):
        cl.setdefault(f"c{l}", []).append(c)
    named = {}
    for members in cl.values():
        lead = max(members, key=lambda c: pre.ic_.get(c, 0))
        named[lead if len(members) == 1 else f"{lead} (+{len(members) - 1})"] = members
    for c in pre.cat_levels_:
        named[c] = [c]
    return named


def importance(models: list[MetaModel], ev: pd.DataFrame, splits: list, clusters: dict, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    mda = {k: [] for k in clusters}
    shap_parts = []
    for mm, sp in zip(models, splits):
        sub = mm.subs.get("all")
        if sub is None:
            continue
        X = ev.iloc[sp.test]
        y = X["y"].to_numpy()
        if len(np.unique(y)) < 2:
            continue
        base = log_loss(y, np.clip(sub.raw(X), EPS, 1 - EPS))
        perm = rng.permutation(len(X))
        for name, cols in clusters.items():
            Xp = X.copy()
            for c in cols:
                Xp[c] = X[c].to_numpy()[perm]
            mda[name].append(log_loss(y, np.clip(sub.raw(Xp), EPS, 1 - EPS)) - base)
        if sub.kind == "lgbm":
            shap_parts.append(sub.contrib(X).abs().mean())
    mda_s = pd.Series({k: np.mean(v) for k, v in mda.items() if v}).sort_values(ascending=False)
    shap_s = pd.concat(shap_parts, axis=1).mean(axis=1).sort_values(ascending=False) if shap_parts else pd.Series(dtype=float)
    return mda_s, shap_s


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


# ====================================================================== main run
def run(fast: bool = False) -> dict:
    cfg = model_cfg()
    if fast:
        cfg = json.loads(json.dumps(cfg))
        cfg["model"]["lgbm"].update({"n_iter": 2, "n_estimators": 300})
        registry.use_registry(registry.REGISTRY.with_name("experiment_registry_fast.jsonl"))
    mc = cfg["model"]
    run_id = time.strftime("%Y%m%d-%H%M%S")
    t0 = time.time()
    ev = load_events(cfg)
    step = cfg["data"]["interval"].replace("m", "min")
    ev["w"] = sample_weights(ev, mc["weights"], step)
    feats = model_feature_list(ev, cfg)
    if mc["features"]["use_symbol_id"]:
        feats = feats + ["symbol"]
    n_days = len(CV.trading_days(ev))
    prototype = n_days < cfg["data"]["prototype_min_days"]
    dev_i, hold_i = CV.holdout_split(ev, mc["holdout_frac"])
    dev = ev.iloc[dev_i].reset_index(drop=True)
    hold = ev.iloc[hold_i].reset_index(drop=True)
    cvc = mc["cv"]
    splits = CV.walk_forward(dev, cvc["n_folds"], cvc["min_train_days"], cvc["embargo_days"])
    oof_idx = np.sort(np.concatenate([s.test for s in splits]))
    oof = dev.iloc[oof_idx]
    oof_days = CV.trading_days(oof)
    R: dict = {"run_id": run_id, "prototype": prototype, "n_days": n_days, "n_events": len(ev),
               "dev_days": [str(CV.trading_days(dev)[0].date()), str(CV.trading_days(dev)[-1].date()), len(CV.trading_days(dev))],
               "hold_days": [str(CV.trading_days(hold)[0].date()), str(CV.trading_days(hold)[-1].date()), len(CV.trading_days(hold))] if len(hold) else None,
               "oof_days": [str(oof_days[0].date()), str(oof_days[-1].date()), len(oof_days)],
               "n_features": len(feats), "folds": [(len(s.train), len(s.test)) for s in splits],
               "events_by_strategy": ev.groupby(["strategy_id", "side"]).agg(n=("y", "size"), hit=("y", "mean"),
                                                                             net=("net_ret", "mean")).reset_index(),
               "exit_reasons": ev["exit_reason"].value_counts(normalize=True).to_dict(),
               "mean_uniqueness": float(np.mean(average_uniqueness(ev, step)))}

    def trial(kind: str, name: str, params: dict, e: dict) -> None:
        log_trial(run_id, kind, name, params, _trial_metrics(e))

    # ---------------- L0 / L1
    ladder = {}
    ladder["L0 all signals"] = evaluate(oof, None, cfg, oof_days)
    sc_lr, _ = oof_scores(dev, splits, feats, cfg, "logistic", {"C": mc["logistic"]["C"]})
    ladder["L1 logistic"] = evaluate(oof, sc_lr.loc[oof.index], cfg, oof_days)
    trial("logistic", "L1", {"C": mc["logistic"]["C"]}, ladder["L1 logistic"])
    log.info("L1 done %.0fs", time.time() - t0)

    # ---------------- L2: LightGBM search
    search, trial_daily = [], {}
    best = None
    for i, params in enumerate(sample_params(mc["lgbm"]["grid"], mc["lgbm"]["n_iter"], mc["seed"])):
        sc, models = oof_scores(dev, splits, feats, cfg, "lgbm", params, keep_models=True)
        e = evaluate(oof, sc.loc[oof.index], cfg, oof_days)
        trial("lgbm", f"L2#{i}", params, e)
        search.append({"i": i, **params, **{k: e[k] for k in ("auc", "logloss", "n_taken", "exp_net_taken")},
                       "sharpe": e["bt"]["sharpe"]})
        trial_daily[f"L2#{i}"] = e["daily"]
        if best is None or (np.nan_to_num(e["logloss"], nan=9) < np.nan_to_num(best["e"]["logloss"], nan=9)):
            best = {"i": i, "params": params, "e": e, "sc": sc, "models": models}
        log.info("L2 trial %d/%d logloss=%.4f auc=%.3f (%.0fs)", i + 1, mc["lgbm"]["n_iter"], e["logloss"], e["auc"], time.time() - t0)
    ladder["L2 LightGBM pooled"] = best["e"]
    bp = best["params"]
    R["search"] = pd.DataFrame(search)
    R["best_params"] = bp

    # ---------------- L3: per-family
    sc_pf, _ = oof_scores(dev, splits, feats, cfg, "lgbm", bp, route="per_family")
    ladder["L3 LightGBM per-family"] = evaluate(oof, sc_pf.loc[oof.index], cfg, oof_days)
    trial("lgbm", "L3 per_family", bp, ladder["L3 LightGBM per-family"])

    # ---------------- symbol ID experiment
    sym_feats = feats + (["symbol"] if "symbol" not in feats else [])
    sc_sym, _ = oof_scores(dev, splits, sym_feats, cfg, "lgbm", bp)
    R["symbol_test"] = {"without": ladder["L2 LightGBM pooled"], "with": evaluate(oof, sc_sym.loc[oof.index], cfg, oof_days),
                        "qualified": int((dev["symbol"].value_counts() >= mc["features"]["symbol_min_count"]).sum())}
    trial("lgbm", "symbol_id", bp, R["symbol_test"]["with"])
    log.info("L3 + symbol test done %.0fs", time.time() - t0)

    # ---------------- ablation
    abl = []
    order = mc["features"]["ablation_order"]
    for k in range(2, len(order) + 1):
        fs = group_features(feats, cfg, order[:k])
        sc_a, _ = oof_scores(dev, splits, fs, cfg, "lgbm", bp)
        e = evaluate(oof, sc_a.loc[oof.index], cfg, oof_days)
        trial("ablation", "+".join(order[:k]), bp, e)
        abl.append({"groups": " + ".join(order[:k]), "n_features": len(fs), "auc": e["auc"], "logloss": e["logloss"],
                    "n_taken": e["n_taken"], "exp_net_taken_bps": 1e4 * e["exp_net_taken"],
                    "net_pnl": e["bt"].get("net_pnl", 0.0), "sharpe": e["bt"]["sharpe"]})
    R["ablation"] = pd.DataFrame(abl)
    log.info("ablation done %.0fs", time.time() - t0)

    # ---------------- calibration + sizing + stress on the best pooled model
    bsc = best["sc"].loc[oof.index]
    y = oof["y"].to_numpy()
    cal_rows = [{"method": "raw", **classif_metrics(y, bsc["p_raw"]), "ece": ece(bsc["p_raw"], y, mc["calibration"]["ece_bins"])}]
    for meth in mc["calibration"]["methods"]:
        if f"p_{meth}" in bsc:
            cal_rows.append({"method": meth, **classif_metrics(y, bsc[f"p_{meth}"]),
                             "ece": ece(bsc[f"p_{meth}"], y, mc["calibration"]["ece_bins"])})
    R["calibration"] = pd.DataFrame(cal_rows)
    R["reliability"] = reliability(bsc["p"], y, mc["calibration"]["ece_bins"])
    R["thresholds"] = [{"fold": k, "long": m.subs["all"].thresholds.get(1), "short": m.subs["all"].thresholds.get(-1)}
                       for k, m in enumerate(best["models"]) if "all" in m.subs]
    sizing = []
    for mode in ("binary", "sigmoid", "kelly"):
        sc2 = bsc.copy()
        sc2["size_mult"] = bet_size(sc2["p"].fillna(0), sc2["threshold"], {**mc["sizing"], "mode": mode},
                                    sc2["payoff_ratio"], cfg["backtest"]["risk_per_trade"])
        _, r2, s2 = policy_backtest(oof, sc2, cfg, oof_days)
        sizing.append({"mode": mode, **{k: s2.get(k) for k in ("trades", "net_pnl", "total_return", "sharpe", "max_dd")}})
    R["sizing"] = pd.DataFrame(sizing)
    stress = []
    for mult in cfg["costs"]["slippage"]["stress"]:
        for nm, sc_ in (("L0 all signals", None), ("L2 LightGBM", bsc)):
            _, _, s3 = policy_backtest(oof, sc_, cfg, oof_days, slip_mult=mult)
            stress.append({"slippage": f"{mult}x", "policy": nm, **{k: s3.get(k) for k in ("trades", "net_pnl", "costs", "sharpe", "max_dd")}})
    R["stress"] = pd.DataFrame(stress)

    # ---------------- importance (clusters from the production preprocessor; X only, no labels)
    prod = fit_meta(dev, feats, cfg, "lgbm", bp)
    clusters = feature_clusters(prod.subs["all"].pre) if "all" in prod.subs else {}
    R["mda"], R["shap"] = importance(best["models"], dev, splits, clusters, mc["seed"])
    R["clusters"] = clusters
    R["pruned"] = prod.subs["all"].pre.dropped_ if "all" in prod.subs else {}
    log.info("importance done %.0fs", time.time() - t0)

    # ---------------- CPCV paths
    cp = mc["cpcv"]
    try:
        csplits, paths = CV.cpcv(dev, cp["n_groups"], cp["k_test"], cvc["embargo_days"])
        split_sc = [fit_meta(dev.iloc[s.train], feats, cfg, "lgbm", bp).score(dev.iloc[s.test]) for s in csplits]
        gid = CV.group_of_day(dev, cp["n_groups"])
        all_days = CV.trading_days(dev)
        path_rows = []
        _, _, s0 = policy_backtest(dev, None, cfg, all_days)
        for pi, path in enumerate(paths):
            sc_p = pd.concat([split_sc[si].loc[dev.index[gid == g]] for g, si in enumerate(path)])
            _, rp, sp = policy_backtest(dev, sc_p.loc[dev.index], cfg, all_days)
            path_rows.append({"path": pi, "sharpe": sp["sharpe"], "total_return": sp["total_return"], "trades": sp["trades"],
                              "L0_sharpe": s0["sharpe"]})
        R["cpcv"] = pd.DataFrame(path_rows)
    except ValueError as exc:
        R["cpcv"] = pd.DataFrame()
        R["cpcv_error"] = str(exc)
    log.info("CPCV done %.0fs", time.time() - t0)

    # ---------------- robustness stats
    n_trials = len(load_trials())
    srs = trial_srs()
    r_best = ladder["L2 LightGBM pooled"]["daily"]
    R["robust"] = {"n_trials_cumulative": n_trials, "sr_star_daily": M.expected_max_sr(srs, n_trials),
                   "psr": M.psr(r_best), "dsr": M.dsr(r_best, srs, n_trials),
                   "pbo": M.pbo(pd.DataFrame(trial_daily), n_blocks=8 if len(oof_days) >= 16 else 4)}

    # ---------------- choose production architecture (by OOF log-loss, dev only), fit, holdout once
    cands = {"logistic": ladder["L1 logistic"], "lgbm_pooled": ladder["L2 LightGBM pooled"],
             "lgbm_per_family": ladder["L3 LightGBM per-family"]}
    choice = min(cands, key=lambda k: np.nan_to_num(cands[k]["logloss"], nan=9))
    R["production_choice"] = choice
    if choice == "logistic":
        prod = fit_meta(dev, feats, cfg, "logistic", {"C": mc["logistic"]["C"]})
    elif choice == "lgbm_per_family":
        prod = fit_meta(dev, feats, cfg, "lgbm", bp, route="per_family")
    R["holdout"] = None
    if len(hold):
        hdays = CV.trading_days(hold)
        hs = prod.score(hold)
        R["holdout"] = {"model": evaluate(hold, hs, cfg, hdays), "L0": evaluate(hold, None, cfg, hdays)}
        log_trial(run_id, "holdout", choice, bp, _trial_metrics(R["holdout"]["model"]))
    R["ladder"] = ladder
    R["lgbm_beats_logistic"] = bool(
        np.nan_to_num(ladder["L2 LightGBM pooled"]["logloss"], nan=9) < np.nan_to_num(ladder["L1 logistic"]["logloss"], nan=9)
        and ladder["L2 LightGBM pooled"]["bt"].get("net_pnl", -np.inf) > ladder["L1 logistic"]["bt"].get("net_pnl", -np.inf))

    # ---------------- bundle + report
    from .inference import ModelBundle
    bundle = ModelBundle.create(prod, cfg, run_id, metrics={
        "oof_logloss": cands[choice]["logloss"], "oof_auc": cands[choice]["auc"],
        "holdout_sharpe": R["holdout"]["model"]["bt"]["sharpe"] if R["holdout"] else None, "prototype": prototype})
    R["bundle_dir"] = str(bundle.save())
    R["config_hash"] = bundle.config_hash
    R["elapsed_s"] = time.time() - t0
    from .report import write_report
    R["report"] = str(write_report(R, cfg))
    log.info("done in %.0fs -> %s, %s", R["elapsed_s"], R["report"], R["bundle_dir"])
    return R


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    run(ap.parse_args().fast)
