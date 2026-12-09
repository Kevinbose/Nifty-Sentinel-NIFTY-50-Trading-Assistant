"""Decision point 2: can a small model pick the GOOD index signals well enough to pay the costs?

    .venv/Scripts/python -m src.model.index_train      # -> reports/index_model_report.md
                                                        #    models/index/gate_status.json

Inputs: data/model/events_index_5m.parquet (built by src.model.index_study). Target: the primary
payoff profile's net futures P&L > 0 (after Zerodha charges + slippage). Model: logistic regression
on ~25 hand-picked features + the rule id, strong regularisation. Each fold picks its own probability
cut-off on the last 25% of its training days (never on the test days).

Checks (src/model/gates.py): out-of-fold trades and net at 2x slippage (walk-forward), share of
positive CPCV paths, deflated Sharpe vs every rule/profile we tried, PBO across cut-offs, and the
locked holdout (opened only if everything else passes). The same checks run for the best plain
rule (L0); the model must beat it to be used.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..backtest import metrics as M
from ..common.config import PATHS
from ..strategy import model_cfg
from . import purged_cv as cv
from .calibration import choose_threshold
from .gates import evaluate_gates
from .pipeline import Preprocessor

log = logging.getLogger("index_train")
MODEL_DIR = PATHS.reports.parent / "models" / "index"


# ------------------------------------------------------------------ data
def intraday_days(cfg: dict) -> np.ndarray:
    """Sessions with index 5-min rows: the same day list the rules study splits on."""
    d = pd.read_parquet(PATHS.features / cfg["data"]["track"], columns=["date"])["date"]
    return np.sort(pd.to_datetime(d).unique())


def load_events(cfg: dict) -> tuple[pd.DataFrame, pd.Timestamp, int]:
    p = cfg["primary_profile"]
    lot = int(cfg["instrument"]["lot_size"]) * int(cfg["instrument"].get("lots", 1))
    ev = pd.read_parquet(PATHS.features.parent / "model" / cfg["data"]["events_file"])
    ev = ev[ev["path_ok"]].copy()
    ev["date"] = pd.to_datetime(ev["date"])
    ev["exit_time"] = ev[f"{p}_exit_time"]
    ev["net"] = ev[f"{p}_fut_net_rs"] / lot
    ev["net2"] = ev[f"{p}_fut_net_rs_2x"] / lot
    ev["y"] = (ev["net"] > 0).astype(int)
    ev = ev.sort_values(["date", "entry_time"]).reset_index(drop=True)
    tn_days = intraday_days(cfg)
    cut = pd.Timestamp(tn_days[int(len(tn_days) * (1 - cfg["model"]["holdout_frac"]))])
    return ev, cut, lot


# ------------------------------------------------------------------ model
class IndexModel:
    def __init__(self, cfg: dict):
        self.mc = cfg["index_model"]
        self.pc = cfg["model"]["preprocess"]

    def _fit(self, tr: pd.DataFrame):
        pre = Preprocessor(self.mc["features"], self.mc["categorical"], tuple(self.pc["winsor_q"]),
                           self.pc["corr_threshold"], self.pc["max_missing"], 1).fit(tr, tr["y"])
        m = LogisticRegression(C=self.mc["C"], max_iter=2000).fit(pre.transform_linear(tr), tr["y"])
        return pre, m

    def fit(self, tr: pd.DataFrame) -> "IndexModel":
        days = np.sort(tr["date"].unique())
        inner_cut = days[int(len(days) * 0.75)]
        a, b = tr[tr["date"] < inner_cut], tr[tr["date"] >= inner_cut]
        win, loss = tr.loc[tr.net > 0, "net"], -tr.loc[tr.net <= 0, "net"]
        aw, al = (win.mean() if len(win) else 0.0), (loss.mean() if len(loss) else 0.0)
        self.breakeven_ = al / (aw + al) if aw + al > 0 else 0.5
        self.threshold_ = self.breakeven_
        if len(a) > 200 and len(b) > 50:
            pre, m = self._fit(a)
            pb = m.predict_proba(pre.transform_linear(b))[:, 1]
            self.threshold_ = choose_threshold(pb, b["net"].to_numpy(), tuple(self.mc["threshold_grid"]),
                                               self.mc["min_trades_inner"], self.breakeven_)
        self.pre_, self.m_ = self._fit(tr)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.m_.predict_proba(self.pre_.transform_linear(X))[:, 1]

    def coefs(self) -> pd.Series:
        names = list(self.pre_.features_) + [f"{c}={v}" for c, lv in self.pre_.cat_levels_.items() for v in lv]
        return pd.Series(self.m_.coef_[0], index=names).sort_values(key=np.abs, ascending=False)


# ------------------------------------------------------------------ evaluation helpers
def daily(df: pd.DataFrame, col: str, days) -> pd.Series:
    return df.groupby("date")[col].sum().reindex(pd.DatetimeIndex(days), fill_value=0.0)


def trade_stats(t: pd.DataFrame) -> dict:
    if not len(t):
        return {"trades": 0, "win_%": np.nan, "breakeven_%": np.nan, "net_pts": np.nan, "net_pts_2x": np.nan}
    win, loss = t.loc[t.net > 0, "net"], -t.loc[t.net <= 0, "net"]
    aw, al = (win.mean() if len(win) else 0.0), (loss.mean() if len(loss) else 0.0)
    return {"trades": len(t), "win_%": 100 * len(win) / len(t),
            "breakeven_%": 100 * al / (aw + al) if aw + al > 0 else np.nan,
            "net_pts": t["net"].mean(), "net_pts_2x": t["net2"].mean(),
            "total_pts": t["net"].sum()}


def trial_srs(dev: pd.DataFrame, cfg: dict, days) -> list[float]:
    """Per-period (daily) Sharpe of every rule x profile we have tried: the multiple-testing set."""
    lot = int(cfg["instrument"]["lot_size"]) * int(cfg["instrument"].get("lots", 1))
    out = []
    for p in cfg["profiles"]:
        for _, g in dev.groupby("strategy_id"):
            g = g.assign(_r=g[f"{p}_fut_net_rs"] / lot)
            out.append(M.sharpe(daily(g, "_r", days), ann=False))
    return out


def walk_forward_oof(dev: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    mc = cfg["index_model"]
    splits = cv.walk_forward(dev, mc["n_folds"], mc["min_train_days"], mc["embargo_days"])
    parts = []
    for k, s in enumerate(splits):
        tr, te = dev.iloc[s.train], dev.iloc[s.test].copy()
        m = IndexModel(cfg).fit(tr)
        te["p"], te["thr"], te["fold"] = m.predict(te), m.threshold_, k
        parts.append(te)
        log.info("fold %d: train %d, test %d, cut-off %.2f, picked %d", k, len(tr), len(te), m.threshold_,
                 int((te.p >= te.thr).sum()))
    return pd.concat(parts)


def cpcv_paths(dev: pd.DataFrame, cfg: dict) -> tuple[list[float], list[float]]:
    """Total net points of each CPCV backtest path: model-picked trades and take-every-signal (L0)."""
    c = cfg["index_model"]["cpcv"]
    splits, paths = cv.cpcv(dev, c["n_groups"], c["k_test"], cfg["index_model"]["embargo_days"])
    gid = cv.group_of_day(dev, c["n_groups"])
    per_split = []
    for s in splits:
        tr, te = dev.iloc[s.train], dev.iloc[s.test]
        m = IndexModel(cfg).fit(tr)
        pick = m.predict(te) >= m.threshold_
        g = gid[s.test]
        per_split.append({grp: float(te["net"].to_numpy()[pick & (g == grp)].sum()) for grp in s.test_groups})
    model_paths = [sum(per_split[path[g]][g] for g in range(c["n_groups"])) for path in paths]
    grp_tot = [float(dev["net"].to_numpy()[gid == g].sum()) for g in range(c["n_groups"])]
    return model_paths, grp_tot


# ------------------------------------------------------------------ main
def write_gate(out: dict, model_dir=None) -> bool:
    """Record this (logistic index model) result. It always goes to gate_status_index_train.json;
    it replaces the LIVE gate_status.json only if the live gate also came from this model. A gate
    written by another model (e.g. the bar-level selling model, source "bar_model_frequency")
    is never overwritten by the weekly retrain of this one. Returns True if the live gate changed."""
    d = model_dir or MODEL_DIR
    d.mkdir(parents=True, exist_ok=True)
    text = json.dumps({**out, "source": "index_train"}, indent=2, default=float)
    (d / "gate_status_index_train.json").write_text(text, encoding="utf-8")
    live = d / "gate_status.json"
    if live.exists():
        cur = json.loads(live.read_text(encoding="utf-8"))
        if cur.get("source", "index_train") != "index_train":
            log.info("live gate is from %s: left unchanged (this model: %s)", cur["source"], out["status"])
            return False
    live.write_text(text, encoding="utf-8")
    return True


def run(cfg: dict | None = None) -> dict:
    cfg = cfg or model_cfg("index.yaml")
    ev, cut, lot = load_events(cfg)
    dev, hold = ev[ev["date"] < cut].reset_index(drop=True), ev[ev["date"] >= cut].reset_index(drop=True)
    all_days = intraday_days(cfg)

    # --- model, walk-forward OOF
    oof = walk_forward_oof(dev, cfg)
    oof_days = all_days[(all_days >= oof["date"].min()) & (all_days < cut)]
    picked = oof[oof["p"] >= oof["thr"]]
    ms = trade_stats(picked)
    r_model = daily(picked, "net", oof_days)
    trials = trial_srs(dev[dev["date"] >= oof["date"].min()], cfg, oof_days)
    grid = np.arange(0.40, 0.701, 0.025)
    pbo_mat = pd.DataFrame({f"t{t:.3f}": daily(oof[oof.p >= t], "net", oof_days) for t in grid})
    model_paths, grp_tot = cpcv_paths(dev, cfg)

    # --- L0: the best plain rule on the same OOF days, chosen on the earlier training days only
    first = dev[dev["date"] < oof["date"].min()]
    best_rule = first.groupby("strategy_id")["net2"].mean().idxmax()
    l0 = oof[oof["strategy_id"] == best_rule]
    l0s = trade_stats(l0)
    rule_mat = pd.DataFrame({sid: daily(g, "net", oof_days) for sid, g in oof.groupby("strategy_id")})

    model_res = {"oof_trades": ms["trades"], "oof_net_2x": ms["net_pts_2x"],
                 "cpcv_pos_frac": float(np.mean(np.array(model_paths) > 0)),
                 "dsr": M.dsr(r_model.to_numpy(), trials + [M.sharpe(r_model, ann=False)], len(trials) + 1),
                 "pbo": M.pbo(pbo_mat)["pbo"], "dev_net": ms["net_pts"],
                 "holdout_trades": 0, "holdout_net": np.nan}
    r_l0 = daily(l0, "net", oof_days)
    l0_dev = dev[dev["strategy_id"] == best_rule]
    gid = cv.group_of_day(dev, cfg["index_model"]["cpcv"]["n_groups"])
    l0_groups = [float(l0_dev["net"].to_numpy()[gid[dev["strategy_id"].to_numpy() == best_rule] == g].sum())
                 for g in range(cfg["index_model"]["cpcv"]["n_groups"])]
    rules_res = {"oof_trades": l0s["trades"], "oof_net_2x": l0s["net_pts_2x"],
                 "cpcv_pos_frac": float(np.mean(np.array(l0_groups) > 0)),
                 "dsr": M.dsr(r_l0.to_numpy(), trials, len(trials)), "pbo": M.pbo(rule_mat)["pbo"],
                 "dev_net": l0s["net_pts"], "holdout_trades": 0, "holdout_net": np.nan}

    # --- holdout: opened only if every other model check passes
    pre = evaluate_gates(model_res, rules_res, cfg.get("gates"))
    hs = None
    if all(v for k, v in pre["model_checks"].items() if k != "holdout"):
        final = IndexModel(cfg).fit(dev)
        hold["p"] = final.predict(hold)
        hs = trade_stats(hold[hold["p"] >= final.threshold_])
        model_res.update(holdout_trades=hs["trades"], holdout_net=hs["net_pts"])
    gate = evaluate_gates(model_res, rules_res, cfg.get("gates"))

    final = IndexModel(cfg).fit(dev)
    out = {"status": gate["status"], "paper": gate["paper"], "profile": cfg["primary_profile"],
           "asof": str(pd.Timestamp.now(tz="Asia/Kolkata").floor("s")), "cut": str(cut.date()),
           "model": {**model_res, "stats": ms, "checks": gate["model_checks"], "threshold": final.threshold_},
           "rules": {"best_rule": best_rule, **rules_res, "stats": l0s, "checks": gate["rules_checks"]},
           "model_beats_rules": gate["model_beats_rules"], "holdout_opened": hs is not None}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    write_gate(out)
    write_report(out, oof, picked, final, model_paths, cfg, len(trials))
    return out


def write_report(out, oof, picked, final, model_paths, cfg, n_trials) -> None:
    def fmt(v):
        return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.2f}" if isinstance(v, float) else str(v))
    mres, rres = out["model"], out["rules"]
    rows = [("OOF trades", mres["oof_trades"], rres["oof_trades"], cfg["gates"]["min_oof_trades"]),
            ("Win %", mres["stats"]["win_%"], rres["stats"]["win_%"], "–"),
            ("Break-even win %", mres["stats"]["breakeven_%"], rres["stats"]["breakeven_%"], "–"),
            ("Net points / trade", mres["stats"]["net_pts"], rres["stats"]["net_pts"], "> 0"),
            ("Net points / trade at 2x slippage", mres["oof_net_2x"], rres["oof_net_2x"], "> 0"),
            ("Share of CPCV paths positive", mres["cpcv_pos_frac"], rres["cpcv_pos_frac"], cfg["gates"]["min_cpcv_pos_frac"]),
            ("Deflated Sharpe (prob.)", mres["dsr"], rres["dsr"], cfg["gates"]["min_dsr"]),
            ("PBO", mres["pbo"], rres["pbo"], f"<= {cfg['gates']['max_pbo']}")]
    tbl = ["| Check | Model | Best plain rule | Needs |", "|---|---|---|---|"]
    tbl += [f"| {a} | {fmt(b)} | {fmt(c)} | {d} |" for a, b, c, d in rows]
    ch = ["| Gate | Model | Rule |", "|---|---|---|"]
    ch += [f"| {k} | {'pass' if v else 'FAIL'} | {'pass' if out['rules']['checks'].get(k) else 'FAIL'} |"
           for k, v in mres["checks"].items()]
    by_rule = picked.groupby("strategy_id").agg(trades=("net", "size"), net_pts=("net", "mean"),
                                                win_pct=("y", "mean")).assign(win_pct=lambda d: 100 * d.win_pct)
    allr = oof.groupby("strategy_id").agg(all_trades=("net", "size"), all_net_pts=("net", "mean"))
    lines = [f"# Nifty index model: decision point 2 — **{out['status']}**", "",
             f"Payoff profile `{out['profile']}`, 1 lot futures, Zerodha charges + slippage. Dev period ends "
             f"{out['cut']}; walk-forward out-of-fold (OOF) results below cover the dev days after the first "
             f"{cfg['index_model']['min_train_days']} training days. Multiple-testing set for the deflated Sharpe: "
             f"{n_trials} rule x profile combinations.", "",
             "**What this means:** " + {
                 "NO_GO": "neither the model nor any plain rule clears the bar. Buy/sell alerts stay marked "
                          "PAPER (for watching and learning, not for real money). Levels, morning kit, sharp-move "
                          "alerts and reports still run.",
                 "GO_RULES": "a plain rule clears the bar but the model adds nothing; alerts use the rule.",
                 "GO_MODEL": "the model clears every gate and beats the plain rules; alerts may drop the PAPER tag."
             }[out["status"]], "",
             f"Best plain rule (picked on the earliest training days only): `{out['rules']['best_rule']}`. "
             f"Holdout opened: {'yes' if out['holdout_opened'] else 'no (other gates failed first)'}.", "",
             *tbl, "", *ch, "",
             "## Model picks by rule (OOF)", "", by_rule.join(allr, how="right").fillna(0).to_markdown(floatfmt=".1f"), "",
             "## CPCV path totals (net points)", "", ", ".join(f"{x:,.0f}" for x in model_paths), "",
             f"## Final model (fit on all dev days), cut-off {final.threshold_:.2f}, break-even {final.breakeven_:.2f}", "",
             "Largest weights (standardised features; + favours a winning trade):", "",
             final.coefs().head(12).to_frame("weight").to_markdown(floatfmt=".3f"), ""]
    p = PATHS.reports / "index_model_report.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    log.info("wrote %s", p)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    out = run()
    print(json.dumps({k: out[k] for k in ("status", "paper", "holdout_opened")}, indent=1))
    print("model checks:", out["model"]["checks"])
    print("model stats:", {k: round(v, 2) if isinstance(v, float) else v for k, v in out["model"]["stats"].items()})
    print("best rule", out["rules"]["best_rule"], {k: round(v, 2) if isinstance(v, float) else v
                                                    for k, v in out["rules"]["stats"].items()})


if __name__ == "__main__":
    main()
