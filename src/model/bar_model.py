"""Bar-level model: reads EVERY 5-minute bar and decides BUY / SELL / nothing (no rule triggers).

    .venv/Scripts/python -m src.model.bar_model            # -> reports/index_bar_model_report.md
                                                           #    models/index_m/<run>/bundle.pkl, LATEST
                                                           #    models/index/gate_status.json

Pipeline (Lopez de Prado triple barrier + purged CV; FreqAI-style multi-timeframe features; LightGBM
as in Microsoft Qlib's strongest tabular baselines):
  1. Track N (src/features/index_intraday.py) + Track M extras (src/features/bar_features.py)
  2. Per-bar labels for both sides under each payoff profile (src/labels/bar_labels.py),
     judged on ATM-option net P&L per lot (futures net on expiry day)
  3. Two LightGBM classifiers: P(long trade wins after costs), P(short trade wins after costs),
     uniqueness-weighted (overlapping labels), isotonic calibration and a probability cut-off chosen
     on the last 25% of each training window (never on test days)
  4. Decision per bar: one side clears its cut-off (not both), same-side cool-down, daily cap,
     no signal when the bar looks unlike the training data (outlier share)
  5. Profile chosen on dev days only (quick walk-forward), then frozen; full walk-forward OOF,
     CPCV paths, shuffled-label null, deflated Sharpe over every profile tried, PBO over cut-offs,
     holdout opened only if everything else passes (src/model/gates.py)
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..backtest import metrics as M
from ..common.config import PATHS
from ..features.bar_features import add_bar_features
from ..labels.bar_labels import label_bars, profiles_cfg
from ..strategy import model_cfg
from . import purged_cv as cv
from .calibration import Calibrator, choose_threshold, reliability
from .gates import evaluate_gates
from .sample_weights import average_uniqueness

log = logging.getLogger("bar_model")
MODELS = PATHS.reports.parent / "models"
BUNDLE_DIR = MODELS / "index_m"
GATE_FILE = MODELS / "index" / "gate_status.json"
SIDE_NAME = {1: "L", -1: "S"}


# ------------------------------------------------------------------ data
def load_track_m(cfg: dict) -> pd.DataFrame:
    tn = pd.read_parquet(PATHS.features / cfg["data"]["track"])
    tn["date"] = pd.to_datetime(tn["date"])
    return add_bar_features(tn, cfg)


def feature_list(tm: pd.DataFrame, cfg: dict) -> list[str]:
    ex = set(cfg["bar_model"]["exclude"])
    return [c for c in tm.columns if c not in ex and pd.api.types.is_numeric_dtype(tm[c])
            and not pd.api.types.is_bool_dtype(tm[c])]


def build_dataset(cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    t0 = time.time()
    tm = load_track_m(cfg)
    feats = feature_list(tm, cfg)
    lab = label_bars(tm, cfg)
    lab = lab.drop(columns=[c for c in lab.columns if c.endswith(("_stop", "_exit_px", "_bars", "_opt", "_premium"))])
    ds = lab.merge(tm[["bar_start", "date"] + feats], on="bar_start", how="left")
    ds = ds[ds["path_ok"]].sort_values("bar_start").reset_index(drop=True)
    log.info("dataset: %d bars x %d features, %d days (%.0fs)", len(ds), len(feats), ds["date"].nunique(),
             time.time() - t0)
    return ds, feats


def side_frame(ds: pd.DataFrame, prof: str, side: int) -> pd.DataFrame:
    """Columns the side model needs: y, net (Rs/lot), net2, exit_time (for purging/weights)."""
    k = f"{prof}_{SIDE_NAME[side]}"
    f = pd.DataFrame({"date": ds["date"], "entry_time": ds["entry_time"], "exit_time": ds[f"{k}_exit_time"],
                      "net": ds[f"{k}_net"], "net2": ds[f"{k}_net2"], "ok": ds[f"{k}_ok"]})
    f["y"] = (f["net"] > 0).astype(int)
    return f


# ------------------------------------------------------------------ model
class SideModel:
    """LightGBM + calibration + cut-off for one side and one payoff profile.

    objective (bar_model.objective):
      classify (default) P(trade wins after costs)
      regress            expected rupees after costs (winsorised 1-99%); ranks big wins above small ones
    """

    def __init__(self, cfg: dict, feats: list[str]):
        self.bm = cfg["bar_model"]
        self.feats = feats
        self.objective = self.bm.get("objective", "classify")

    @property
    def obj(self) -> str:                              # bundles saved before `objective` existed -> classify
        return self.__dict__.get("objective", "classify")

    def _lgb(self, X, y, w):
        if self.obj == "regress":
            return lgb.LGBMRegressor(**self.bm["lgbm"]).fit(X, y, sample_weight=w)
        return lgb.LGBMClassifier(**self.bm["lgbm"]).fit(X, y, sample_weight=w)

    def _raw(self, X) -> np.ndarray:
        if self.obj == "regress":
            return self.m_.predict(X)
        return self.m_.predict_proba(X)[:, 1]

    def fit(self, X: pd.DataFrame, s: pd.DataFrame) -> "SideModel":
        ok = s["ok"].to_numpy(bool)
        X, s = X[ok], s[ok]
        days = np.sort(s["date"].unique())
        inner = days[int(len(days) * 0.75)]
        a, b = (s["date"] < inner).to_numpy(), (s["date"] >= inner).to_numpy()
        w = average_uniqueness(s[["entry_time", "exit_time"]].iloc[np.flatnonzero(a)])
        if self.obj == "regress":
            net = s["net"].to_numpy()[a]
            lo, hi = np.nanpercentile(net, [1, 99])
            target = np.clip(net, lo, hi)
        else:
            target = s["y"].to_numpy()[a]
        self.m_ = self._lgb(X[a], target, w / w.mean())
        raw_b = self._raw(X[b])
        method = self.bm.get("calibration", "isotonic")
        if self.obj == "regress" and method == "sigmoid":
            method = "linear_sigmoid"                      # raw = rupees, not a probability
        self.cal_ = Calibrator(method).fit(raw_b, s["y"].to_numpy()[b])
        pb = self.cal_.predict(raw_b)
        win, loss = s.loc[s.net > 0, "net"], -s.loc[s.net <= 0, "net"]
        aw, al = (win.mean() if len(win) else 0.0), (loss.mean() if len(loss) else 0.0)
        self.breakeven_ = float(al / (aw + al)) if aw + al > 0 else 0.5
        self.avg_win_, self.avg_loss_ = float(aw), float(al)
        self.threshold_ = choose_threshold(pb, s["net"].to_numpy()[b], tuple(self.bm["threshold_grid"]),
                                           self.bm["min_trades_inner"], 1.01)
        self.threshold_ = max(self.threshold_, self.breakeven_)
        q = X[a].quantile([0.01, 0.99])
        self.q01_, self.q99_ = q.iloc[0].to_numpy(), q.iloc[1].to_numpy()
        return self

    def raw(self, X: pd.DataFrame) -> np.ndarray:
        """Uncalibrated LightGBM score (used for rate cut-offs: no calibration ties)."""
        return self._raw(X[self.feats])

    def prob(self, raw) -> np.ndarray:
        """Calibrated probability of a raw score (what the card shows)."""
        return self.cal_.predict(np.asarray(raw, dtype=float))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.cal_.predict(self.raw(X))

    def contrib(self, X: pd.DataFrame) -> pd.DataFrame:
        """TreeSHAP contributions (log-odds) per feature for each row."""
        c = self.m_.booster_.predict(X[self.feats], pred_contrib=True)
        return pd.DataFrame(c[:, :-1], columns=self.feats, index=X.index)

    def outlier_frac(self, X: pd.DataFrame) -> np.ndarray:
        v = X[self.feats].to_numpy(dtype=float)
        out = (v < self.q01_) | (v > self.q99_)
        n = np.isfinite(v).sum(1)
        return np.where(n > 0, out.sum(1) / np.maximum(n, 1), 1.0)


def select_signals(df: pd.DataFrame, bm: dict) -> pd.DataFrame:
    """df (sorted by bar_start): date, pL, pS, thrL, thrS, out (outlier share). One BUY/SELL per bar
    at most; both sides above their cut-off -> nothing; same-side cool-down; daily cap.
    The live session calls the same function on today's rows, so offline = live."""
    cool, cap, omax = int(bm["cooldown_bars"]), int(bm["max_signals_per_day"]), float(bm["outlier_max_frac"])
    rows = []
    for _, g in df.groupby("date", sort=True):
        last, n = {1: -10 ** 9, -1: -10 ** 9}, 0
        for j, (i, pl, ps, tl, ts, ol) in enumerate(zip(g.index, g["pL"], g["pS"], g["thrL"], g["thrS"], g["out"])):
            if n >= cap:
                break
            lo, sh = pl >= tl, ps >= ts
            if lo == sh or ol > omax:
                continue
            side = 1 if lo else -1
            if j - last[side] < cool:
                continue
            rows.append((i, side, pl if lo else ps))
            last[side], n = j, n + 1
    return pd.DataFrame(rows, columns=["row", "side", "p"])


def trades_from(picks: pd.DataFrame, ds: pd.DataFrame, prof: str) -> pd.DataFrame:
    if picks.empty:
        return pd.DataFrame(columns=["date", "side", "p", "net", "net2", "fut", "pts", "reason", "y"])
    r = ds.loc[picks["row"].to_numpy()]
    out = pd.DataFrame({"row": picks["row"].to_numpy(), "date": r["date"].to_numpy(),
                        "bar_start": r["bar_start"].to_numpy(), "entry_time": r["entry_time"].to_numpy(),
                        "side": picks["side"].to_numpy(), "p": picks["p"].to_numpy()})
    long = out["side"].to_numpy() == 1
    for col in ("net", "net2", "fut", "pts", "reason", "exit_time", "risk"):
        out[col] = np.where(long, r[f"{prof}_L_{col}"].to_numpy(), r[f"{prof}_S_{col}"].to_numpy())
    out["y"] = (out["net"] > 0).astype(int)
    return out


def flat_only(t: pd.DataFrame) -> pd.DataFrame:
    """One open trade at a time (what a single trader can take): a signal that arrives while the
    previous kept trade is still open is skipped."""
    if len(t) < 2:
        return t
    t = t.sort_values("entry_time")
    ent = t["entry_time"].to_numpy()
    ext = t["exit_time"].to_numpy()
    keep = np.zeros(len(t), bool)
    busy = None
    for i in range(len(t)):
        if busy is None or ent[i] >= busy:
            keep[i] = True
            busy = ext[i]
    return t[keep]


def trade_stats(t: pd.DataFrame) -> dict:
    if not len(t):
        return {"trades": 0, "win_%": np.nan, "breakeven_%": np.nan, "net_rs": np.nan, "net_rs_2x": np.nan,
                "total_rs": 0.0, "fut_net_rs": np.nan, "per_day": 0.0}
    win, loss = t.loc[t.net > 0, "net"], -t.loc[t.net <= 0, "net"]
    aw, al = (win.mean() if len(win) else 0.0), (loss.mean() if len(loss) else 0.0)
    mon = t.groupby(pd.to_datetime(t["date"]).dt.to_period("M"))["net"].sum()
    return {"trades": len(t), "win_%": 100 * len(win) / len(t), "months_pos_%": 100 * float((mon > 0).mean()),
            "breakeven_%": 100 * al / (aw + al) if aw + al > 0 else np.nan,
            "avg_win_rs": aw, "avg_loss_rs": al, "net_rs": float(t["net"].mean()),
            "net_rs_2x": float(t["net2"].mean()), "total_rs": float(t["net"].sum()),
            "fut_net_rs": float(t["fut"].mean()), "pts": float(t["pts"].mean())}


def daily(t: pd.DataFrame, days) -> pd.Series:
    return t.groupby("date")["net"].sum().reindex(pd.DatetimeIndex(days), fill_value=0.0)


def fit_pair(ds, X, prof, cfg, feats, idx) -> dict[int, SideModel]:
    models = {sd: SideModel(cfg, feats).fit(X.iloc[idx], side_frame(ds.iloc[idx], prof, sd)) for sd in (1, -1)}
    rates = cfg["bar_model"].get("rates") or []
    if rates:
        cuts = rate_cutoffs(models, ds.iloc[idx], X.iloc[idx], prof, cfg, rates)
        for sd in (1, -1):
            models[sd].rate_thr_ = {r: cuts[r][sd] for r in rates}
            models[sd].rate_inner_ = {r: cuts[r]["inner_rate"] for r in rates}
    return models


def rate_cutoffs(models, ds_tr, X_tr, prof, cfg, rates) -> dict:
    """Raw-score cut-offs that give about `rate` trades a day on the LAST 25% of the training days
    (the block the models did not train on; test days are never seen). Both sides use the same
    score quantile; the search runs the real selection (cool-down, cap, one open trade)."""
    bm = cfg["bar_model"]
    days = np.sort(ds_tr["date"].unique())
    inner = days[int(len(days) * 0.75)]
    m = (ds_tr["date"] >= inner).to_numpy()
    sub, Xs = ds_tr[m], X_tr[m]
    rL, rS = models[1].raw(Xs), models[-1].raw(Xs)
    base = pd.DataFrame({"date": sub["date"].to_numpy(), "pL": rL, "pS": rS,
                         "out": models[1].outlier_frac(Xs)}, index=sub.index)
    n_days = max(sub["date"].nunique(), 1)

    def achieved(q):
        tl, ts = float(np.quantile(rL, q)), float(np.quantile(rS, q))
        t = trades_from(select_signals(base.assign(thrL=tl, thrS=ts), bm), sub, prof)
        if bm.get("one_position") and len(t):
            t = flat_only(t)
        return len(t) / n_days, tl, ts

    out = {}
    for r in rates:
        lo, hi = 0.5, 1.0 - 1e-6                     # achieved() falls as q rises
        best = None
        for _ in range(22):
            q = 0.5 * (lo + hi)
            a, tl, ts = achieved(q)
            if best is None or abs(a - r) < abs(best[0] - r):
                best = (a, tl, ts)
            if a > r:
                lo = q
            else:
                hi = q
        out[r] = {1: best[1], -1: best[2], "inner_rate": best[0]}
    return out


def score(models: dict[int, SideModel], X: pd.DataFrame, dates: pd.Series, rate: float | None = None) -> pd.DataFrame:
    """Scores + cut-offs for select_signals. rate=None: calibrated p vs the money cut-off;
    rate=r: raw score vs the cut-off that gives about r trades a day."""
    if rate is None:
        return pd.DataFrame({"date": dates.to_numpy(), "pL": models[1].predict(X), "pS": models[-1].predict(X),
                             "thrL": models[1].threshold_, "thrS": models[-1].threshold_,
                             "out": models[1].outlier_frac(X)}, index=X.index)
    return pd.DataFrame({"date": dates.to_numpy(), "pL": models[1].raw(X), "pS": models[-1].raw(X),
                         "thrL": models[1].rate_thr_[rate], "thrS": models[-1].rate_thr_[rate],
                         "out": models[1].outlier_frac(X)}, index=X.index)


def walk_forward(ds, X, prof, cfg, feats, n_folds, shuffle_seed=None, rates=None) -> pd.DataFrame:
    """OOF scores on dev days after `min_train_days` (purged + embargoed). With `rates`, also the
    raw scores and each rate's cut-offs (columns rL, rS, thrL@r, thrS@r) from the same fold models."""
    bm = cfg["bar_model"]
    cfg = {**cfg, "bar_model": {**bm, "rates": list(rates or [])}}
    ev = side_frame(ds, prof, 1)
    ev["exit_time"] = np.maximum(ev["exit_time"], side_frame(ds, prof, -1)["exit_time"])
    splits = cv.walk_forward(ev, n_folds, bm["min_train_days"], bm["embargo_days"])
    dsx = ds
    if shuffle_seed is not None:                 # null test: break the link between features and outcome
        rng = np.random.default_rng(shuffle_seed)
        perm = rng.permutation(len(ds))
        dsx = ds.copy()
        for c in [c for c in ds.columns if c.startswith(f"{prof}_")]:
            dsx[c] = ds[c].to_numpy()[perm]
    parts = []
    for k, s in enumerate(splits):
        m = fit_pair(dsx, X, prof, cfg, feats, s.train)
        Xt = X.iloc[s.test]
        te = score(m, Xt, ds["date"].iloc[s.test])
        te["fold"] = k
        if rates:
            te["rL"], te["rS"] = m[1].raw(Xt), m[-1].raw(Xt)
            for r in rates:
                te[f"thrL@{r}"], te[f"thrS@{r}"] = m[1].rate_thr_[r], m[-1].rate_thr_[r]
        parts.append(te)
        log.info("  %s fold %d: train %d test %d cut-offs L %.2f S %.2f%s", prof, k, len(s.train), len(s.test),
                 m[1].threshold_, m[-1].threshold_,
                 "" if not rates else " | inner trades/day " + ", ".join(
                     f"{r}->{m[1].rate_inner_[r]:.2f}" for r in rates))
    return pd.concat(parts).sort_index()


def rate_view(oof: pd.DataFrame, rate: float) -> pd.DataFrame:
    """OOF frame for select_signals at one trade-rate cut-off (raw scores)."""
    return pd.DataFrame({"date": oof["date"], "pL": oof["rL"], "pS": oof["rS"], "thrL": oof[f"thrL@{rate}"],
                         "thrS": oof[f"thrS@{rate}"], "out": oof["out"]}, index=oof.index)


def evaluate(oof: pd.DataFrame, ds, prof, cfg, rate: float | None = None) -> tuple[pd.DataFrame, dict]:
    bm = cfg["bar_model"]
    view = oof if rate is None else rate_view(oof, rate)
    picks = select_signals(view, bm)
    t = trades_from(picks, ds, prof)
    if rate is not None and bm.get("one_position") and len(t):
        t = flat_only(t)
    st = trade_stats(t)
    st["per_day"] = len(t) / max(oof["date"].nunique(), 1)
    return t, st


def cpcv_paths(ds, X, prof, cfg, feats, rate: float | None = None) -> list[float]:
    bm = cfg["bar_model"]
    cfg = {**cfg, "bar_model": {**bm, "rates": [] if rate is None else [rate]}}
    ev = side_frame(ds, prof, 1)
    ev["exit_time"] = np.maximum(ev["exit_time"], side_frame(ds, prof, -1)["exit_time"])
    c = bm["cpcv"]
    splits, paths = cv.cpcv(ev, c["n_groups"], c["k_test"], bm["embargo_days"])
    gid = cv.group_of_day(ev, c["n_groups"])
    per = []
    for i, s in enumerate(splits):
        m = fit_pair(ds, X, prof, cfg, feats, s.train)
        sc = score(m, X.iloc[s.test], ds["date"].iloc[s.test], rate)
        t = trades_from(select_signals(sc, bm), ds, prof)
        if rate is not None and bm.get("one_position") and len(t):
            t = flat_only(t)
        g = gid[t["row"].to_numpy()] if len(t) else np.array([])
        per.append({grp: float(t["net"].to_numpy()[g == grp].sum()) if len(t) else 0.0 for grp in s.test_groups})
        log.info("  cpcv split %d/%d", i + 1, len(splits))
    return [sum(per[path[g]][g] for g in range(c["n_groups"])) for path in paths]


# ------------------------------------------------------------------ main
def run(cfg: dict | None = None, quick: bool = False) -> dict:
    cfg = cfg or model_cfg("index.yaml")
    bm = cfg["bar_model"]
    ds, feats = build_dataset(cfg)
    days = np.sort(ds["date"].unique())
    cut = pd.Timestamp(days[int(len(days) * (1 - cfg["model"]["holdout_frac"]))])
    dev_mask = (ds["date"] < cut).to_numpy()
    dev = ds[dev_mask].reset_index(drop=True)
    hold = ds[~dev_mask].reset_index(drop=True)
    Xd, Xh = dev[feats].astype("float32"), hold[feats].astype("float32")

    # 1) profile choice on dev only (quick walk-forward); every profile is a trial for the DSR
    sel, trial_sr = {}, []
    for prof in profiles_cfg(cfg):
        oof = walk_forward(dev, Xd, prof, cfg, feats, bm["select_folds"])
        t, st = evaluate(oof, dev, prof, cfg)
        r = daily(t, np.sort(oof["date"].unique()))
        trial_sr.append(M.sharpe(r, ann=False))
        sel[prof] = st
        log.info("profile %s: %s", prof, {k: round(v, 2) if isinstance(v, float) else v for k, v in st.items()})
        if quick:
            break
    ok = {p: s for p, s in sel.items() if s["trades"] >= bm["min_trades_inner"]}
    prof = max(ok or sel, key=lambda p: (ok or sel)[p]["net_rs"] if np.isfinite((ok or sel)[p]["net_rs"]) else -1e9)
    log.info("chosen profile: %s", prof)

    # 2) full walk-forward OOF for the chosen profile
    oof = walk_forward(dev, Xd, prof, cfg, feats, bm["n_folds"])
    t, st = evaluate(oof, dev, prof, cfg)
    oof_days = np.sort(oof["date"].unique())
    r_model = daily(t, oof_days)
    grid = np.arange(0.45, 0.801, 0.025)
    pbo_mat = pd.DataFrame({f"t{x:.3f}": daily(trades_from(select_signals(oof.assign(thrL=x, thrS=x), bm), dev, prof),
                                                oof_days) for x in grid})
    # 3) null: shuffled outcomes should give nothing
    null = walk_forward(dev, Xd, prof, cfg, feats, bm["select_folds"], shuffle_seed=7)
    _, null_st = evaluate(null, dev, prof, cfg)
    # 4) CPCV
    paths = [] if quick else cpcv_paths(dev, Xd, prof, cfg, feats)
    model_res = {"oof_trades": st["trades"], "oof_net_2x": st["net_rs_2x"],
                 "cpcv_pos_frac": float(np.mean(np.array(paths) > 0)) if paths else np.nan,
                 "dsr": M.dsr(r_model.to_numpy(), trial_sr + [M.sharpe(r_model, ann=False)], len(trial_sr) + 1),
                 "pbo": M.pbo(pbo_mat)["pbo"], "dev_net": st["net_rs"], "holdout_trades": 0, "holdout_net": np.nan}

    # 5) final model on all dev days; holdout opened only if every other check passes
    final = fit_pair(dev, Xd, prof, cfg, feats, np.arange(len(dev)))
    pre = evaluate_gates(model_res, None, cfg.get("gates"))
    hs = None
    if all(v for k, v in pre["model_checks"].items() if k != "holdout"):
        hsc = score(final, Xh, hold["date"])
        ht, hs = evaluate(hsc, hold, prof, cfg)
        model_res.update(holdout_trades=hs["trades"], holdout_net=hs["net_rs"])
    gate = evaluate_gates(model_res, None, cfg.get("gates"))

    # confidence buckets for the card ("model's past signals at this confidence")
    hist = (t.assign(bucket=(t["p"] // 0.05) * 0.05).groupby(["side", "bucket"])
            .agg(n=("net", "size"), win=("y", "mean"), net_rs=("net", "mean")).reset_index())
    run_id = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y%m%d-%H%M%S")
    bundle = {"run_id": run_id, "profile": prof, "profile_cfg": profiles_cfg(cfg)[prof], "feats": feats,
              "models": final, "hist": hist, "oof_stats": st, "status": gate["status"], "paper": gate["paper"],
              "bar_model_cfg": bm, "cut": str(cut.date())}
    d = BUNDLE_DIR / run_id
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "bundle.pkl", "wb") as fh:
        pickle.dump(bundle, fh)
    (BUNDLE_DIR / "LATEST").write_text(run_id, encoding="utf-8")
    out = {"status": gate["status"], "paper": gate["paper"], "source": "bar_model", "run_id": run_id,
           "profile": prof, "asof": str(pd.Timestamp.now(tz="Asia/Kolkata").floor("s")), "cut": str(cut.date()),
           "model": {**model_res, "stats": st, "checks": gate["model_checks"],
                     "threshold": {"L": final[1].threshold_, "S": final[-1].threshold_},
                     "breakeven": {"L": final[1].breakeven_, "S": final[-1].breakeven_}},
           "null": null_st, "profiles": sel, "holdout_opened": hs is not None, "holdout": hs}
    GATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    GATE_FILE.write_text(json.dumps(_clean(out), indent=2), encoding="utf-8")
    write_report(out, t, oof, dev, prof, final, paths, len(trial_sr) + 1)
    return out


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    return o


def write_report(out, t, oof, dev, prof, final, paths, n_trials) -> None:
    def f(v, d=1):
        return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (
            f"{v:,.{d}f}" if isinstance(v, (float, np.floating)) else str(v))
    m, st, ns = out["model"], out["model"]["stats"], out["null"]
    lot_note = "rupees per 1 lot (65 units), ATM option bought (futures on expiry day), after charges + slippage"
    prow = ["| Profile | Stop (x daily ATR) | Target (x risk) | Trades | Per day | Win % | Needs % | Net Rs/trade |",
            "|---|---|---|---|---|---|---|---|"]
    from ..strategy import model_cfg as _mc
    pc = profiles_cfg(_mc("index.yaml"))
    for p, s in out["profiles"].items():
        prow.append(f"| {p}{' **(chosen)**' if p == prof else ''} | {pc[p]['k']} | {pc[p]['rr']} | {s['trades']} | "
                    f"{f(s.get('per_day'), 2)} | {f(s['win_%'])} | {f(s['breakeven_%'])} | {f(s['net_rs'])} |")
    checks = ["| Gate | Result |", "|---|---|"] + [f"| {k} | {'pass' if v else 'FAIL'} |" for k, v in m["checks"].items()]
    rel = reliability(t["p"], t["y"]) if len(t) else pd.DataFrame()
    imp = pd.Series(final[1].m_.booster_.feature_importance("gain"), index=final[1].feats)
    imp_s = pd.Series(final[-1].m_.booster_.feature_importance("gain"), index=final[-1].feats)
    top = pd.DataFrame({"BUY model": imp.sort_values(ascending=False).head(15).index,
                        "SELL model": imp_s.sort_values(ascending=False).head(15).index})
    by_side = t.groupby("side").agg(trades=("net", "size"), win=("y", "mean"), net_rs=("net", "mean")) if len(t) else pd.DataFrame()
    by_reason = t["reason"].value_counts() if len(t) else pd.Series(dtype=int)
    verdict = {"NO_GO": "the model does NOT beat costs out of sample. Signals stay PAPER (watch and learn, not money).",
               "GO_MODEL": "the model passes every gate; signals may drop the PAPER tag.",
               "GO_RULES": "n/a"}[out["status"]]
    lines = [
        f"# Nifty bar-level model — **{out['status']}**", "",
        f"Run `{out['run_id']}` · dev days before {out['cut']} · holdout opened: "
        f"{'yes' if out['holdout_opened'] else 'no (other gates failed first)'}", "",
        f"**What this means:** {verdict}", "",
        "The model scores every 5-minute bar 09:25-14:30 for a BUY and a SELL trade (entry next bar's open). "
        f"Money is in {lot_note}.", "",
        "## Payoff profiles tried (dev days, quick 3-fold walk-forward; one is chosen, then frozen)", "", *prow, "",
        f"## Chosen profile `{prof}`: full walk-forward, out-of-sample", "",
        "| | Model | Shuffled-outcome null |", "|---|---|---|",
        f"| Signals | {st['trades']} ({f(st['per_day'], 2)} per day) | {ns['trades']} |",
        f"| Win % | {f(st['win_%'])} | {f(ns['win_%'])} |",
        f"| Win % needed to break even | {f(st['breakeven_%'])} | {f(ns['breakeven_%'])} |",
        f"| Avg win / avg loss (Rs) | {f(st.get('avg_win_rs'), 0)} / {f(st.get('avg_loss_rs'), 0)} | – |",
        f"| Net Rs per trade (options) | {f(st['net_rs'])} | {f(ns['net_rs'])} |",
        f"| Net Rs per trade at 2x slippage | {f(st['net_rs_2x'])} | {f(ns['net_rs_2x'])} |",
        f"| Net Rs per trade if done in futures | {f(st['fut_net_rs'])} | – |",
        f"| Total Rs (1 lot, all signals) | {f(st['total_rs'], 0)} | {f(ns['total_rs'], 0)} |", "",
        f"Cut-offs (final model): BUY p >= {m['threshold']['L']:.2f} (break-even {m['breakeven']['L']:.2f}), "
        f"SELL p >= {m['threshold']['S']:.2f} (break-even {m['breakeven']['S']:.2f}).", "",
        *checks, "",
        f"CPCV path totals (Rs): {', '.join(f'{x:,.0f}' for x in paths) or 'not run'} · deflated Sharpe over "
        f"{n_trials} trials: {f(m['dsr'], 3)} · PBO: {f(m['pbo'], 2)}", "",
        "## Calibration (OOF signals): does '64% confident' mean 64% wins?", "",
        rel.to_markdown(index=False, floatfmt=".2f") if len(rel) else "no signals", "",
        "## By side / how trades ended", "",
        by_side.to_markdown(floatfmt=".2f") if len(by_side) else "–", "",
        by_reason.to_frame("trades").to_markdown() if len(by_reason) else "–", "",
        "## Most-used features (gain)", "", top.to_markdown(index=False), "",
        "## Notes", "",
        "- Option P&L uses an ATM approximation (premium from VIX and days to expiry, delta 0.5, time decay). "
        "Checked against real NIFTY ATM closing premiums (Jul 2024+): within about ±10% at 1-3 days to expiry and "
        "about 15% high at 4-8 days (higher premium -> slightly more decay charged, i.e. conservative).",
        "- Constituent breadth and F&O features exist only from 2024; LightGBM handles the missing years natively.",
        "- Research benchmark: 5-minute index direction models typically reach 50-54%; a credible edge must "
        "survive costs out of sample, which is what the gates test.", ""]
    (PATHS.reports / "index_bar_model_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="index.yaml")
    ap.add_argument("--quick", action="store_true", help="one profile, no CPCV (smoke test)")
    ap.add_argument("--study", choices=["frequency"], default=None,
                    help="frequency: trades-a-day vs money study (reports/index_frequency_study.md)")
    ap.add_argument("--variant", default="base", help="name of this study design (trial ledger key)")
    ap.add_argument("--profiles", default=None, help="comma-separated subset of profiles (smoke tests)")
    ap.add_argument("--objective", choices=["classify", "regress"], default=None,
                    help="classify = P(win after costs); regress = expected rupees after costs")
    ap.add_argument("--itm", type=float, default=None, help="option strike this many points in the money")
    ap.add_argument("--option-dir", choices=["buy", "sell"], default=None,
                    help="buy = call for BUY / put for SELL; sell = put for BUY / call for SELL (collects decay)")
    ap.add_argument("--wing", type=float, default=None, help="sell only: protective option this many points OTM")
    ap.add_argument("--option-time", choices=["session", "calendar", "measured"], default=None,
                    help="intraday time-decay clock for option money (measured = configs/iv_ratio.json 'clock')")
    a = ap.parse_args()
    if a.study == "frequency":
        from src.model import bar_frequency as bf
        cfg = model_cfg(a.config.replace("configs/", ""))
        if a.objective:
            cfg = {**cfg, "bar_model": {**cfg["bar_model"], "objective": a.objective}}
        if a.itm is not None:
            cfg = {**cfg, "instrument": {**cfg["instrument"], "option_itm_pts": a.itm}}
        if a.option_time:
            cfg = {**cfg, "instrument": {**cfg["instrument"], "option_time": a.option_time}}
        if a.option_dir:
            cfg = {**cfg, "instrument": {**cfg["instrument"], "option_dir": a.option_dir}}
        if a.wing is not None:
            cfg = {**cfg, "instrument": {**cfg["instrument"], "option_wing_pts": a.wing}}
        out = bf.run_study(cfg, a.variant, a.profiles.split(",") if a.profiles else None)
        print("status:", out["status"], "| trials:", out["n_trials"], "| PBO:", round(out["pbo"], 3))
        print(out["table"].sort_values("net_rs", ascending=False)[
            ["profile", "rate", "trades", "per_day", "win_%", "breakeven_%", "net_rs", "net_rs_2x", "fut_net_rs",
             "rand_net_rs", "rand_net_p95"]].head(12).round(2).to_string(index=False))
        for f in out["finals"]:
            print("finalist", f["profile"], f["rate"], {k: ("pass" if v else "FAIL") for k, v in f["checks"].items()})
        return
    # run through the importable module (not __main__) so the pickled bundle loads in the live process
    from src.model import bar_model as mod
    out = mod.run(model_cfg(a.config.replace("configs/", "")), quick=a.quick)
    print(json.dumps(_clean({k: out[k] for k in ("status", "profile", "holdout_opened")}), indent=1))
    print("checks:", out["model"]["checks"])
    print("oof:", {k: round(v, 2) if isinstance(v, float) else v for k, v in out["model"]["stats"].items()})
    print("null:", {k: round(v, 2) if isinstance(v, float) else v for k, v in out["null"].items()})


if __name__ == "__main__":
    main()
