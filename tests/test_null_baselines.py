"""Shuffled-label smoke test: with y permuted inside the dev set, the full OOF pipeline (inside-fold
preprocessing + pruning + LightGBM + calibration + thresholds) must find nothing.

Assertions (judgement call vs. the original spec): OOF AUC within 0.5 +/- max(0.03, 3 SE), and the
signals the model takes must NOT earn more than all signals by more than 3 standard errors.
("Backtest return is negative" is not a valid leak test: a random filter of a profitable primary
strategy is still profitable.) A positive control plants a leaky feature and must be detected."""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.model import purged_cv as CV
from src.model.dataset import load_events, model_feature_list
from src.model.train import classif_metrics, oof_scores
from src.strategy import model_cfg


@pytest.fixture(scope="module")
def setup():
    cfg = json.loads(json.dumps(model_cfg()))
    cfg["model"]["lgbm"]["n_estimators"] = 300
    ev = load_events(cfg)
    ev["w"] = 1.0
    dev_i, _ = CV.holdout_split(ev, cfg["model"]["holdout_frac"])
    dev = ev.iloc[dev_i].reset_index(drop=True)
    splits = CV.walk_forward(dev, 3, cfg["model"]["cv"]["min_train_days"], cfg["model"]["cv"]["embargo_days"])
    params = {"max_depth": 4, "num_leaves": 15, "min_child_samples": 100, "reg_alpha": 1.0, "reg_lambda": 5.0,
              "colsample_bytree": 0.55, "subsample": 0.7, "learning_rate": 0.03}
    return cfg, dev, splits, model_feature_list(ev, cfg), params


def _auc_tol(y) -> float:
    n1, n0 = int(np.sum(y)), int(len(y) - np.sum(y))
    se = np.sqrt((n1 + n0 + 1) / (12 * n1 * n0))
    return max(0.03, 3 * se)


def test_shuffled_labels_have_no_skill(setup):
    cfg, dev, splits, feats, params = setup
    rng = np.random.default_rng(123)
    sh = dev.copy()
    sh["y"] = rng.permutation(sh["y"].to_numpy())
    sc, _ = oof_scores(sh, splits, feats, cfg, "lgbm", params)
    idx = sc.index
    m = classif_metrics(sh.loc[idx, "y"], sc["p_raw"])
    assert abs(m["auc"] - 0.5) <= _auc_tol(sh.loc[idx, "y"]), m
    taken = sc["take"].astype(bool)
    r_all = dev.loc[idx, "net_ret"]
    r_take = r_all[taken]
    if len(r_take) >= 30:
        se = r_all.std() / np.sqrt(len(r_take))
        assert r_take.mean() - r_all.mean() <= 3 * se, (r_take.mean(), r_all.mean(), se)


def test_planted_leak_is_detected(setup):
    """Positive control: the same harness must light up when a feature leaks the label."""
    cfg, dev, splits, feats, params = setup
    rng = np.random.default_rng(7)
    lk = dev.copy()
    lk["leak"] = lk["y"] + rng.normal(0, 0.5, len(lk))
    sc, _ = oof_scores(lk, splits, feats + ["leak"], cfg, "lgbm", params)
    m = classif_metrics(lk.loc[sc.index, "y"], sc["p_raw"])
    assert m["auc"] > 0.75, m
