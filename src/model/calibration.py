"""Probability calibration, decision thresholds and bet sizing (Phase 8.5).

Calibrators are fitted on predictions the model did NOT train on (the inner validation slice of
each training fold); evaluation is always on the outer test fold / holdout.
Thresholds p*_long and p*_short are chosen separately on the same inner slice by maximising the
SUM of net returns of the trades taken (not the mean - that would favour tiny lucky sets),
subject to a minimum number of trades; ties go to the higher threshold.
Bet sizing maps a calibrated p >= p* to a multiplier of base risk:
    binary   1.0
    sigmoid  min + (max - min) * (2 * Phi(z) - 1),  z = (p - p*) / sqrt(p (1 - p))   (AFML 10.1)
    kelly    f* = p - (1 - p) / b,  b = avg win / avg loss; multiplier = kelly_fraction * f* / risk
             clipped to [min, max]
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Calibrator:
    def __init__(self, method: str = "sigmoid"):
        self.method = method

    def fit(self, p_raw, y, w=None) -> "Calibrator":
        y = np.asarray(y)
        if len(np.unique(y)) < 2:
            self.method, self.const_ = "const", float(np.mean(y)) if len(y) else 0.5
            return self
        if self.method == "sigmoid":
            self.m_ = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p_raw).reshape(-1, 1), y, sample_weight=w)
        elif self.method == "linear_sigmoid":            # raw score is not a probability (e.g. rupees)
            x = np.asarray(p_raw, dtype=float)
            self.mu_, self.sd_ = float(np.mean(x)), float(np.std(x) or 1.0)
            self.m_ = LogisticRegression(C=1e6, max_iter=1000).fit(((x - self.mu_) / self.sd_).reshape(-1, 1), y,
                                                                    sample_weight=w)
        elif self.method == "isotonic":
            self.m_ = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(p_raw, y, sample_weight=w)
        elif self.method != "none":
            raise ValueError(self.method)
        return self

    def predict(self, p_raw) -> np.ndarray:
        p_raw = np.asarray(p_raw, dtype=float)
        if self.method == "none":
            return p_raw
        if self.method == "const":
            return np.full(len(p_raw), self.const_)
        if self.method == "sigmoid":
            return self.m_.predict_proba(_logit(p_raw).reshape(-1, 1))[:, 1]
        if self.method == "linear_sigmoid":
            return self.m_.predict_proba(((p_raw - self.mu_) / self.sd_).reshape(-1, 1))[:, 1]
        return self.m_.predict(p_raw)


def ece(p, y, bins: int = 10) -> float:
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(err)


def reliability(p, y, bins: int = 10) -> pd.DataFrame:
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = [{"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int((idx == b).sum()),
             "mean_p": float(p[idx == b].mean()), "hit_rate": float(y[idx == b].mean())}
            for b in range(bins) if (idx == b).any()]
    return pd.DataFrame(rows)


def choose_threshold(p, net_ret, grid: tuple, min_trades: int, fallback: float) -> float:
    p, r = np.asarray(p, dtype=float), np.asarray(net_ret, dtype=float)
    lo, hi, step = grid
    best_t, best_v = fallback, -np.inf
    for t in np.arange(lo, hi + 1e-9, step):
        m = p >= t
        if m.sum() < min_trades:
            continue
        v = r[m].sum()
        if v >= best_v:
            best_t, best_v = float(round(t, 6)), v
    return best_t


def payoff_stats(net_ret: pd.Series, family: pd.Series) -> dict[str, dict[str, float]]:
    out = {}
    for f, r in pd.concat([net_ret.rename("r"), family.rename("f")], axis=1).groupby("f")["r"]:
        w, l = r[r > 0], r[r <= 0]
        out[f] = {"avg_win": float(w.mean()) if len(w) else 0.0, "avg_loss": float(-l.mean()) if len(l) else 0.0}
    w, l = net_ret[net_ret > 0], net_ret[net_ret <= 0]
    out["_all"] = {"avg_win": float(w.mean()) if len(w) else 0.0, "avg_loss": float(-l.mean()) if len(l) else 0.0}
    return out


def expected_value(p, family, payoffs: dict) -> np.ndarray:
    fam = pd.Series(family).map(lambda f: payoffs.get(f, payoffs["_all"]))
    aw = np.array([d["avg_win"] for d in fam])
    al = np.array([d["avg_loss"] for d in fam])
    return np.asarray(p) * aw - (1 - np.asarray(p)) * al


def bet_size(p, threshold, scfg: dict, payoff_ratio=None, base_risk: float = 0.0075) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    thr = np.asarray(threshold, dtype=float)
    take = p >= thr
    mode, lo, hi = scfg["mode"], scfg["min_mult"], scfg["max_mult"]
    if mode == "binary":
        m = np.ones_like(p)
    elif mode == "sigmoid":
        z = (p - thr) / np.sqrt(np.clip(p * (1 - p), EPS, None))
        m = lo + (hi - lo) * (2 * stats.norm.cdf(z) - 1)
    elif mode == "kelly":
        b = np.asarray(payoff_ratio if payoff_ratio is not None else 1.0, dtype=float)
        f = p - (1 - p) / np.clip(b, EPS, None)
        m = np.clip(scfg.get("kelly_fraction", 0.25) * f / base_risk, lo, hi)
    else:
        raise ValueError(mode)
    return np.where(take, np.clip(m, lo, hi), 0.0)
