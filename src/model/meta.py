"""Fitted meta-model containers (kept in their own module so pickled bundles always load:
classes defined in a script run as __main__ would pickle under the wrong module name)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .calibration import bet_size, expected_value
from .pipeline import Preprocessor

EPS = 1e-6


@dataclass
class SubModel:
    kind: str                         # lgbm | logistic
    pre: Preprocessor
    model: object
    calibrators: dict
    cal_default: str
    thresholds: dict                  # side (+1/-1) -> p*
    payoffs: dict
    best_iter: int | None = None

    def raw(self, X: pd.DataFrame) -> np.ndarray:
        if self.kind == "lgbm":
            return self.model.predict(self.pre.transform_tree(X), num_iteration=self.best_iter)
        return self.model.predict_proba(self.pre.transform_linear(X))[:, 1]

    def contrib(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-feature log-odds contributions: exact TreeSHAP (LightGBM) or coef * x (logistic)."""
        if self.kind == "lgbm":
            Xt = self.pre.transform_tree(X)
            c = self.model.predict(Xt, num_iteration=self.best_iter, pred_contrib=True)
            return pd.DataFrame(c[:, :-1], columns=Xt.columns, index=X.index)
        xl = self.pre.transform_linear(X)
        names = list(self.pre.features_) + [f"{c}={v}" for c, lv in self.pre.cat_levels_.items() for v in lv]
        return pd.DataFrame(xl * self.model.coef_[0], columns=names, index=X.index)


@dataclass
class MetaModel:
    route: str                        # pooled | per_family
    subs: dict
    sizing: dict
    base_risk: float
    features: list
    info: dict = field(default_factory=dict)

    def _keys(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), "all", dtype=object) if self.route == "pooled" else X["family"].to_numpy()

    def score(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        out["p_raw"], out["p"], out["threshold"], out["ev_score"], out["payoff_ratio"] = np.nan, np.nan, 1.0, np.nan, 1.0
        keys = self._keys(X)
        for key in pd.unique(keys):
            sub = self.subs.get(key)
            if sub is None:
                continue
            m = keys == key
            xi = X.loc[m]
            pr = sub.raw(xi)
            out.loc[m, "p_raw"] = pr
            for meth, cal in sub.calibrators.items():
                out.loc[m, f"p_{meth}"] = cal.predict(pr)
            p = out.loc[m, f"p_{sub.cal_default}"].to_numpy()
            out.loc[m, "p"] = p
            out.loc[m, "threshold"] = xi["side"].map(sub.thresholds).fillna(1.0).to_numpy()
            out.loc[m, "ev_score"] = expected_value(p, xi["family"].to_numpy(), sub.payoffs)
            pay = [sub.payoffs.get(f, sub.payoffs["_all"]) for f in xi["family"]]
            out.loc[m, "payoff_ratio"] = [d["avg_win"] / max(d["avg_loss"], EPS) for d in pay]
        out["take"] = out["p"].fillna(0) >= out["threshold"]
        out["size_mult"] = bet_size(out["p"].fillna(0), out["threshold"], self.sizing, out["payoff_ratio"], self.base_risk)
        return out
