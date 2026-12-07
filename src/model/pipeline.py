"""Inside-fold preprocessing (Phase 8.3). Everything here is FIT ON THE TRAINING ROWS OF ONE FOLD
and only applied to validation/test/holdout rows - no statistic ever sees evaluation data.

fit:
  1. numeric candidates -> drop columns missing in > max_missing of training rows or constant
  2. winsor bounds = training quantiles (winsor_q); medians for imputation (linear model only)
  3. collinearity pruning: features ranked by in-fold |Spearman IC| with the label (ties: less
     missing first); greedily keep a feature unless |rho| with an already-kept one > corr_threshold
  4. categorical vocabularies from training rows (symbol, if enabled, with a min-count; rare -> "rare")
  5. robust scaling (median / IQR) for the linear model
Tree output keeps NaN (LightGBM handles missing); linear output is imputed + scaled + one-hot.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def _rank_fill(x: pd.DataFrame, med: pd.Series) -> pd.DataFrame:
    return x.fillna(med).rank(pct=True)


class Preprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, numeric: list[str], categorical: list[str], winsor_q=(0.01, 0.99),
                 corr_threshold: float = 0.9, max_missing: float = 0.6, symbol_min_count: int = 200,
                 max_corr_rows: int = 50000, seed: int = 0):
        self.numeric = numeric
        self.categorical = categorical
        self.winsor_q = winsor_q
        self.corr_threshold = corr_threshold
        self.max_missing = max_missing
        self.symbol_min_count = symbol_min_count
        self.max_corr_rows = max_corr_rows
        self.seed = seed

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y=None):
        num = [c for c in self.numeric if c in X.columns]
        x = X[num].astype(float)
        miss = x.isna().mean()
        num = [c for c in num if miss[c] <= self.max_missing and x[c].nunique(dropna=True) > 1]
        x = x[num]
        self.lo_ = x.quantile(self.winsor_q[0])
        self.hi_ = x.quantile(self.winsor_q[1])
        xw = x.clip(self.lo_, self.hi_, axis=1)
        self.median_ = xw.median()
        sub = xw
        yy = None if y is None else pd.Series(np.asarray(y), index=X.index)
        if len(sub) > self.max_corr_rows:
            sub = sub.sample(self.max_corr_rows, random_state=self.seed)
        rk = _rank_fill(sub, self.median_)
        if yy is not None:
            ic = rk.corrwith(yy.loc[sub.index].rank(pct=True)).abs().fillna(0.0)
        else:
            ic = pd.Series(0.0, index=num)
        self.ic_ = ic
        order = sorted(num, key=lambda c: (-ic[c], miss[c], c))
        rho = rk.corr().abs().fillna(0.0)
        keep: list[str] = []
        self.dropped_ = {}
        for c in order:
            hit = [k for k in keep if rho.at[c, k] > self.corr_threshold]
            if hit:
                self.dropped_[c] = hit[0]
            else:
                keep.append(c)
        self.features_ = [c for c in num if c in keep]           # stable original order
        self.corr_ = rho.loc[self.features_, self.features_]
        self.cat_levels_ = {}
        for c in self.categorical:
            if c not in X.columns:
                continue
            vc = X[c].astype(str).value_counts()
            if c == "symbol":
                vc = vc[vc >= self.symbol_min_count]
            self.cat_levels_[c] = sorted(vc.index.tolist())
        xs = xw[self.features_].fillna(self.median_[self.features_])
        q1, q3 = xs.quantile(0.25), xs.quantile(0.75)
        self.scale_ = (q3 - q1).where((q3 - q1) > 0, xs.std().where(xs.std() > 0, 1.0))
        return self

    # ------------------------------------------------------------------ transform
    def _num(self, X: pd.DataFrame) -> pd.DataFrame:
        x = X.reindex(columns=self.features_).astype(float)
        return x.clip(self.lo_[self.features_], self.hi_[self.features_], axis=1)

    def _cat_codes(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c, levels in self.cat_levels_.items():
            m = {v: i for i, v in enumerate(levels)}
            s = X[c].astype(str) if c in X else pd.Series("nan", index=X.index)
            out[c] = s.map(m).astype(float)          # unknown -> NaN
        return pd.DataFrame(out, index=X.index)

    def transform_tree(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.concat([self._num(X), self._cat_codes(X)], axis=1)

    def transform_linear(self, X: pd.DataFrame) -> np.ndarray:
        x = self._num(X).fillna(self.median_[self.features_])
        x = (x - self.median_[self.features_]) / self.scale_[self.features_]
        parts = [x.to_numpy()]
        codes = self._cat_codes(X)
        for c, levels in self.cat_levels_.items():
            oh = np.zeros((len(X), len(levels)))
            v = codes[c].to_numpy()
            ok = np.isfinite(v)
            oh[np.flatnonzero(ok), v[ok].astype(int)] = 1.0
            parts.append(oh)
        return np.hstack(parts)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.transform_tree(X)

    @property
    def tree_columns(self) -> list[str]:
        return list(self.features_) + list(self.cat_levels_)

    @property
    def categorical_columns(self) -> list[str]:
        return list(self.cat_levels_)
