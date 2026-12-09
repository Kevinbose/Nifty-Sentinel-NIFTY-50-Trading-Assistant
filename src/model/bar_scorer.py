"""Live side of the bar-level model: load the promoted bundle, score today's Track M rows, pick
signals with the SAME `select_signals` used in the offline evaluation, explain one bar (TreeSHAP)."""
from __future__ import annotations

import logging
import pickle
from functools import lru_cache

import numpy as np
import pandas as pd

from .bar_model import BUNDLE_DIR, score, select_signals

log = logging.getLogger("bar_scorer")


@lru_cache(maxsize=4)
def _load(run_id: str) -> dict:
    with open(BUNDLE_DIR / run_id / "bundle.pkl", "rb") as fh:
        return pickle.load(fh)


def latest_bundle() -> dict | None:
    f = BUNDLE_DIR / "LATEST"
    if not f.exists():
        return None
    run_id = f.read_text(encoding="utf-8").strip()
    try:
        return _load(run_id)
    except (OSError, pickle.UnpicklingError, AttributeError, ModuleNotFoundError) as exc:
        log.warning("cannot load bar model %s: %s", run_id, exc)
        return None


class BarScorer:
    def __init__(self, bundle: dict):
        self.b = bundle
        self.models = bundle["models"]
        self.feats = bundle["feats"]
        self.prof = bundle["profile_cfg"]
        self.bm = bundle["bar_model_cfg"]
        self.rate = bundle.get("rate")                 # trade-rate bundle: raw-score cut-offs
        self.hold = int(self.prof.get("hold", self.bm["max_hold_bars"]))
        self.one_position = bool(self.rate is not None and self.bm.get("one_position"))

    def scores(self, tm: pd.DataFrame, eligible: np.ndarray) -> pd.DataFrame:
        """tm: today's Track M rows (sorted). Returns pL/pS/thr/outlier for the eligible rows."""
        rows = tm[eligible]
        X = rows.reindex(columns=self.feats).astype("float32")
        return score(self.models, X, rows["date"], self.rate)

    def picks(self, sc: pd.DataFrame, cap: int | None = None) -> pd.DataFrame:
        """The tested picks (bundle's daily cap), or the same rule continued up to `cap` a day.
        A larger cap only adds picks after the tested ones (same order, same cool-down)."""
        bm = self.bm if cap is None else {**self.bm, "max_signals_per_day": max(int(cap), int(self.bm["max_signals_per_day"]))}
        return select_signals(sc, bm)

    def explain(self, row: pd.Series, side: int) -> dict[str, float]:
        X = row.reindex(self.feats).to_frame().T.astype("float32")
        c = self.models[side].contrib(X).iloc[0]
        return c.to_dict()

    def display_p(self, side: int, p: float) -> float:
        """Probability shown on the card: in a trade-rate bundle the pick carries the raw score."""
        if self.rate is None:
            return float(p)
        return float(self.models[side].prob([p])[0])

    def threshold(self, side: int) -> float:
        return float(self.models[side].threshold_)

    def breakeven(self, side: int) -> float:
        return float(self.models[side].breakeven_)

    def history(self, side: int, p: float) -> dict:
        """Out-of-sample record of the model's signals at a similar confidence (bucket of 0.05)."""
        h = self.b["hist"]
        b = np.floor(p / 0.05) * 0.05
        r = h[(h["side"] == side) & (np.isclose(h["bucket"], b))]
        if r.empty or int(r["n"].iloc[0]) < 20:
            r = h[h["side"] == side]
            if r.empty:
                return {}
            n = int(r["n"].sum())
            return {"n": n, "win_%": 100 * float((r["win"] * r["n"]).sum() / n),
                    "net_rs": float((r["net_rs"] * r["n"]).sum() / n), "scope": "all"}
        return {"n": int(r["n"].iloc[0]), "win_%": 100 * float(r["win"].iloc[0]),
                "net_rs": float(r["net_rs"].iloc[0]), "scope": "similar"}
