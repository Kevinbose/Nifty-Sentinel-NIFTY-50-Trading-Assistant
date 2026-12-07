"""Versioned model bundle + live scoring hook (Phase 8.6).

models/<run_id>/bundle.pkl   the fitted MetaModel (inside-fold preprocessor/pruner, LightGBM or
                             logistic model, calibrators, long/short thresholds, payoff stats),
                             the exact ordered feature list and the full model.yaml it was built with
models/<run_id>/manifest.json  human-readable summary + SHA-256 of the config
models/LATEST                run_id of the newest bundle

Live: LiveEngine.on_bars() -> LiveEngine.signals(LiveScorer) -> LiveScorer.on_features(today's
Track B rows). The scorer runs the SAME strategy code and the SAME `event_features` as training,
then the bundle's MetaModel - so offline and live decisions are identical by construction
(tests/test_inference_parity.py). Output is a review sheet for the trader; nothing places orders.
"""
from __future__ import annotations

import json
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..common.config import ROOT
from ..strategy import generate_signals
from .dataset import event_features


@dataclass
class ModelBundle:
    meta: object                      # train.MetaModel
    cfg: dict
    run_id: str
    config_hash: str
    created: str
    metrics: dict = field(default_factory=dict)

    @classmethod
    def create(cls, meta, cfg: dict, run_id: str, metrics: dict | None = None) -> "ModelBundle":
        from .train import config_hash
        return cls(meta, cfg, run_id, config_hash(cfg), time.strftime("%Y-%m-%dT%H:%M:%S"), metrics or {})

    @property
    def features(self) -> list[str]:
        return list(self.meta.features)

    def models_dir(self) -> Path:
        return ROOT / self.cfg["model"].get("models_dir", "models")

    def save(self) -> Path:
        d = self.models_dir() / self.run_id
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "bundle.pkl", "wb") as f:
            pickle.dump(self, f)
        subs = {k: {"kind": s.kind, "n_features_after_pruning": len(s.pre.features_), "best_iter": s.best_iter,
                    "thresholds": {("long" if a > 0 else "short"): v for a, v in s.thresholds.items()},
                    "calibration": s.cal_default} for k, s in self.meta.subs.items()}
        manifest = {"run_id": self.run_id, "created": self.created, "config_sha256": self.config_hash,
                    "route": self.meta.route, "info": self.meta.info, "submodels": subs,
                    "feature_list": self.features, "metrics": self.metrics}
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        (self.models_dir() / "LATEST").write_text(self.run_id, encoding="utf-8")
        return d

    @staticmethod
    def load(run_id: str | None = None, models_dir: Path | None = None) -> "ModelBundle":
        md = models_dir or ROOT / "models"
        if run_id is None:
            latest = md / "LATEST"
            if not latest.exists():
                raise FileNotFoundError(f"no {latest}; run `python -m src.model.train` first")
            run_id = latest.read_text(encoding="utf-8").strip()
        with open(md / run_id / "bundle.pkl", "rb") as f:
            return pickle.load(f)

    # ------------------------------------------------------------------ scoring
    def score_events(self, x: pd.DataFrame, top_k: int | None = None) -> pd.DataFrame:
        sc = self.meta.score(x)
        k = top_k if top_k is not None else self.cfg["model"].get("shap_top_k", 3)
        sc["reasons"] = self.reasons(x, k) if k else ""
        return sc

    def reasons(self, x: pd.DataFrame, k: int) -> pd.Series:
        """Top-k signed feature contributions (log-odds) per event, e.g. 'vwap_slope +0.21'."""
        out = pd.Series("", index=x.index, dtype=object)
        keys = np.full(len(x), "all", dtype=object) if self.meta.route == "pooled" else x["family"].to_numpy()
        for key in pd.unique(keys):
            sub = self.meta.subs.get(key)
            if sub is None:
                continue
            m = keys == key
            c = sub.contrib(x.loc[m])
            vals = c.to_numpy()
            top = np.argsort(-np.abs(vals), axis=1)[:, :k]
            cols = c.columns.to_numpy()
            out.loc[m] = ["; ".join(f"{cols[j]} {vals[i, j]:+.2f}" for j in top[i]) for i in range(len(c))]
        return out


class LiveScorer:
    """Turns today's Track B rows into reviewed trade candidates with a rupee quantity."""

    def __init__(self, bundle: ModelBundle, capital: float | None = None, emit_once: bool = True):
        self.bundle = bundle
        self.cfg = bundle.cfg
        self.capital = float(capital or self.cfg["backtest"]["capital"])
        self.emit_once = emit_once
        self.seen: set[tuple] = set()

    def on_features(self, tb_today: pd.DataFrame) -> pd.DataFrame:
        if tb_today is None or tb_today.empty:
            return pd.DataFrame()
        sig = generate_signals(tb_today, self.cfg)
        if sig.empty:
            return pd.DataFrame()
        key = list(zip(sig["symbol"], sig["strategy_id"], sig["side"], sig["bar_start"]))
        if self.emit_once:
            new = np.array([k not in self.seen for k in key])
            sig = sig[new].reset_index(drop=True)
            self.seen.update(k for k, n in zip(key, new) if n)
            if sig.empty:
                return pd.DataFrame()
        return score_live_bar(sig, tb_today, self.bundle, self.capital)


def score_live_bar(signals: pd.DataFrame, tb_today: pd.DataFrame, bundle: ModelBundle,
                   capital: float | None = None) -> pd.DataFrame:
    """signals (strategy output) + today's Track B rows -> calibrated p, take, size and Rs quantity."""
    cfg = bundle.cfg
    bt = cfg["backtest"]
    capital = float(capital or bt["capital"])
    x = event_features(signals, tb_today, cfg)
    sc = bundle.score_events(x)
    out = x[["symbol", "signal_time", "bar_start", "strategy_id", "family", "side", "sector"]].copy()
    f = x["ca_cum"].astype(float)
    out["ref_entry_raw"] = x["ref_entry_price"] * f
    out["stop_raw"] = x["stop_price"] * f
    out["target_raw"] = x["target_price"] * f
    risk_ps = (out["ref_entry_raw"] - out["stop_raw"]).abs()
    for c in ("p_raw", "p", "threshold", "take", "size_mult", "ev_score", "reasons"):
        out[c] = sc[c].values
    qty = np.floor(np.minimum(capital * bt["risk_per_trade"] * out["size_mult"] / risk_ps.replace(0, np.nan),
                              capital * bt["leverage"] / out["ref_entry_raw"]))
    out["qty"] = qty.fillna(0).astype(int).where(out["take"], 0)
    out["blocked_ca"] = x["ca_block"].values
    out.loc[out["blocked_ca"], ["take", "qty"]] = [False, 0]
    return out.sort_values(["signal_time", "ev_score"], ascending=[True, False]).reset_index(drop=True)
