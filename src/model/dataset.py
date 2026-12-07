"""Event dataset for the meta-model: signals + triple-barrier labels + features at the signal bar.

    .venv/Scripts/python -m src.model.dataset          # -> data/model/events_<interval>.parquet

Track B is read one year partition and one batch of symbols at a time (strategies, labels and
features never cross a symbol or a session), so 3+ years of 5m bars never sit in RAM at once.
`event_features` is the single function that turns signal rows + Track B rows into model inputs;
inference.py calls the same function live.
"""
from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..common.config import PATHS, ROOT
from ..common.market import nifty50
from ..labels.triple_barrier import LABEL_COLUMNS, label_events
from ..strategy import generate_signals, model_cfg

log = logging.getLogger("dataset")
META_COLUMNS = ["symbol", "date", "bar_start", "signal_time", "strategy_id", "side", "ref_entry_price",
                "stop_price", "target_price", "stop_dist_atr", "atr_d", "ca_cum", "sector", "family",
                "ca_block", "vix_pct"] + LABEL_COLUMNS + ["cost_ret"]


def track_b_dir(cfg: dict) -> Path:
    return PATHS.features / f"track_b_{cfg['data']['interval']}"


def events_path(cfg: dict) -> Path:
    return ROOT / "data" / "model" / f"events_{cfg['data']['interval']}.parquet"


def sector_map(cfg: dict) -> dict[str, str]:
    n = nifty50()
    return dict(zip(n["symbol"], n[cfg["data"]["sector_column"]]))


def tb_feature_columns(columns, cfg: dict) -> list[str]:
    ex = set(cfg["model"]["features"]["exclude"])
    return [c for c in columns if c not in ex]


def event_features(sig: pd.DataFrame, tb: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Attach the Track B row of each signal bar (model features), side-align directional
    features, add sector/family/regime columns. Pure per-row function of known data."""
    fc = cfg["model"]["features"]
    cols = [c for c in tb_feature_columns(tb.columns, cfg) if c not in sig.columns]
    x = sig.merge(tb[["symbol", "bar_start"] + cols], on=["symbol", "bar_start"], how="left")
    pats = [re.compile(p) for p in fc.get("side_aligned", [])]
    for c in cols:
        if any(p.search(c) for p in pats):
            x[c] = x[c] * x["side"]
    x["sector"] = x["symbol"].map(sector_map(cfg)).fillna("other")
    x["family"] = x["strategy_id"].map(cfg["model"]["families"]).fillna("other")
    x["sector_id"] = x["sector"]
    x["vix_pct"] = x["ctx_vix_pct_252"] if "ctx_vix_pct_252" in x else np.nan   # regime label, not side-aligned
    blocks = _ca_blocks()
    x["ca_block"] = [(s, d) in blocks for s, d in zip(x["symbol"], pd.to_datetime(x["date"]))]
    return x


def track_b_schema(cfg: dict) -> list[str]:
    import pyarrow.parquet as pq
    part = next(track_b_dir(cfg).glob("year=*/*.parquet"))
    return pq.read_schema(part).names


def model_feature_list(events: pd.DataFrame, cfg: dict) -> list[str]:
    """ALLOW-list of model inputs: Track B feature columns (schema minus `exclude`) + ev_* event
    features, then the categorical columns. Anything added to the events frame later (labels,
    weights, fold ids, costs) can never become a feature by accident."""
    allowed = set(tb_feature_columns(track_b_schema(cfg), cfg)) - set(META_COLUMNS)
    num = [c for c in events.columns if (c in allowed or c.startswith("ev_"))
           and pd.api.types.is_numeric_dtype(events[c])]
    return num + list(cfg["model"]["features"]["categorical"])


@lru_cache(maxsize=1)
def _ca_blocks() -> frozenset:
    p = PATHS.processed / "corporate_actions.parquet"
    if not p.exists():
        return frozenset()
    ca = pd.read_parquet(p)
    return frozenset(zip(ca["symbol"], pd.to_datetime(ca["date"])))


def build_events(cfg: dict | None = None, symbol_batch: int = 10, save: bool = True) -> pd.DataFrame:
    cfg = cfg or model_cfg()
    root = track_b_dir(cfg)
    years = sorted(p for p in root.glob("year=*") if p.is_dir()
                   and sum(pq.ParquetFile(f).metadata.num_rows for f in p.glob("*.parquet")) > 0)
    if not years:
        raise FileNotFoundError(f"no Track B partitions under {root}; run src.features.build first")
    symbols = nifty50()["symbol"].tolist()
    out = []
    for yp in years:
        for k in range(0, len(symbols), symbol_batch):
            batch = symbols[k:k + symbol_batch]
            tb = pd.read_parquet(yp, filters=[("symbol", "in", batch)])
            if tb.empty:
                continue
            sig = generate_signals(tb, cfg)
            if sig.empty:
                continue
            ev = label_events(sig, tb, cfg)
            out.append(event_features(ev, tb, cfg))
        log.info("%s: %d events so far", yp.name, sum(len(o) for o in out))
    ev = pd.concat(out, ignore_index=True).sort_values(["entry_time", "symbol", "strategy_id"]).reset_index(drop=True)
    if save:
        p = events_path(cfg)
        p.parent.mkdir(parents=True, exist_ok=True)
        ev.to_parquet(p, index=False)
        log.info("wrote %d events -> %s", len(ev), p)
    return ev


def load_events(cfg: dict | None = None, rebuild: bool = False) -> pd.DataFrame:
    cfg = cfg or model_cfg()
    p = events_path(cfg)
    src = track_b_dir(cfg)
    stale = (not p.exists()) or any(f.stat().st_mtime > p.stat().st_mtime for f in src.rglob("*.parquet"))
    if rebuild or stale:
        return build_events(cfg)
    return pd.read_parquet(p)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    build_events()
