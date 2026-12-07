"""Experiment registry: one JSON line per evaluated configuration (reports/experiment_registry.jsonl).

Every model/feature/strategy variant whose out-of-sample result was LOOKED AT is a trial, across
all runs ever made - that cumulative count is the honest N for the Deflated Sharpe Ratio. The file
is append-only; delete it only if you also accept that DSR forgets your earlier searches.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..common.config import PATHS

REGISTRY = PATHS.reports / "experiment_registry.jsonl"
_ACTIVE = {"path": REGISTRY}


def use_registry(path: Path) -> None:
    """Point logging somewhere else (smoke tests / --fast runs must not inflate the real N)."""
    _ACTIVE["path"] = Path(path)


def log_trial(run_id: str, kind: str, name: str, params: dict, metrics: dict, path: Path | None = None) -> None:
    path = path or _ACTIVE["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "run_id": run_id, "kind": kind, "name": name,
           "params": params, "metrics": metrics}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def load_trials(path: Path | None = None) -> list[dict]:
    path = path or _ACTIVE["path"]
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def trial_srs(path: Path | None = None) -> list[float]:
    """Per-period (daily) Sharpe ratios of every logged policy backtest."""
    return [t["metrics"]["sr_daily"] for t in load_trials(path)
            if isinstance(t.get("metrics", {}).get("sr_daily"), (int, float))]
