"""Config loading and project paths."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def deep_merge(base: dict, over: dict) -> dict:
    """Nested dicts merge key by key; anything else in `over` wins. A dict in `over` that holds
    `_replace: true` replaces the base dict instead of merging into it."""
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and v.get("_replace"):
            out[k] = {kk: vv for kk, vv in v.items() if kk != "_replace"}
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


@lru_cache(maxsize=None)
def load_yaml(name: str) -> dict[str, Any]:
    """configs/<name>; a top-level `extends: other.yaml` deep-merges this file over that one."""
    with open(ROOT / "configs" / Path(name).name, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    return deep_merge(load_yaml(parent), cfg) if parent else cfg


def pipeline_cfg() -> dict[str, Any]:
    return load_yaml("pipeline.yaml")


def features_cfg() -> dict[str, Any]:
    return load_yaml("features.yaml")


@dataclass(frozen=True)
class Paths:
    raw: Path
    meta: Path
    processed: Path
    features: Path
    reports: Path
    live: Path

    @classmethod
    def from_cfg(cls) -> "Paths":
        p = pipeline_cfg()["paths"]
        return cls(**{k: ROOT / v for k, v in p.items()})


PATHS = Paths.from_cfg()
