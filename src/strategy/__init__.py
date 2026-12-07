"""Primary strategies (Phase 5). `generate_signals(tb)` runs every enabled strategy in
configs/model.yaml and returns one candidate frame in the shared signal schema."""
from __future__ import annotations

import pandas as pd

from ..common.config import load_yaml
from .base import SIGNAL_COLUMNS, BaseStrategy
from .breakout_volume import BreakoutVolumeStrategy
from .gap import GapStrategy
from .level_reject import LevelRejectStrategy
from .open_drive import OpenDriveStrategy
from .orb import ORBStrategy
from .vwap_pullback import VWAPPullbackStrategy

REGISTRY: dict[str, type[BaseStrategy]] = {
    "orb": ORBStrategy,
    "vwap_pullback": VWAPPullbackStrategy,
    "breakout_volume": BreakoutVolumeStrategy,
    "level_reject": LevelRejectStrategy,
    "gap": GapStrategy,
    "open_drive": OpenDriveStrategy,
}


def model_cfg(name: str = "model.yaml") -> dict:
    """configs/model.yaml (stocks) or e.g. configs/index.yaml (Nifty index, extends model.yaml)."""
    return load_yaml(name)


def build_strategies(cfg: dict | None = None) -> list[BaseStrategy]:
    cfg = cfg or model_cfg()
    rr = cfg["barriers"]["rr"] or 1.0
    return [REGISTRY[s["type"]](sid, s, cfg["stops"], rr)
            for sid, s in cfg["strategies"].items() if s.get("enabled", True)]


def generate_signals(tb: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    parts = [s.generate(tb) for s in build_strategies(cfg)]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=SIGNAL_COLUMNS)
    sig = pd.concat(parts, ignore_index=True)
    return sig.sort_values(["signal_time", "symbol", "strategy_id", "side"]).reset_index(drop=True)


__all__ = ["generate_signals", "build_strategies", "model_cfg", "SIGNAL_COLUMNS", "BaseStrategy"]
