"""Helper for the live-vs-offline tests: the bar model's picks for one day from OFFLINE Track M rows."""
from __future__ import annotations

import pandas as pd

from src.common.config import PATHS


def offline_picks(day) -> pd.DataFrame | None:
    from src.features.bar_features import add_bar_features
    from src.labels.bar_labels import eligible
    from src.model.bar_scorer import BarScorer, latest_bundle
    from src.strategy import model_cfg
    b = latest_bundle()
    if b is None:
        return None
    cfg = model_cfg("index.yaml")
    tn = pd.read_parquet(PATHS.features / "track_n_5m")
    days = sorted(tn["date"].unique())
    d = pd.Timestamp(day)
    i = days.index(d)
    sub = tn[(tn["date"] >= days[max(0, i - 40)]) & (tn["date"] <= d)]
    tm = add_bar_features(sub, cfg)
    tm = tm[tm["date"] == d].reset_index(drop=True)
    sc = BarScorer(b)
    p = sc.picks(sc.scores(tm, eligible(tm, cfg)), cap=cfg["bar_model"].get("trader_max_signals_per_day"))
    return pd.DataFrame({"side": p["side"].to_numpy(), "bar_start": tm.loc[p["row"], "bar_start"].to_numpy()})


def pick_keys(df: pd.DataFrame) -> set:
    if df is None or df.empty:
        return set()
    return {(int(s), str(pd.Timestamp(b))) for s, b in zip(df["side"], df["bar_start"])}
