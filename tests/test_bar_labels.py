"""Vectorised per-bar labels == resolve_path (the function the live tracker uses), on real days."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.labels.bar_labels import SIDES, label_bars, profiles_cfg
from src.labels.option_pricing import SESSION_OPEN_MIN
from src.labels.profiles import FnoCosts, resolve_path
from src.strategy import model_cfg
from src.strategy.base import hm_to_min, minutes_of_day

TN = Path("data/features/track_n_5m/year=2025")


@pytest.mark.skipif(not TN.exists(), reason="Track N features not built")
def test_bar_labels_match_resolve_path():
    cfg = model_cfg("index.yaml")
    tn = pd.read_parquet(TN)
    days = sorted(tn["date"].unique())[:6]
    tb = tn[tn["date"].isin(days)].sort_values("bar_start").reset_index(drop=True)
    lab = label_bars(tb, cfg)
    costs = FnoCosts(cfg)
    assert len(lab) > 300
    pos = pd.Series(np.arange(len(tb)), index=tb["bar_start"])
    o, h, l, c = (tb[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    vert = hm_to_min(cfg["barriers"]["vertical"])
    be = minutes_of_day(tb["bar_end"]).to_numpy()
    rng = np.random.default_rng(0)
    checked = 0
    for i in rng.choice(len(lab), 120, replace=False):
        row = lab.iloc[i]
        s = int(pos[row["bar_start"]])
        e = s + 1
        same = tb["date"].to_numpy() == tb["date"].iloc[s]
        last = np.flatnonzero(same & (be <= vert))[-1]
        for pname, p in profiles_cfg(cfg).items():
            v = min(last, e + int(p.get("hold", cfg["bar_model"]["max_hold_bars"])) - 1)   # per-profile hold
            for sname, side in SIDES.items():
                k = f"{pname}_{sname}"
                if not row[f"{k}_ok"]:
                    continue
                stop = c[s] - side * p["k"] * tb["atr_d"].iloc[s]
                entry = o[e]
                tgt = entry + side * p["rr"] * side * (entry - stop)
                r = resolve_path(side, entry, stop, tgt, o[e:v + 1], h[e:v + 1], l[e:v + 1], c[e:v + 1])
                assert row[f"{k}_reason"] == r["reason"], (k, row["bar_start"])
                assert row[f"{k}_exit_px"] == pytest.approx(r["exit_px"])
                assert row[f"{k}_bars"] == r["offset"] + 1
                # option money = the scalar cost model with the same inputs
                x = e + r["offset"]
                bs_ = minutes_of_day(tb["bar_start"]).to_numpy()
                dte = tb["k_dte"].iloc[e] if "k_dte" in tb else tb["ctx_days_to_expiry"].iloc[e]
                oq = costs.option(side, entry, r["exit_px"], tb["nx_vix"].iloc[s], dte, float(be[x] - bs_[e]),
                                 vix_exit=tb["nx_vix"].iloc[x], minute_entry=float(bs_[e] - SESSION_OPEN_MIN))
                if np.isfinite(oq["net_rs"]):
                    assert row[f"{k}_opt"] == pytest.approx(oq["net_rs"], rel=1e-9, abs=1e-6)
                checked += 1
    assert checked > 1000
