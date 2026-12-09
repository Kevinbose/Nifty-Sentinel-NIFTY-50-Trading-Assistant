"""Model card format, select_signals rules, and live = offline for the bar-level model."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.model.bar_model import select_signals
from src.reports.model_reasons import describe, model_reasons
from src.reports.signal_card import build_model_card
from src.strategy import model_cfg

BM = {"cooldown_bars": 6, "max_signals_per_day": 4, "outlier_max_frac": 0.25}


def _sc(pl, ps, day="2026-12-01"):
    n = len(pl)
    return pd.DataFrame({"date": pd.Timestamp(day), "pL": pl, "pS": ps, "thrL": 0.6, "thrS": 0.6,
                         "out": np.zeros(n)})


def test_select_signals_rules():
    # bar 0 long; bars 1-5 long again (cool-down) -> skipped; bar 6 long -> allowed; bar 7 both -> none
    pl = [0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.1, 0.1]
    ps = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.7, 0.7, 0.1]
    p = select_signals(_sc(pl, ps), BM)
    assert list(zip(p["row"], p["side"])) == [(0, 1), (6, 1), (8, -1)]


def test_select_signals_cap_and_outlier():
    sc = _sc([0.9] * 40, [0.1] * 40)
    assert len(select_signals(sc, BM)) == 4                       # daily cap
    sc["out"] = 0.5
    assert select_signals(sc, BM).empty                           # unlike training data -> no signal


def test_model_card_layout():
    cfg = model_cfg("index.yaml")
    feats = {"nx_vix": 13.5, "ctx_days_to_expiry": 3.0, "atr_d": 350.0, "t15_ema9_21": 0.05,
             "nx_above_vwap_pct": 0.72, "c_engulf": 1.0, "pat_orb15": 1.0}
    why = model_reasons({"t15_ema9_21": 0.3, "nx_above_vwap_pct": 0.2, "c_engulf": 0.1, "ctx_vix": -0.1},
                        {**feats, "ctx_vix": 13.5})
    sig = {"side": 1, "ref_entry_price": 25958.0, "stop_price": 25906.0, "rr": 1.5,
           "signal_time": pd.Timestamp("2026-12-08 10:40", tz="Asia/Kolkata"), "exit_by": "13:40",
           "p": 0.64, "breakeven": 0.56}
    text, payload = build_model_card(sig, feats, cfg, {"paper": True}, why, ["bullish engulfing candle"],
                                     {"n": 210, "win_%": 61.0, "net_rs": 240.0, "scope": "similar"},
                                     signal_id="abc")
    assert len(text) < 4096
    for s in ("PAPER", "NIFTY BUY", "Model score: 64%", "needs 56%", "Reality check: its 210 past BUY signals at this score", "won 61%", "Entry: 25,958", "don't chase",
              "Stop: 25,906", "Target:", "stretch", "Exit by: 13:40", "Option idea", "Why",
              "15-min trend up", "Patterns seen"):
        assert s in text, s
    assert payload["t1"] > payload["entry"] > payload["stop"]
    assert text.count("✅") >= 2 and "⚠️" in text


def test_describe_skips_absent_patterns():
    assert describe("c_engulf", 0.0, {}) is None
    assert "bearish engulfing" in describe("c_engulf", -1.0, {}).lower()


LATEST = Path("models/index_m/LATEST")


@pytest.mark.skipif(not LATEST.exists(), reason="no bar-model bundle trained yet")
def test_live_replay_matches_offline_scores():
    """Replaying a day through IndexSession gives the same model picks as scoring the offline
    Track M rows of that day with the same bundle."""
    from src.features.bar_features import add_bar_features
    from src.labels.bar_labels import eligible
    from src.model.bar_scorer import BarScorer, latest_bundle
    from src.notify.notifier import DryRunNotifier
    from src.ops.live_index import replay_day
    import tempfile
    cfg = model_cfg("index.yaml")
    tn = pd.read_parquet("data/features/track_n_5m/year=2026")
    day = sorted(tn["date"].unique())[-3]
    sub = tn[tn["date"] >= sorted(tn["date"].unique())[-45]]
    tm = add_bar_features(sub, cfg)
    tm = tm[tm["date"] == day].reset_index(drop=True)
    sc = BarScorer(latest_bundle())
    off = sc.scores(tm, eligible(tm, cfg))
    with tempfile.TemporaryDirectory() as d:
        s = replay_day(pd.Timestamp(day).date(), DryRunNotifier(base=Path(d)))
    live = s.tn_today
    lsc = sc.scores(live, eligible(live, cfg))
    a = off.set_index(tm.loc[off.index, "bar_start"])[["pL", "pS"]]
    b = lsc.set_index(live.loc[lsc.index, "bar_start"])[["pL", "pS"]]
    common = a.index.intersection(b.index)
    assert len(common) > 40
    assert np.allclose(a.loc[common], b.loc[common], atol=1e-6)


# ------------------------------------------------------------------ trade-rate cut-offs (frequency study)
class _FakeSide:
    """Stands in for a fitted SideModel: random raw scores; records which rows it was asked about."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.seen = []

    def raw(self, X):
        self.seen.append(set(X.index))
        return self.rng.random(len(X))

    def outlier_frac(self, X):
        return np.zeros(len(X))


def _fake_ds(n_days=120, bars=60, hold_min=40):
    days = pd.bdate_range("2023-01-02", periods=n_days)
    rows = []
    for d in days:
        for j in range(bars):
            t0 = pd.Timestamp(d) + pd.Timedelta(minutes=9 * 60 + 25 + 5 * j)
            rows.append((d, t0, t0 + pd.Timedelta(minutes=5)))
    ds = pd.DataFrame(rows, columns=["date", "bar_start", "entry_time"])
    for sd in ("L", "S"):
        ds[f"p_{sd}_exit_time"] = ds["entry_time"] + pd.Timedelta(minutes=hold_min)
        for col, v in (("net", 10.0), ("net2", 5.0), ("fut", 0.0), ("pts", 1.0), ("reason", "tp"), ("risk", 30.0)):
            ds[f"p_{sd}_{col}"] = v
    return ds


def test_rate_cutoffs_hit_target_on_training_block_only():
    from src.model.bar_model import rate_cutoffs
    ds = _fake_ds()
    X = pd.DataFrame({"f": np.zeros(len(ds))}, index=ds.index)
    models = {1: _FakeSide(1), -1: _FakeSide(2)}
    cfg = {"bar_model": {**BM, "one_position": True}}
    cuts = rate_cutoffs(models, ds, X, "p", cfg, [0.5, 1.0, 2.0])
    for r in (0.5, 1.0, 2.0):
        assert abs(cuts[r]["inner_rate"] - r) <= 0.15 * r, (r, cuts[r])
        assert cuts[r][1] > 0 and cuts[r][-1] > 0
    inner_day = np.sort(ds["date"].unique())[int(ds["date"].nunique() * 0.75)]
    inner_rows = set(ds.index[ds["date"] >= inner_day])
    for m in models.values():                                     # never looked outside the last 25%
        assert all(s <= inner_rows for s in m.seen)


def test_flat_only_keeps_one_open_trade():
    from src.model.bar_model import flat_only
    t0 = pd.Timestamp("2026-12-01 09:30")
    t = pd.DataFrame({"entry_time": [t0, t0 + pd.Timedelta(minutes=20), t0 + pd.Timedelta(minutes=60)],
                      "exit_time": [t0 + pd.Timedelta(minutes=60), t0 + pd.Timedelta(minutes=30),
                                    t0 + pd.Timedelta(minutes=90)], "net": [1.0, 2.0, 3.0]})
    kept = flat_only(t)
    assert list(kept["net"]) == [1.0, 3.0]                       # 2nd opened while the 1st was open


def test_regress_objective_and_linear_sigmoid():
    from src.model.bar_model import SideModel
    from src.model.calibration import Calibrator
    c = Calibrator("linear_sigmoid").fit(np.array([-300.0, -100, 0, 100, 400, 800]), np.array([0, 1, 0, 0, 1, 1]))
    p = c.predict(np.array([-500.0, 0.0, 900.0]))
    assert 0 < p[0] < p[1] < p[2] < 1
    rng = np.random.default_rng(0)
    n = 3000
    days = np.repeat(pd.bdate_range("2022-01-03", periods=60), 50)
    X = pd.DataFrame({"f1": rng.normal(size=n), "f2": rng.normal(size=n)})
    net = 400 * X["f1"].to_numpy() + rng.normal(0, 300, n)
    t0 = pd.to_datetime(days) + pd.Timedelta(hours=10)
    s = pd.DataFrame({"date": days, "entry_time": t0, "exit_time": t0 + pd.Timedelta(minutes=30), "net": net,
                      "net2": net - 50, "ok": True, "y": (net > 0).astype(int)})
    cfg = {"bar_model": {"objective": "regress", "calibration": "sigmoid", "threshold_grid": [0.4, 0.8, 0.05],
                         "min_trades_inner": 20, "lgbm": {"n_estimators": 50, "num_leaves": 7, "min_child_samples": 50,
                                                          "verbose": -1}}}
    m = SideModel(cfg, ["f1", "f2"]).fit(X, s)
    r = m.raw(X)
    assert np.corrcoef(r, X["f1"])[0, 1] > 0.8                 # learned rupees, not a probability
    pr = m.prob(r)
    assert ((pr > 0) & (pr < 1)).all()
