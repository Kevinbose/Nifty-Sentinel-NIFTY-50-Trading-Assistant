"""Training/serving parity for the meta-model: replay one historical session bar by bar through
LiveEngine + LiveScorer(ModelBundle) and compare with the offline event pipeline
(strategies -> event_features -> MetaModel.score on the full offline Track B).
Signals must match exactly; p, threshold, take and size within 1e-9."""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from src.clean.sessions import tag_bars
from src.common.config import features_cfg
from src.features import build
from src.labels.triple_barrier import label_events
from src.live.engine import LiveEngine, SessionContext
from src.live.premarket import HISTORY_SESSIONS, HOURLY_HISTORY_SESSIONS
from src.model.dataset import event_features, model_feature_list
from src.model.inference import LiveScorer, ModelBundle
from src.model.train import fit_meta
from src.strategy import generate_signals, model_cfg
from src.validation.pit import subset_inputs

SYMBOLS = ["RELIANCE", "HDFCBANK", "TECHM", "SBIN", "INFY"]
STEP = {"1m": 1, "5m": 5, "15m": 15}[features_cfg()["intraday"]["interval"]]


def _raw(b: pd.DataFrame) -> pd.DataFrame:
    r = b[["symbol", "bar_start"]].copy()
    for c in ["open", "high", "low", "close", "volume"]:
        r[c] = b[f"{c}_raw"].values
    return r


@pytest.fixture(scope="module")
def offline():
    cfg = json.loads(json.dumps(model_cfg()))
    cfg["model"]["lgbm"]["n_estimators"] = 150
    inp = subset_inputs(build.load_inputs(features_cfg()["intraday"]["interval"]), SYMBOLS)
    ta = build.build_track_a(inp)
    tb = build.build_track_b(inp, ta)
    days = sorted(tb["date"].unique())
    day = pd.Timestamp(days[-8])
    sig = generate_signals(tb, cfg)
    ev = event_features(label_events(sig, tb, cfg), tb, cfg)
    ev["w"] = 1.0
    train = ev[ev["date"] < day].reset_index(drop=True)
    feats = model_feature_list(ev, cfg)
    meta = fit_meta(train, feats, cfg, "lgbm", {"max_depth": 3, "num_leaves": 7, "min_child_samples": 20,
                                                "learning_rate": 0.05, "colsample_bytree": 0.7, "subsample": 0.8})
    bundle = ModelBundle.create(meta, cfg, "parity-test")
    # offline decision for the test day: same features as training (no labels needed)
    off_sig = event_features(sig[sig["date"] == day].reset_index(drop=True), tb, cfg)
    off = pd.concat([off_sig[["symbol", "strategy_id", "side", "bar_start"]], meta.score(off_sig)], axis=1)
    return inp, ta, tb, day, bundle, off


def test_live_signals_and_scores_match_offline(offline):
    inp, ta, tb, day, bundle, off = offline
    # the live process loads the bundle from disk: classes must pickle under an importable module
    assert type(bundle.meta).__module__ == "src.model.meta"
    bundle = pickle.loads(pickle.dumps(bundle))
    bars, hourly = inp["intraday_bars"], inp["hourly_bars"]
    prev_days = sorted(d for d in bars["date"].unique() if d < day)[-HISTORY_SESSIONS:]
    prev_h = sorted(d for d in hourly["date"].unique() if d < day)[-HOURLY_HISTORY_SESSIONS:]
    today = bars[(bars["date"] == day) & bars["symbol"].isin(SYMBOLS)]
    today_h = hourly[(hourly["date"] == day) & hourly["symbol"].isin(SYMBOLS)]
    ctx = SessionContext(
        session_date=day,
        track_a={"daily": ta["daily"][ta["daily"]["session_date"] == day],
                 "levels": ta["levels"][ta["levels"]["session_date"] == day]},
        history_bars=bars[bars["date"].isin(prev_days)].reset_index(drop=True),
        history_hourly=hourly[hourly["date"].isin(prev_h)].reset_index(drop=True),
        ca_cum=today.groupby("symbol")["ca_cum"].first().to_dict(),
        kinds={s: "stock" for s in SYMBOLS})
    eng = LiveEngine(ctx)
    scorer = LiveScorer(bundle)
    raw_i = tag_bars(_raw(today), STEP)
    raw_h = tag_bars(_raw(today_h), 60)
    done_h: set = set()
    got = []
    for t in sorted(raw_i["bar_start"].unique()):
        f = raw_i[raw_i["bar_start"] == t]
        avail = f["available_at"].max()
        due = raw_h[(raw_h["available_at"] <= avail) & ~raw_h.index.isin(done_h)]
        if len(due):
            eng.on_bars(due, kind="hourly")
            done_h.update(due.index)
        eng.on_bars(f)
        s = eng.signals(scorer)
        if len(s):
            got.append(s)
    live = pd.concat(got, ignore_index=True) if got else pd.DataFrame()
    assert len(off) > 0, "test day produced no offline signals - pick another day"
    k = ["symbol", "strategy_id", "side", "bar_start"]
    lv = live.sort_values(k).reset_index(drop=True)
    of = off.sort_values(k).reset_index(drop=True)
    assert len(lv) == len(of), (len(lv), len(of))
    pd.testing.assert_frame_equal(lv[k], of[k])
    for c in ["p_raw", "p", "threshold", "size_mult", "ev_score"]:
        np.testing.assert_allclose(lv[c].to_numpy(float), of[c].to_numpy(float), rtol=0, atol=1e-9, err_msg=c)
    assert (lv["take"].to_numpy() == of["take"].to_numpy()).all()
    # every emitted live signal arrived exactly when its bar closed (no late / repeated emissions)
    assert lv.duplicated(k).sum() == 0
