"""Broker-style ticks (raw prices, cumulative volume, stocks trading at different moments) ->
BarAggregator -> IndexSession scored 3 s after each bar closes, exactly as the live stream does.
The Track N rows and the model's signals must equal the offline ones for that day."""
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common.config import PATHS

EV = PATHS.features.parent / "model" / "events_index_5m.parquet"
pytestmark = pytest.mark.skipif(not EV.exists(), reason="index data not built")
DAY = date(2026, 12, 4)


def ticks_for(day: date, symbols) -> pd.DataFrame:
    b = pd.read_parquet(PATHS.processed / "intraday" / "interval=5m.parquet",
                        filters=[("date", "==", pd.Timestamp(day))])
    b = b[b["symbol"].isin(symbols) & (b["session_tag"] == "regular")].sort_values(["symbol", "bar_start"])
    b["cum_prev"] = b.groupby("symbol")["volume_raw"].cumsum() - b["volume_raw"]
    rng = np.random.default_rng(0)
    rows = []
    for r in b.itertuples():
        t0 = r.bar_start.value // 10**6
        # stocks tick at different moments; the last tick of a bar lands up to ~1 s before its end
        offs = sorted(rng.integers(500, 298_500, 2)) if r.symbol != "NIFTY50" else [60_000, 180_000]
        for k, (px, off, fr) in enumerate([(r.open_raw, 200, 0.1), (r.high_raw, offs[0], 0.4),
                                           (r.low_raw, offs[1], 0.7), (r.close_raw, 299_000, 1.0)]):
            rows.append((t0 + off, r.symbol, float(px), float(r.cum_prev + fr * (r.volume_raw or 0))))
    return pd.DataFrame(rows, columns=["ts", "symbol", "px", "cum"]).sort_values("ts", kind="stable")


def test_live_ticks_match_offline():
    from src.live.bar_aggregator import BarAggregator
    from src.notify.notifier import DryRunNotifier
    from src.ops.live_index import IndexSession, history_bars, needed_symbols
    tk = ticks_for(DAY, needed_symbols())
    agg = BarAggregator(5)
    s = IndexSession(DAY, DryRunNotifier(base=Path(tempfile.mkdtemp())), history=history_bars(DAY))
    last_sec = None
    for r in tk.itertuples():
        out = agg.on_tick(r.symbol, int(r.ts), r.px, r.cum)
        if out:
            s.on_bars(agg.to_frame(out), process=False)
        sec = r.ts // 1000
        if sec != last_sec:                                     # the 1-second ticker
            now = pd.Timestamp(r.ts, unit="ms", tz="UTC").tz_convert("Asia/Kolkata")
            out = agg.flush(now)
            if out:
                s.on_bars(agg.to_frame(out), process=False)
            s.process_ready(now - pd.Timedelta(seconds=3))
            last_sec = sec
    end = pd.Timestamp(DAY).tz_localize("Asia/Kolkata") + pd.Timedelta(hours=16)
    out = agg.flush(end)
    if out:
        s.on_bars(agg.to_frame(out), process=False)
    s.process_ready(end)
    off = pd.read_parquet(PATHS.features / "track_n_5m", filters=[("date", "==", pd.Timestamp(DAY))])
    off = off.sort_values("bar_start").reset_index(drop=True)
    live = s.tn_today.sort_values("bar_start").reset_index(drop=True)
    assert len(live) == len(off)
    cols = [c for c in off.columns if c in live.columns and pd.api.types.is_numeric_dtype(off[c])]
    bad = [c for c in cols if not np.allclose(off[c].to_numpy(float), live[c].to_numpy(float),
                                              equal_nan=True, rtol=1e-6, atol=1e-6)]
    assert not bad, bad
    from tests.offline_picks import offline_picks, pick_keys
    off_p = offline_picks(DAY)
    if off_p is not None:                                       # same model picks live and offline
        assert pick_keys(s.all_signals) == pick_keys(off_p)
