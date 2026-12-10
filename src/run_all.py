"""One command for the whole offline pipeline.

    .venv/Scripts/python -m src.run_all              # rebuild: clean -> features -> EDA -> audit -> tests
    .venv/Scripts/python -m src.run_all --evening    # nightly: fetch new EOD + broker candles, clean, features
    .venv/Scripts/python -m src.run_all --evening --premarket   # ... and prepare tomorrow's session
    .venv/Scripts/python -m src.run_all --evening --index       # ... and rebuild Nifty index rows (daemon)
    .venv/Scripts/python -m src.run_all --morning               # 08:15: final global closes -> today's context
    .venv/Scripts/python -m src.run_all --train      # rebuild data + events + retrain meta-model + reports

--train runs Phases 5-9 after the data steps: primary signals + triple-barrier labels
(src.model.dataset), then the purged walk-forward / CPCV model ladder, calibration, holdout and
the live ModelBundle (src.model.train -> reports/model_report.md, models/<run_id>/).

The evening mode needs SmartAPI credentials in .env for the broker candles; without them it
logs a warning and continues with the free sources.
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys

log = logging.getLogger("run_all")
PY = sys.executable


def step(*args: str) -> None:
    log.info(">>> %s", " ".join(args))
    subprocess.run([PY, *args], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evening", action="store_true", help="incremental nightly refresh")
    ap.add_argument("--morning", action="store_true",
                    help="pre-open refresh: global daily closes + India VIX, then clean, features, index rows. "
                         "The evening run cannot see last night's US / oil closes (they come at 02:30-03:30 IST)")
    ap.add_argument("--premarket", action="store_true", help="also build tomorrow's session context")
    ap.add_argument("--index", action="store_true", help="also rebuild the Nifty index feature rows (Track N)")
    ap.add_argument("--train", action="store_true", help="also rebuild events and retrain the meta-model")
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    if a.morning:
        step("-m", "src.data.download_free", "--only", "globals", "--refresh-recent", "7")
        step("-m", "src.clean.run_clean")
        step("-m", "src.features.build")
        step("-m", "src.features.index_intraday")
        return
    if a.evening:
        step("-m", "src.data.download_free", "--years", "0.05", "--refresh-recent", "10")          # new bhavcopy/F&O days, Yahoo daily+global
        for itv in ("5m", "1h"):
            try:
                step("-m", "src.live.smartapi_feed", "backfill", "--interval", itv)
            except subprocess.CalledProcessError:
                log.warning("SmartAPI %s backfill failed (credentials / static IP?); continuing", itv)
    step("-m", "src.clean.run_clean")
    step("-m", "src.features.build")
    if a.index:
        step("-m", "src.features.index_intraday")
    if a.train:                                   # signals + labels, then the model ladder and bundle
        step("-m", "src.model.dataset")
        step("-m", "src.model.train")
    if not a.evening:
        step("-m", "src.eda.run_eda")
        step("-m", "src.validation.audit")
        if not a.skip_tests:
            step("-m", "pytest", "-q")            # includes costs / barriers / purging / null / parity tests
    if a.premarket:
        step("-m", "src.live.premarket")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    main()
