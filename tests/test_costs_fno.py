"""Nifty futures / options charges must equal Zerodha's brokerage calculator to the paisa.
Fixtures: zerodha.com/brokerage-calculator (F&O - Futures / F&O - Options, NSE), 2026-12-07."""
from __future__ import annotations

import numpy as np
import pytest

from src.backtest.costs import CostModel
from src.strategy import model_cfg

FUT = [(25600, 25650, 65, 990.06, 834, 60.96), (25650, 25580.5, 65, 987.04, 831, 60.94),
       (24123.45, 24310.2, 130, 1833.61, 1580, 115.23), (26001.1, 25999.9, 195, 2914.14, 2535, 185.57)]
OPT = [(120, 165.5, 65, 71.00, 16, 6.59), (210.35, 98.4, 65, 65.64, 10, 7.13),
       (85.2, 91.75, 325, 117.39, 45, 20.44), (300, 250, 130, 127.27, 49, 25.41)]


@pytest.mark.parametrize("instrument,cases", [("nifty_fut", FUT), ("nifty_opt", OPT)])
def test_matches_zerodha_calculator(instrument, cases):
    cm = CostModel.from_cfg(model_cfg()["costs"], "zerodha", instrument)
    for bp, sp, q, total, stt, etc in cases:
        ch = cm.charges(bp * q, sp * q)
        assert float(ch["stt"]) == stt
        assert np.isclose(float(ch["exchange"]), etc, atol=1e-9)
        assert np.isclose(float(ch["total"]), total, atol=1e-9), (instrument, bp, sp, q, float(ch["total"]))


def test_equity_preset_unchanged():
    cm = CostModel.from_cfg(model_cfg()["costs"], "zerodha")
    assert np.isclose(float(cm.charges(400000, 440000)["total"]), 200.62)
