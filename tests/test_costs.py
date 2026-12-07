"""Cost engine parity with Zerodha's official brokerage calculator (zerodha.com/brokerage-calculator,
NSE intraday). Expected values were read from the live calculator on 2026-12-07."""
from __future__ import annotations

import numpy as np
import pytest

from src.backtest.costs import CostModel
from src.strategy import model_cfg

# (buy, sell, qty) -> calculator output
ZERODHA = [
    ((245.35, 243.80, 37), {"brokerage": 5.43, "stt": 2, "exchange": 0.56, "gst": 1.08, "sebi": 0.02,
                            "stamp": 0, "total": 9.09}),                                    # small
    ((1000.0, 1100.0, 400), {"brokerage": 40.0, "stt": 110, "exchange": 25.79, "gst": 11.99, "sebi": 0.84,
                             "stamp": 12, "total": 200.62}),                                # medium (spec case)
    ((812.40, 809.15, 123), {"brokerage": 40.0, "stt": 25, "exchange": 6.12, "gst": 8.34, "sebi": 0.20,
                             "stamp": 3, "total": 82.66}),                                  # medium, losing
    ((2875.50, 2891.25, 1250), {"brokerage": 40.0, "stt": 904, "exchange": 221.30, "gst": 48.33, "sebi": 7.21,
                                "stamp": 108, "total": 1328.84}),                           # large
]


@pytest.fixture(scope="module")
def cm() -> CostModel:
    return CostModel.from_cfg(model_cfg()["costs"], "zerodha")


@pytest.mark.parametrize("trade,want", ZERODHA)
def test_long_matches_calculator(cm, trade, want):
    b, s, q = trade
    got = cm.round_trip(1, q, b, s)                      # buy first, sell later
    for k, v in want.items():
        assert abs(float(got[k]) - v) <= 0.05, (k, float(got[k]), v)


@pytest.mark.parametrize("trade,want", ZERODHA)
def test_short_matches_calculator(cm, trade, want):
    b, s, q = trade
    got = cm.round_trip(-1, q, s, b)                     # sell first (entry), buy back later
    for k, v in want.items():
        assert abs(float(got[k]) - v) <= 0.05, (k, float(got[k]), v)


def test_net_pnl_identity(cm):
    b, s, q = 1000.0, 1100.0, 400
    pn = cm.net_pnl(1, q, b, s, 0.0, 0.0)
    assert float(pn["gross"]) == pytest.approx(40000.0)
    assert float(pn["net"]) == pytest.approx(40000.0 - 200.62, abs=0.05)   # calculator "net P&L" 39799.38
    pn2 = cm.net_pnl(1, q, b, s, 3e-4, 3e-4, slip_mult=2.0)
    assert float(pn2["slippage"]) == pytest.approx((3e-4 * b + 3e-4 * s) * q * 2.0)


def test_angel_one_brokerage_floor_and_cap():
    a = CostModel.from_cfg(model_cfg()["costs"], "angel_one")
    assert float(a.brokerage_leg(2_000)) == 5.0          # 0.1% = Rs2 -> minimum Rs5
    assert float(a.brokerage_leg(10_000)) == 10.0        # 0.1%
    assert float(a.brokerage_leg(500_000)) == 20.0       # capped


def test_vectorised(cm):
    out = cm.charges(np.array([400000.0, 9077.95]), np.array([440000.0, 9020.6]))
    assert np.allclose(out["total"], [200.62, 9.09], atol=0.05)
