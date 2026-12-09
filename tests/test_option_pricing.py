"""Black-Scholes option maths used for labels, gates and the card."""
import numpy as np
import pytest

import pandas as pd

from src.labels.option_pricing import (CALENDAR_SHARE, RISK_FREE, atm_iv, bs_price, days_left, fit_clock,
                                       implied_vol, iv_ratio, option_idea, option_prices, session_share)
from src.labels.profiles import FnoCosts
from src.strategy import model_cfg


def test_put_call_parity_and_atm_size():
    S, K, T, iv = 25846.0, 25850.0, 3 / 365, 0.16
    c, p = bs_price(S, K, T, iv, 1), bs_price(S, K, T, iv, -1)
    assert float(c - p) == pytest.approx(S - K * np.exp(-RISK_FREE * T), abs=1e-6)
    straddle_half = float(c + p) / 2
    assert straddle_half == pytest.approx(0.4 * S * iv * np.sqrt(T), rel=0.05)


def test_implied_vol_inverts_price():
    S = np.array([25000.0, 25000.0, 24000.0])
    K = np.array([25000.0, 25200.0, 23900.0])
    T = np.array([2, 5, 10]) / 365
    cp = np.array([1.0, -1.0, 1.0])
    iv = np.array([0.12, 0.18, 0.25])
    price = bs_price(S, K, T, iv, cp)
    assert implied_vol(price, S, K, T, cp) == pytest.approx(iv, abs=1e-4)


def test_time_left_and_gamma():
    assert days_left(3, 375) == pytest.approx(3) and days_left(3, 375, "calendar") == pytest.approx(3)
    assert days_left(3, 0) == pytest.approx(4)                     # a full session of decay ahead
    assert days_left(3, 0, "calendar") == pytest.approx(3 + 375 / 1440)
    # gamma: a big move in favour gains more than it loses on the same move against
    _, p0, up = option_prices(1, 25850.0, 26010.0, 15.0, 15.0, 3, 60, 60)
    _, _, dn = option_prices(1, 25850.0, 25690.0, 15.0, 15.0, 3, 60, 60)
    assert float(up - p0) > float(p0 - dn) > 0
    assert 0.8 < float(iv_ratio(3)) < 1.3
    assert float(atm_iv(14, 3)) == pytest.approx(0.14 * float(iv_ratio(3)))     # at VIX 14 no adjustment
    from src.labels.option_pricing import vix_adjust
    assert float(atm_iv(15, 3)) == pytest.approx(0.15 * float(iv_ratio(3)) * float(vix_adjust(15, 3)))
    assert float(vix_adjust(20, 3)) > 1 > float(vix_adjust(11, 3))            # weeklies move more than VIX


def test_vector_and_scalar_option_net_agree():
    c = FnoCosts(model_cfg("index.yaml"))
    rng = np.random.default_rng(1)
    n = 50
    side = rng.choice([-1.0, 1.0], n)
    entry = rng.uniform(22000, 26500, n)
    exit_px = entry + rng.normal(0, 80, n)
    vix0, vix1 = rng.uniform(10, 25, n), rng.uniform(10, 25, n)
    dte = rng.integers(1, 9, n).astype(float)
    m0 = rng.uniform(10, 200, n)
    held = rng.uniform(5, 150, n)
    vec, prem = c.option_net(side, entry, exit_px, vix0, vix1, dte, m0, m0 + held)
    for i in range(n):
        s = c.option(int(side[i]), entry[i], exit_px[i], vix0[i], dte[i], held[i], vix_exit=vix1[i],
                     minute_entry=m0[i])
        assert s["net_rs"] == pytest.approx(vec[i], rel=1e-9, abs=1e-6)
        assert s["premium"] == pytest.approx(prem[i])
        assert s["net_rs"] == pytest.approx(s["gross_rs"] - s["cost_rs"])
    # expiry day -> no option estimate
    assert np.isnan(c.option_net(1, 25000.0, 25100.0, 15.0, 15.0, 0, 30, 60)[0])


def test_card_option_idea():
    o = option_idea(1, 25846.0, 25756.0, 25936.0, 15.0, 3, 95)
    assert o["strike"] == 25850 and o["at_stop"] < o["premium"] < o["at_target"]
    o = option_idea(-1, 25846.0, 25936.0, 25756.0, 15.0, 3, 95)
    assert o["at_stop"] < o["premium"] < o["at_target"]


def test_clock_family_and_fit_recovers_known_share():
    # the three named clocks are one family: T = dte + s * (1 - m/375)
    assert float(days_left(3, 0, "session")) == pytest.approx(4.0)
    assert float(days_left(3, 0, "calendar")) == pytest.approx(3 + CALENDAR_SHARE)
    assert float(days_left(3, 375, "calendar")) == pytest.approx(3.0) == float(days_left(3, 375, "session"))
    assert session_share("session") == 1.0 and session_share("calendar") == pytest.approx(375 / 1440)
    # synthetic market priced with s = 0.5: open/last prices, index and VIX at both ends
    rng = np.random.default_rng(3)
    n = 3000
    s_open = rng.uniform(22000, 26000, n)
    s_close = s_open + rng.normal(0, 90, n)
    v_open = rng.uniform(11, 20, n)
    v_close = v_open * np.exp(rng.normal(0, 0.04, n))
    dte = rng.integers(1, 8, n).astype(float)
    cp = rng.choice([-1.0, 1.0], n)
    K = np.round(s_open / 50) * 50 + rng.choice([-100.0, -50.0, 0.0, 50.0, 100.0], n)
    true_s = 0.5
    b = pd.DataFrame({"date": pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(n) % 400, unit="D"),
                      "StrkPric": K, "cp": cp, "dte": dte, "s_open": s_open, "s_close": s_close,
                      "v_open": v_open, "v_close": v_close,
                      "OpnPric": bs_price(s_open, K, (dte + true_s) / 365, atm_iv(v_open, dte), cp),
                      "LastPric": bs_price(s_close, K, dte / 365, atm_iv(v_close, dte), cp)})
    res = fit_clock(b)
    assert res["session_share"] == pytest.approx(true_s, abs=0.03)
    assert abs(res["price_checks"]["measured"]["bias_pts"]) < abs(res["price_checks"]["session"]["bias_pts"])


def test_selling_mirrors_buying_and_vector_matches_scalar():
    cfg = model_cfg("index.yaml")
    buy = FnoCosts({**cfg, "instrument": {**cfg["instrument"], "option_dir": "buy"}})
    sell = FnoCosts({**cfg, "instrument": {**cfg["instrument"], "option_dir": "sell"}})
    wing = FnoCosts({**cfg, "instrument": {**cfg["instrument"], "option_dir": "sell", "option_wing_pts": 200}})
    rng = np.random.default_rng(5)
    n = 40
    side = rng.choice([-1.0, 1.0], n)
    entry = rng.uniform(22000, 26500, n)
    exit_px = entry + rng.normal(0, 120, n)
    vix0, vix1 = rng.uniform(10, 25, n), rng.uniform(10, 25, n)
    dte = rng.integers(1, 9, n).astype(float)
    m0 = rng.uniform(10, 200, n)
    held = rng.uniform(5, 150, n)
    for i in range(n):
        # selling the put on a BUY signal = the opposite of buying that same put (a SELL-signal buy)
        s = sell.option(int(side[i]), entry[i], exit_px[i], vix0[i], dte[i], held[i], vix_exit=vix1[i], minute_entry=m0[i])
        b = buy.option(-int(side[i]), entry[i], exit_px[i], vix0[i], dte[i], held[i], vix_exit=vix1[i], minute_entry=m0[i])
        assert s["gross_rs"] == pytest.approx(-b["gross_rs"], rel=1e-9, abs=1e-6)
        assert s["premium"] == pytest.approx(b["premium"])
    for c in (sell, wing):
        vec, _ = c.option_net(side, entry, exit_px, vix0, vix1, dte, m0, m0 + held)
        for i in range(n):
            s = c.option(int(side[i]), entry[i], exit_px[i], vix0[i], dte[i], held[i], vix_exit=vix1[i], minute_entry=m0[i])
            assert s["net_rs"] == pytest.approx(vec[i], rel=1e-9, abs=1e-6)
    # a protective wing caps the loss on a big move against the trade
    big = dict(vix=15.0, dte=3.0, minutes_held=60.0, vix_exit=15.0, minute_entry=60.0)
    naked = sell.option(1, 25000.0, 24500.0, **big)["net_rs"]
    capped = wing.option(1, 25000.0, 24500.0, **big)["net_rs"]
    assert capped > naked and capped > -(200 + 10) * cfg["instrument"]["lot_size"]


def test_card_option_idea_when_selling():
    o = option_idea(1, 25846.0, 25756.0, 25936.0, 15.0, 3, 95, sell=True)      # BUY signal -> sell the put
    assert o["cp"] == -1 and o["strike"] == 25850
    assert o["at_target"] < o["premium"] < o["at_stop"]                      # seller gains as the put cheapens


def test_vix_units_fix_scales_fraction_days_only():
    import pandas as pd
    from src.features.index_intraday import vix_units
    s = pd.DataFrame({"date": pd.to_datetime(["2016-01-04"] * 2 + ["2016-09-09"] * 2),
                      "open": [0.15, 0.16, 13.0, 13.1], "high": [0.16, 0.17, 13.2, 13.3],
                      "low": [0.15, 0.15, 12.9, 13.0], "close": [0.16, 0.17, 13.1, 13.2]})
    out = vix_units(s)
    assert out["close"].tolist() == pytest.approx([16.0, 17.0, 13.1, 13.2])
    assert out["high"].iloc[1] == pytest.approx(17.0)
