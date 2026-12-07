"""NSE transaction costs (Phase 7) + slippage: equity intraday, and Nifty futures / options
via `costs.instruments` presets (same formula, different rates; see configs/model.yaml).

Charges per round trip (rates in configs/model.yaml `costs`):
    brokerage   per executed order (each leg): clip(pct * leg_value, floor, cap)
    STT         stt_sell * sell_value
    exchange    (exchange_txn + ipft) * turnover        turnover = buy_value + sell_value
    SEBI        sebi * turnover
    stamp       stamp_buy * buy_value
    GST         gst * (brokerage + exchange + SEBI)
rounding="calculator" reproduces Zerodha's brokerage calculator (zerodha.com/static/js/brokerage.js):
every component to 2 dp, STT and stamp duty to the whole rupee. A short trade is the same two
legs in the other order, so the formula only needs buy_value and sell_value.

Slippage per leg = value * (base_bps / 1e4 + range_frac * bar_range / price) * stress multiplier.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _r2(x):
    return np.round(np.asarray(x, dtype=float) + 1e-9, 2)


def _r0(x):          # JS Math.round: half up
    return np.floor(np.asarray(x, dtype=float) + 0.5)


@dataclass(frozen=True)
class CostModel:
    pct: float
    cap: float
    floor: float
    stt_sell: float
    exchange_txn: float
    ipft: float
    sebi: float
    stamp_buy: float
    gst: float
    rounding: str = "calculator"
    base_bps: float = 3.0
    range_frac: float = 0.05

    @classmethod
    def from_cfg(cls, costs_cfg: dict, broker: str | None = None, instrument: str | None = None) -> "CostModel":
        """instrument=None: equity intraday (`statutory`); otherwise a preset under
        `costs.instruments` (e.g. nifty_fut, nifty_opt) that overrides statutory rates and,
        optionally, the brokerage schedule."""
        b = costs_cfg["brokers"][broker or costs_cfg["broker"]]
        s = costs_cfg["statutory"]
        if instrument is not None:
            ins = costs_cfg["instruments"][instrument]
            s = {**s, **ins.get("statutory", {})}
            b = {**b, **ins.get("brokerage", {})}
        sl = costs_cfg.get("slippage", {})
        return cls(pct=b["pct"], cap=b["cap"], floor=b.get("floor", 0.0), stt_sell=s["stt_sell"],
                   exchange_txn=s["exchange_txn"], ipft=s.get("ipft", 0.0), sebi=s["sebi"],
                   stamp_buy=s["stamp_buy"], gst=s["gst"], rounding=costs_cfg.get("rounding", "calculator"),
                   base_bps=sl.get("base_bps", 0.0), range_frac=sl.get("range_frac", 0.0))

    # ------------------------------------------------------------------ statutory + brokerage
    def brokerage_leg(self, value):
        v = np.asarray(value, dtype=float)
        raw = v * self.pct
        b = np.where(raw > self.cap, self.cap, raw)
        b = np.maximum(b, np.where(v > 0, self.floor, 0.0))
        return b if self.rounding == "exact" else np.where(raw > self.cap, self.cap, _r2(b))

    def charges(self, buy_value, sell_value) -> dict[str, np.ndarray]:
        bv, sv = np.asarray(buy_value, dtype=float), np.asarray(sell_value, dtype=float)
        exact = self.rounding == "exact"
        r2 = (lambda x: np.asarray(x, dtype=float)) if exact else _r2
        r0 = (lambda x: np.asarray(x, dtype=float)) if exact else (lambda x: _r0(_r2(x)))
        brokerage = r2(self.brokerage_leg(bv) + self.brokerage_leg(sv))
        turnover = r2(bv + sv)
        stt = r0(sv * self.stt_sell)
        sebi = r2(turnover * self.sebi)
        exch = r2(r2(turnover * self.exchange_txn) + r2(turnover * self.ipft))
        gst = r2(self.gst * (brokerage + exch + sebi))
        stamp = r0(bv * self.stamp_buy)
        total = r2(brokerage + stt + exch + gst + sebi + stamp)
        return {"brokerage": brokerage, "stt": stt, "exchange": exch, "sebi": sebi,
                "gst": gst, "stamp": stamp, "total": total}

    def round_trip(self, side, qty, entry_price, exit_price) -> dict[str, np.ndarray]:
        """Charges for `qty` shares entered at entry_price and closed at exit_price (raw Rs).
        side +1: buy then sell; side -1: sell (short) then buy back."""
        side = np.asarray(side)
        ev, xv = np.asarray(qty) * np.asarray(entry_price), np.asarray(qty) * np.asarray(exit_price)
        buy = np.where(side > 0, ev, xv)
        sell = np.where(side > 0, xv, ev)
        return self.charges(buy, sell)

    # ------------------------------------------------------------------ slippage
    def slip_frac(self, bar_range_frac, mult: float = 1.0):
        """Fractional slippage for one leg given the fill bar's (high-low)/price."""
        r = np.nan_to_num(np.asarray(bar_range_frac, dtype=float), nan=0.0)
        return (self.base_bps / 1e4 + self.range_frac * r) * mult

    def net_pnl(self, side, qty, entry_price, exit_price, slip_entry_frac, slip_exit_frac,
                slip_mult: float = 1.0) -> dict[str, np.ndarray]:
        """Rupee P&L of a round trip: gross, charges, slippage, net."""
        side, qty = np.asarray(side), np.asarray(qty, dtype=float)
        ep, xp = np.asarray(entry_price, dtype=float), np.asarray(exit_price, dtype=float)
        gross = side * (xp - ep) * qty
        ch = self.round_trip(side, qty, ep, xp)["total"]
        slip = (np.asarray(slip_entry_frac) * ep + np.asarray(slip_exit_frac) * xp) * qty * slip_mult
        return {"gross": gross, "charges": ch, "slippage": slip, "net": gross - ch - slip}
