"""Group 3: F&O positioning (Jul-2024+): PCR, futures OI buildup, basis, OI walls.

Keyed (underlying, date) as-of the EOD session. Index underlyings (NIFTY, BANKNIFTY) are
pivoted to market-wide columns (`nifty_*`) and broadcast to all stocks in Track A.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.config import features_cfg

BUILDUP = {1: "long_buildup", 2: "short_buildup", 3: "short_covering", 4: "long_unwinding"}


def futures(fut: pd.DataFrame) -> pd.DataFrame:
    f = fut.copy()
    oi = f.pivot_table(index=["underlying", "date"], columns="bucket", values="OpnIntrst", aggfunc="sum").fillna(0)
    oi.columns = [f"fut_oi_{c}" for c in oi.columns]
    tot = f.groupby(["underlying", "date"]).agg(fut_oi_total=("OpnIntrst", "sum"),
                                                fut_oi_chg=("ChngInOpnIntrst", "sum"),
                                                fut_volume=("TtlTradgVol", "sum"))
    near = (f[f["bucket"] == "near"].sort_values("XpryDt").groupby(["underlying", "date"]).first()
            [["ClsPric", "PrvsClsgPric", "UndrlygPric", "dte"]])
    out = oi.join(tot).join(near).reset_index().sort_values(["underlying", "date"])
    prev_oi = out["fut_oi_total"] - out["fut_oi_chg"]
    out["fut_oi_pct_chg"] = out["fut_oi_chg"] / prev_oi.replace(0, np.nan)
    out["fut_price_chg"] = out["ClsPric"] / out["PrvsClsgPric"] - 1
    out["fut_basis_ann"] = (out["ClsPric"] / out["UndrlygPric"] - 1) * 365 / out["dte"].clip(lower=1)
    cols = [c for c in ["fut_oi_next", "fut_oi_far"] if c in out]
    out["fut_rollover_share"] = out[cols].sum(axis=1) / out["fut_oi_total"].replace(0, np.nan)
    up_p, up_oi = out["fut_price_chg"] > 0, out["fut_oi_pct_chg"] > 0
    code = np.select([up_p & up_oi, ~up_p & up_oi, up_p & ~up_oi, ~up_p & ~up_oi], [1, 2, 3, 4], 0)
    out["oi_buildup_code"] = np.where(out["fut_price_chg"].isna() | out["fut_oi_pct_chg"].isna(), 0, code)
    for k, name in BUILDUP.items():
        out[f"oi_{name}"] = (out["oi_buildup_code"] == k).astype(int)
    by = out["underlying"]
    out["fut_oi_pct_chg_5d"] = out["fut_oi_total"] / out.groupby(by)["fut_oi_total"].shift(5) - 1
    return out.drop(columns=["ClsPric", "PrvsClsgPric", "dte"]).rename(columns={"UndrlygPric": "fut_spot"})


def options(agg: pd.DataFrame) -> pd.DataFrame:
    lags = features_cfg()["fno"]["pcr_change_lags"]
    a = agg.copy()
    tot = a.pivot_table(index=["underlying", "date"], columns="OptnTp",
                        values=["OpnIntrst", "TtlTradgVol", "ChngInOpnIntrst"], aggfunc="sum")
    tot.columns = [f"{v}_{t}" for v, t in tot.columns]
    near = a[a["exp_rank"] == 1].pivot_table(index=["underlying", "date"], columns="OptnTp",
                                            values="OpnIntrst", aggfunc="sum")
    near.columns = [f"near_oi_{c}" for c in near.columns]
    out = tot.join(near).reset_index().sort_values(["underlying", "date"])
    out["pcr_oi"] = out["OpnIntrst_PE"] / out["OpnIntrst_CE"].replace(0, np.nan)
    out["pcr_vol"] = out["TtlTradgVol_PE"] / out["TtlTradgVol_CE"].replace(0, np.nan)
    out["pcr_oi_near"] = out["near_oi_PE"] / out["near_oi_CE"].replace(0, np.nan)
    out["opt_oi_chg_ce_pct"] = out["ChngInOpnIntrst_CE"] / (out["OpnIntrst_CE"] - out["ChngInOpnIntrst_CE"]).replace(0, np.nan)
    out["opt_oi_chg_pe_pct"] = out["ChngInOpnIntrst_PE"] / (out["OpnIntrst_PE"] - out["ChngInOpnIntrst_PE"]).replace(0, np.nan)
    g = out.groupby("underlying")["pcr_oi"]
    for k in lags:
        out[f"pcr_oi_chg_{k}d"] = out["pcr_oi"] - g.shift(k)
    keep = ["underlying", "date", "pcr_oi", "pcr_vol", "pcr_oi_near", "opt_oi_chg_ce_pct",
            "opt_oi_chg_pe_pct"] + [f"pcr_oi_chg_{k}d" for k in lags]
    return out[keep]


def oi_walls(stk: pd.DataFrame) -> pd.DataFrame:
    """Max call-OI strike (resistance) and max put-OI strike (support) on the nearest expiry
    that is not expiring today (expiry-day OI collapses)."""
    if stk is None or stk.empty:
        return pd.DataFrame(columns=["underlying", "date"])
    s = stk[stk["dte"] >= 1]
    first = s.groupby(["underlying", "date"])["XpryDt"].transform("min")
    s = s[s["XpryDt"] == first]
    idx_ce = s[s["OptnTp"] == "CE"].groupby(["underlying", "date"])["OpnIntrst"].idxmax()
    idx_pe = s[s["OptnTp"] == "PE"].groupby(["underlying", "date"])["OpnIntrst"].idxmax()
    ce = s.loc[idx_ce, ["underlying", "date", "StrkPric", "OpnIntrst", "UndrlygPric"]].rename(
        columns={"StrkPric": "call_wall", "OpnIntrst": "call_wall_oi", "UndrlygPric": "wall_spot"})
    pe = s.loc[idx_pe, ["underlying", "date", "StrkPric", "OpnIntrst"]].rename(
        columns={"StrkPric": "put_wall", "OpnIntrst": "put_wall_oi"})
    return ce.merge(pe, on=["underlying", "date"], how="outer")


def build(fno: dict[str, pd.DataFrame], atr: pd.DataFrame) -> pd.DataFrame:
    """atr: (underlying, date, atr14) in price units for stocks and index underlyings."""
    out = futures(fno["futures"]).merge(options(fno["options_agg"]), on=["underlying", "date"], how="outer")
    walls = oi_walls(fno.get("options_strikes"))
    if len(walls):
        out = out.merge(walls, on=["underlying", "date"], how="left").merge(atr, on=["underlying", "date"], how="left")
        out["dist_call_wall_atr"] = (out["call_wall"] - out["wall_spot"]) / out["atr14"]
        out["dist_put_wall_atr"] = (out["wall_spot"] - out["put_wall"]) / out["atr14"]
        out["wall_width_atr"] = (out["call_wall"] - out["put_wall"]) / out["atr14"]
        out = out.drop(columns=["atr14"])
    return out
