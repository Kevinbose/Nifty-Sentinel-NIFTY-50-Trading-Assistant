"""Go/no-go gates (decision point 2). Pure function so the daemon, report and tests share it.

    GO_MODEL : the model passes every gate AND beats the plain rules (L0)
    GO_RULES : the model fails or does not add value, but a plain rule passes the same gates
    NO_GO    : nothing passes -> every buy/sell alert stays PAPER (informational)
"""
from __future__ import annotations

import math

DEFAULT = {"min_oof_trades": 150, "min_cpcv_pos_frac": 0.70, "min_dsr": 0.95, "max_pbo": 0.30,
           "min_holdout_trades": 40, "min_holdout_ratio": 0.5}


def _ok(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def check(res: dict, g: dict | None = None) -> dict[str, bool]:
    """res keys: oof_trades, oof_net_2x, cpcv_pos_frac, dsr, pbo, holdout_trades, holdout_net, dev_net."""
    g = {**DEFAULT, **(g or {})}
    hn, dn = res.get("holdout_net"), res.get("dev_net")
    return {
        "enough_trades": res.get("oof_trades", 0) >= g["min_oof_trades"],
        "positive_at_2x_slippage": _ok(res.get("oof_net_2x")) and res["oof_net_2x"] > 0,
        "cpcv_paths_positive": _ok(res.get("cpcv_pos_frac")) and res["cpcv_pos_frac"] >= g["min_cpcv_pos_frac"],
        "dsr": _ok(res.get("dsr")) and res["dsr"] >= g["min_dsr"],
        "pbo": _ok(res.get("pbo")) and res["pbo"] <= g["max_pbo"],
        "holdout": (res.get("holdout_trades", 0) >= g["min_holdout_trades"] and _ok(hn) and _ok(dn)
                    and dn > 0 and hn >= g["min_holdout_ratio"] * dn),
    }


def evaluate_gates(model: dict, rules: dict | None = None, g: dict | None = None) -> dict:
    mc = check(model, g)
    rc = check(rules, g) if rules else {}
    beats_l0 = (not rules) or (_ok(model.get("oof_net_2x")) and _ok(rules.get("oof_net_2x"))
                               and model["oof_net_2x"] > rules["oof_net_2x"])
    if all(mc.values()) and beats_l0:
        status = "GO_MODEL"
    elif rc and all(rc.values()):
        status = "GO_RULES"
    else:
        status = "NO_GO"
    return {"status": status, "model_checks": mc, "rules_checks": rc, "model_beats_rules": bool(beats_l0),
            "paper": status == "NO_GO"}
