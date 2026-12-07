from src.model.gates import evaluate_gates

GOOD = {"oof_trades": 300, "oof_net_2x": 4.0, "cpcv_pos_frac": 0.8, "dsr": 0.97, "pbo": 0.1,
        "holdout_trades": 60, "holdout_net": 3.0, "dev_net": 5.0}


def test_go_model_when_all_pass_and_beats_rules():
    r = evaluate_gates(GOOD, {**GOOD, "oof_net_2x": 1.0})
    assert r["status"] == "GO_MODEL" and not r["paper"]


def test_go_rules_when_model_adds_nothing():
    r = evaluate_gates({**GOOD, "oof_net_2x": 0.5}, GOOD)
    assert r["status"] == "GO_RULES"


def test_no_go_on_any_failure():
    for k, v in [("oof_trades", 100), ("oof_net_2x", -0.1), ("cpcv_pos_frac", 0.6), ("dsr", 0.9),
                 ("pbo", 0.5), ("holdout_net", 2.0), ("holdout_trades", 10), ("dsr", float("nan"))]:
        r = evaluate_gates({**GOOD, k: v}, {**GOOD, "oof_net_2x": -1.0})
        assert r["status"] == "NO_GO" and r["paper"], k
