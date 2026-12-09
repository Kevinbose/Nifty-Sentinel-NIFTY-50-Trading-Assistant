"""open_sell building blocks on a tiny synthetic frame (no data files needed)."""
import numpy as np
import pandas as pd

from src.model import open_sell as O


def _ds():
    bs = pd.to_datetime(["2024-01-02 09:20", "2024-01-02 09:25", "2024-01-03 09:20", "2024-01-04 09:25"]).tz_localize(
        "Asia/Kolkata")
    d = pd.DataFrame({"bar_start": bs, "date": bs.tz_localize(None).normalize()})
    d["p_L_opt"] = [100.0, 5.0, -300.0, 7.0]
    d["p_S_opt"] = [-40.0, 6.0, np.nan, 8.0]          # day 2: no option estimate -> no trade
    d["p_L_net2"], d["p_S_net2"] = d["p_L_opt"] - 10, d["p_S_opt"] - 10
    d["p_L_reason"], d["p_S_reason"] = "vertical", "sl"
    return d


def test_first_rows_and_straddle_and_side():
    ds = _ds()
    rows = O.first_rows(ds, ["p"])
    assert rows.tolist() == [0]                       # 09:20 bar with both legs priced; day 3 has no 09:20 bar
    t = O.trades(ds, rows, "p", "straddle")
    assert t["net"].tolist() == [60.0] and t["net2"].tolist() == [40.0] and t["reason"].tolist() == ["vertical/sl"]
    t = O.trades(ds, np.array([0, 1]), "p", "model_side", np.array([-1, 1]))
    assert t["net"].tolist() == [-40.0, 5.0]


def test_block_paths_cover_all_days():
    days = pd.date_range("2024-01-01", periods=12)
    t = pd.DataFrame({"date": days[::2], "net": np.arange(6, dtype=float)})
    p = O.block_paths(t, days, n=6)
    assert len(p) == 6 and sum(p) == t["net"].sum()
