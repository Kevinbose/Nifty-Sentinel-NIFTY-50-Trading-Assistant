"""Phase 4 feature audit -> reports/feature_audit.md + reports/feature_audit.csv

    .venv/Scripts/python -m src.validation.audit

1. Stationarity: ADF (statsmodels) per feature. Stock-level features: median p-value over a
   fixed set of symbols; market-level features (one value per date): the date series. Features
   failing at 5% get a recommended PIT transform (rolling z-score 252 or a difference) and the
   ADF is re-run on the transformed series to confirm.
2. Predictive content: Spearman rank IC vs forward returns.
     Track A (row asof T, traded in session S = next session):
       fwd_1d = log(close_S / open_S)         (the intraday session the features are used in)
       fwd_5d = log(close_{S+4} / open_S)
     Track A hourly / Track B 5m: fwd_1h = log(close 1h later / close now), same session only.
   Stock-level features: mean cross-sectional IC per date, t = mean/sd*sqrt(n_dates).
   Market-level features: time-series Spearman vs the Nifty 50 forward return.
3. Collinearity: pooled Spearman |rho| > 0.9 pairs, with the suggested member to drop
   (lower |IC_1d|).
In-sample diagnostics only; feature selection must be re-done inside walk-forward folds.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from ..common.config import PATHS, features_cfg, pipeline_cfg
from .transforms import rolling_z

log = logging.getLogger("audit")
ID_COLS = {"symbol", "asof_date", "session_date", "available_at", "date", "bar_start", "bar_end",
           "h_available_at", "close", "open", "high", "low", "volume"}
ADF_SYMBOLS = ["RELIANCE", "HDFCBANK", "INFY", "ITC", "TATASTEEL", "SUNPHARMA", "LT", "MARUTI"]


def _adf_p(x: pd.Series) -> float:
    x = x.replace([np.inf, -np.inf], np.nan).dropna()
    if len(x) < 100 or x.nunique() < 5:
        return np.nan
    from statsmodels.tsa.stattools import adfuller
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return float(adfuller(x.to_numpy(dtype=float), maxlag=10, autolag="AIC")[1])
        except Exception:  # noqa: BLE001
            return np.nan


def _is_market_level(df: pd.DataFrame, col: str, date_col: str) -> bool:
    s = df[[date_col, col]].dropna()
    if s.empty:
        return False
    return s.groupby(date_col)[col].nunique().max() <= 1


def _xs_ic(df: pd.DataFrame, feats: list[str], target: str, date_col: str) -> pd.DataFrame:
    """Mean cross-sectional Spearman IC per feature (vectorised over features)."""
    d = df[[date_col, target, *feats]].dropna(subset=[target])
    g = d.groupby(date_col)
    ry = g[target].rank()
    rows = []
    for f in feats:
        m = d[f].notna()
        if m.sum() < 200:
            rows.append((f, np.nan, np.nan, 0))
            continue
        x = d.loc[m, f].groupby(d.loc[m, date_col]).rank()
        y = ry[m].groupby(d.loc[m, date_col]).rank()
        dd = d.loc[m, date_col]
        xc = x - x.groupby(dd).transform("mean")
        yc = y - y.groupby(dd).transform("mean")
        num = (xc * yc).groupby(dd).sum()
        den = np.sqrt((xc ** 2).groupby(dd).sum() * (yc ** 2).groupby(dd).sum())
        ic = (num / den.where(den > 0)).dropna()
        n = len(ic)
        rows.append((f, ic.mean(), ic.mean() / ic.std() * np.sqrt(n) if n > 2 else np.nan, n))
    return pd.DataFrame(rows, columns=["feature", "ic", "ic_t", "n_periods"]).set_index("feature")


def _ts_ic(x: pd.Series, y: pd.Series) -> tuple[float, int]:
    m = x.notna() & y.notna()
    if m.sum() < 60:
        return np.nan, int(m.sum())
    return float(x[m].rank().corr(y[m].rank())), int(m.sum())


def _numeric_features(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ID_COLS and pd.api.types.is_numeric_dtype(df[c])
            and df[c].dtype != bool and df[c].notna().mean() > 0.3 and df[c].nunique() > 2]


def audit_track_a() -> tuple[pd.DataFrame, pd.DataFrame]:
    ta = pd.read_parquet(PATHS.features / "track_a_daily.parquet")
    daily = pd.read_parquet(PATHS.processed / "daily_prices.parquet", columns=["symbol", "date", "open", "close"])
    px = daily.sort_values(["symbol", "date"])
    g = px.groupby("symbol")
    px["fwd_1d"] = np.log(px["close"] / px["open"])
    px["fwd_5d"] = np.log(g["close"].shift(-4) / px["open"])
    ta = ta.merge(px[["symbol", "date", "fwd_1d", "fwd_5d"]].rename(columns={"date": "session_date"}),
                  on=["symbol", "session_date"], how="left")
    bench = px[px.symbol == pipeline_cfg()["benchmark"]].set_index("date")[["fwd_1d", "fwd_5d"]]
    feats = [c for c in _numeric_features(ta) if not c.startswith("fwd_")]

    mk = {f: _is_market_level(ta, f, "asof_date") for f in feats}
    stock_f = [f for f in feats if not mk[f]]
    mkt_f = [f for f in feats if mk[f]]
    res = []
    for h in ("1d", "5d"):
        ic = _xs_ic(ta, stock_f, f"fwd_{h}", "session_date")
        for f in stock_f:
            res.append((f, "stock", h, ic.loc[f, "ic"], ic.loc[f, "ic_t"], ic.loc[f, "n_periods"]))
        m = ta.drop_duplicates("session_date").set_index("session_date")
        yb = bench[f"fwd_{h}"].reindex(m.index)
        for f in mkt_f:
            r, n = _ts_ic(m[f], yb)
            t = r * np.sqrt((n - 2) / max(1e-12, 1 - r * r)) if r == r else np.nan
            res.append((f, "market", h, r, t, n))
    ic = pd.DataFrame(res, columns=["feature", "level", "h", "ic", "ic_t", "n"])
    ic = ic.pivot_table(index=["feature", "level"], columns="h", values=["ic", "ic_t"])
    ic.columns = [f"{a}_{b}" for a, b in ic.columns]
    ic = ic.reset_index().set_index("feature")

    # stationarity
    rows = []
    sub = ta[ta.symbol.isin(ADF_SYMBOLS)].sort_values(["symbol", "asof_date"])
    mdates = ta.drop_duplicates("asof_date").sort_values("asof_date").set_index("asof_date")
    for f in feats:
        if mk[f]:
            p = _adf_p(mdates[f])
            pz = _adf_p(rolling_z(mdates[f], pd.Series(0, index=mdates.index))) if p == p and p > 0.05 else np.nan
            pd_ = _adf_p(mdates[f].diff()) if p == p and p > 0.05 else np.nan
        else:
            ps = [_adf_p(x[f]) for _, x in sub.groupby("symbol")]
            p = float(np.nanmedian(ps)) if np.isfinite(ps).any() else np.nan
            if p == p and p > 0.05:
                z = rolling_z(sub[f], sub["symbol"])
                pz = float(np.nanmedian([_adf_p(z[sub.symbol == s]) for s in ADF_SYMBOLS]))
                pd_ = float(np.nanmedian([_adf_p(x[f].diff()) for _, x in sub.groupby("symbol")]))
            else:
                pz = pd_ = np.nan
        rows.append((f, p, pz, pd_))
    st = pd.DataFrame(rows, columns=["feature", "adf_p", "adf_p_rolling_z252", "adf_p_diff"]).set_index("feature")
    st["stationary_5pct"] = st["adf_p"] <= 0.05

    def rec(r):
        if r.adf_p != r.adf_p:
            return "n/a (too few obs / binary)"
        if r.stationary_5pct:
            return "keep"
        if r.adf_p_rolling_z252 == r.adf_p_rolling_z252 and r.adf_p_rolling_z252 <= 0.05:
            return "rolling z-score 252"
        if r.adf_p_diff == r.adf_p_diff and r.adf_p_diff <= 0.05:
            return "first difference"
        return "review (persistent)"
    st["recommendation"] = st.apply(rec, axis=1)
    out = ic.join(st, how="outer")
    out["coverage"] = ta[out.index].notna().mean()

    # collinearity (pooled Spearman over a sample)
    smp = ta[feats].sample(n=min(20000, len(ta)), random_state=0)
    rk = smp.rank()
    cm = rk.corr()
    pairs = []
    cols = cm.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = cm.iat[i, j]
            if abs(r) > 0.9:
                a, b = cols[i], cols[j]
                ia, ib = abs(out.loc[a, "ic_1d"]), abs(out.loc[b, "ic_1d"])
                drop = b if (ia if ia == ia else 0) >= (ib if ib == ib else 0) else a
                pairs.append((a, b, r, drop))
    pr = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "spearman", "suggest_drop"])
    return out, pr


def audit_intraday() -> pd.DataFrame:
    interval = features_cfg()["intraday"]["interval"]
    tb = pd.read_parquet(PATHS.features / f"track_b_{interval}")
    tb = tb.drop(columns=["year"], errors="ignore")
    tb = tb.sort_values(["symbol", "bar_start"])
    step = {"1m": 60, "5m": 12, "15m": 4}.get(interval, 12)
    g = tb.groupby(["symbol", "date"])["close"]
    tb["fwd_1h"] = np.log(g.shift(-step) / tb["close"])
    tb = tb[tb["usable"]]
    feats = [c for c in _numeric_features(tb) if c != "fwd_1h"]
    ic = _xs_ic(tb, feats, "fwd_1h", "available_at")
    ic.columns = ["ic_1h", "ic_t_1h", "n_bars"]
    ic["coverage"] = tb[ic.index].notna().mean()
    return ic.sort_values("ic_1h", key=lambda s: -s.abs())


def main() -> None:
    a, pairs = audit_track_a()
    b = audit_intraday()
    a.to_csv(PATHS.reports / "feature_audit_track_a.csv")
    b.to_csv(PATHS.reports / "feature_audit_track_b.csv")
    pairs.to_csv(PATHS.reports / "feature_collinear_pairs.csv", index=False)

    from ..eda.run_eda import md
    top = a.dropna(subset=["ic_1d"]).assign(abs_t=lambda x: x["ic_t_1d"].abs()).sort_values("abs_t", ascending=False)
    L = ["# Feature audit (Phase 4)", "",
         "Generated by `src/validation/audit.py`. In-sample diagnostics over the bhavcopy window: use them to "
         "understand features, and redo selection inside each walk-forward fold.", "",
         "## Point-in-time (leakage) tests", "",
         "`tests/test_pit_leakage.py` scrambles every input value whose `available_at` is at/after a decision instant "
         "(Track A: next session 09:15 IST; Track B: an intraday bar time) and requires bit-identical features up to "
         "that instant, for daily, levels, hourly and 5m tables. A mutation check (a planted `shift(-1)` in G1 and a "
         "planted same-day max in G6) is detected by the same harness.", "",
         "## Stationarity (ADF, 5%)", "",
         md(a["recommendation"].value_counts().rename("features").to_frame(), "{:.0f}"), "",
         "Non-stationary features and the transform that fixes them:", "",
         md(a.loc[~a["stationary_5pct"] & a["adf_p"].notna(), ["level", "adf_p", "adf_p_rolling_z252", "adf_p_diff",
                                                                "recommendation"]].sort_values("adf_p"), "{:.3f}"), "",
         "Winsorising is applied in the model pipeline with `rolling_winsor` (quantiles of the previous 252 rows, so "
         "no full-sample statistics).", "",
         "## Track A: Spearman IC (top 30 by |t| at 1d)", "",
         "fwd_1d = open->close of the session the features are used in; fwd_5d = that open -> close 4 sessions later. "
         "Stock features: mean daily cross-sectional rank IC; market features: time-series rank correlation with "
         "Nifty 50.", "",
         md(top.head(30)[["level", "ic_1d", "ic_t_1d", "ic_5d", "ic_t_5d", "coverage"]], "{:.3f}"), "",
         f"## Track B ({features_cfg()['intraday']['interval']}, {int(b['n_bars'].max())} bar times): "
         "Spearman IC vs forward 1h (top 25 by |IC|)", "",
         md(b.head(25), "{:.3f}"), "",
         f"## Collinearity: {len(pairs)} pairs with |rho| > 0.9", "",
         md(pairs.sort_values("spearman", key=lambda s: -s.abs()).head(40), "{:.3f}", index=False), "",
         "Full tables: `reports/feature_audit_track_a.csv`, `reports/feature_audit_track_b.csv`, "
         "`reports/feature_collinear_pairs.csv`.", ""]
    (PATHS.reports / "feature_audit.md").write_text("\n".join(L), encoding="utf-8")
    log.info("wrote feature_audit.md: %d track A features, %d track B features, %d collinear pairs",
             len(a), len(b), len(pairs))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    main()
