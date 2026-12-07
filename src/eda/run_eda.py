"""Phase 2 EDA -> reports/eda_summary.md (+ reports/figures/*.png).

    .venv/Scripts/python -m src.eda.run_eda

Reads only data/processed and data/features. Every statistic is descriptive/in-sample:
it is for understanding the data and choosing features, NOT evidence of an edge.
Forward returns are "tradeable": entry at the next session's open, exit at close t+h.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..common.config import PATHS, pipeline_cfg  # noqa: E402
from ..common.market import nifty50  # noqa: E402
from ..features._util import g_wilder, true_range  # noqa: E402

log = logging.getLogger("eda")
FIG = PATHS.reports / "figures"
BUCKETS = [("open 09:15-10:15", "09:15", "10:15"), ("mid 10:15-14:30", "10:15", "14:30"),
           ("close 14:30-15:30", "14:30", "15:30")]


# ------------------------------------------------------------------ helpers
def md(df: pd.DataFrame, fmt: str = "{:.3f}", index: bool = True) -> str:
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        cells = []
        for v in r.values:
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else fmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def tstat(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 else np.nan


def fwd_returns(px: pd.DataFrame, hz=(1, 3, 5)) -> pd.DataFrame:
    """px: symbol,date,open,close (adjusted). Entry next open, exit close t+h."""
    px = px.sort_values(["symbol", "date"]).copy()
    g = px.groupby("symbol")
    entry = g["open"].shift(-1)
    for h in hz:
        px[f"fwd_{h}d"] = np.log(g["close"].shift(-h) / entry)
    return px


def savefig(name: str) -> str:
    FIG.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=110)
    plt.close()
    return f"![{name}](figures/{name})"


def hm_to_min(s: pd.Series) -> pd.Series:
    return s.dt.hour * 60 + s.dt.minute


# ------------------------------------------------------------------ sections
def coverage(daily, cal, bhav_dates, q) -> list[str]:
    L = ["## 1. Coverage, missingness, calendar", ""]
    rows = []
    for name, path in [("daily_prices", "daily_prices.parquet"), ("fno_futures", "fno_futures.parquet"),
                       ("fno_options_agg", "fno_options_agg.parquet")]:
        d = pd.read_parquet(PATHS.processed / path, columns=["date"])
        if name == "daily_prices":
            for k in ["stock", "index", "global"]:
                dk = daily[daily.kind == k]
                rows.append((f"daily {k}", len(dk), str(dk.date.min().date()), str(dk.date.max().date())))
            continue
        rows.append((name, len(d), str(d.date.min().date()), str(d.date.max().date())))
    rows.append(("bhavcopy_eq", q["bhavcopy"]["rows"], str(bhav_dates.min().date()), str(bhav_dates.max().date())))
    for itv in ["1h", "15m", "5m", "1m"]:
        k = q.get(f"intraday_{itv}", {})
        rows.append((f"intraday {itv}", k.get("rows"), k.get("first", "")[:10], k.get("last", "")[:10]))
    L += [md(pd.DataFrame(rows, columns=["dataset", "rows", "first", "last"]), index=False), ""]

    st = daily[(daily.kind == "stock") & (daily.date >= "2015-01-01")]
    nse_days = daily.loc[daily.symbol == pipeline_cfg()["benchmark"], ["date"]].assign(y=lambda x: x.date.dt.year)
    per_year = nse_days.groupby("y").size()
    cov = st.assign(y=st.date.dt.year).groupby(["symbol", "y"]).size().unstack().div(per_year, axis=1).clip(upper=1)
    plt.figure(figsize=(10, 11))
    plt.imshow(cov.fillna(0).values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    plt.yticks(range(len(cov)), cov.index, fontsize=6)
    plt.xticks(range(len(cov.columns)), cov.columns, rotation=90, fontsize=7)
    plt.colorbar(label="share of NSE sessions with a bar")
    plt.title("Daily coverage: Nifty-50 stocks x year (white = not listed yet)")
    L += ["**Stock coverage by year** (late listings = survivorship/short-history names):", "",
          savefig("coverage_stocks.png"), ""]

    ta = pd.read_parquet(PATHS.features / "track_a_daily.parquet")
    groups = {
        "G1 daily": ["ret_1d", "vol_yz_20", "atr_pct", "dist_ema50", "beta_60d", "alpha_20d", "rs_21d"],
        "G7 levels/fib": ["d_pivot_atr", "d_swing_res_atr", "d_swing_sup_atr", "fib20_pos", "fib60_pos"],
        "G2 breadth": ["breadth_pct_above_sma50", "breadth_mcclellan"],
        "G2 delivery": ["deliv_pct_z20", "deliv_spike_2sd"],
        "G3 stock F&O": ["pcr_oi", "fut_basis_ann", "oi_buildup_code", "dist_call_wall_atr"],
        "G3 index F&O": ["nifty_pcr_oi", "nifty_dist_call_wall_atr"],
        "G4 macro": ["SP500_ret", "USDINR_ret", "NIKKEI_ret", "corr_gap_sp500_20d"],
    }
    m = ta.asof_date.dt.to_period("M")
    nan = pd.DataFrame({g: ta[c].isna().mean(axis=1).groupby(m).mean() for g, c in groups.items()})
    plt.figure(figsize=(11, 4))
    plt.imshow(nan.T.values, aspect="auto", cmap="Reds", vmin=0, vmax=1)
    plt.yticks(range(len(nan.columns)), nan.columns, fontsize=8)
    plt.xticks(range(0, len(nan), 3), [str(p) for p in nan.index[::3]], rotation=90, fontsize=7)
    plt.colorbar(label="NaN share")
    plt.title("Track A feature NaN share by month and group")
    L += ["**Feature NaN heatmap (Track A)**: F&O NaN before 2024-07 is structural (UDiFF files start "
          "2024-07-08); swing levels are NaN until a fractal is confirmed.", "", savefig("nan_heatmap_track_a.png"), ""]

    c = cal.copy()
    bd = pd.bdate_range(c.date.min(), c.date.max())
    hol = pd.Series(sorted(set(bd) - set(c.date)))
    hy = hol.groupby(hol.dt.year).size().rename("weekday holidays")
    L += ["**Calendar (bhavcopy period)**", "",
          md(pd.DataFrame(hy)), "",
          "* Special (weekend) sessions: " + ", ".join(str(d.date()) for d in c.loc[c.special_session, "date"])
          + " (Budget 2025-02-01 / 2026-02-01, DR-site drills 2024).",
          "* Muhurat sessions: " + ", ".join(str(d.date()) for d in c.loc[c.get("muhurat", False) == True, "date"])  # noqa: E712
          + ". Yahoo has no intraday bars for them (evening session); EOD files exist.",
          "* The calendar is built from the exchange files, so holidays never need a hard-coded list.", ""]
    L += ["**Cleaning findings** (from `data/processed/quality.json`):", "",
          f"* Corporate-action events: {q['bhavcopy'].get('ca_events_by_source')} - NSE `PREV_CLOSE` is NOT "
          "adjusted in `sec_bhavdata_full`, Yahoo split records are sometimes wrong (BAJFINANCE 2025-06-16 recorded "
          "2:1, true factor 1/10), Yahoo misses demergers (TMPV, ITC Hotels) -> one event table, forward adjustment.",
          f"* Yahoo daily disagreeing with the exchange by >2% on a day: {q['daily'].get('yahoo_disagrees_vs_nse')} rows "
          "(e.g. 2025-03-18 stale prints) -> exchange bhavcopy is the source inside its coverage.",
          f"* Intraday bars Yahoo had back-adjusted (restored to raw, then forward-adjusted): "
          f"1h={q['intraday_1h'].get('yahoo_backadjusted_bars')}, 5m={q['intraday_5m'].get('yahoo_backadjusted_bars')}, "
          f"1m={q['intraday_1m'].get('yahoo_backadjusted_bars')}.",
          f"* Opening-auction bars with zero volume: 5m={q['intraday_5m']['open_auction_zero_vol']}, "
          f"1h={q['intraday_1h']['open_auction_zero_vol']} (Yahoo puts the 09:00-09:08 call-auction volume nowhere).", ""]
    return L


def seasonality(b5: pd.DataFrame, b15: pd.DataFrame, b1h: pd.DataFrame) -> list[str]:
    L = ["## 2. Intraday seasonality (IST): the U-shape", ""]
    s = b5[b5.kind == "stock"].sort_values(["symbol", "bar_start"]).copy()
    prev = s.groupby(["symbol", "date"])["close"].shift()
    s["absret"] = np.log(s["close"] / prev.fillna(s["open"])).abs()
    s = s[~s.flag_close_anomaly]
    s["tod"] = s.bar_start.dt.strftime("%H:%M")
    vola = s.groupby("tod")["absret"].mean() * 1e4

    v = b15[(b15.kind == "stock") & b15.usable].copy()
    v["share"] = v.volume / v.groupby(["symbol", "date"])["volume"].transform("sum")
    v["tod"] = v.bar_start.dt.strftime("%H:%M")
    vshare = v.groupby("tod")["share"].mean() * 100

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].bar(vola.index, vola.values, color="#3b6ea5")
    ax[0].set_title(f"mean |5m return| (bps) by bar start, stocks, {s.date.nunique()} sessions")
    ax[0].set_xticks(range(0, len(vola), 6))
    ax[0].set_xticklabels(vola.index[::6], rotation=90)
    ax[1].bar(vshare.index, vshare.values, color="#c9733b")
    ax[1].set_title("mean share of day volume (%) per 15m bar")
    ax[1].tick_params(axis="x", rotation=90)
    img = savefig("u_shape.png")

    rows = []
    mins5 = hm_to_min(s.bar_start)
    mins15 = hm_to_min(v.bar_start)
    for name, a, z in BUCKETS:
        lo, hi = int(a[:2]) * 60 + int(a[3:]), int(z[:2]) * 60 + int(z[3:])
        m5 = (mins5 >= lo) & (mins5 < hi)
        m15 = (mins15 >= lo) & (mins15 < hi)
        per_day_share = v[m15].groupby(["symbol", "date"])["share"].sum().mean() * 100
        rows.append((name, s.loc[m5, "absret"].mean() * 1e4, per_day_share, per_day_share / ((hi - lo) / 375 * 100)))
    tb = pd.DataFrame(rows, columns=["bucket", "mean |5m ret| bps", "% of day volume", "volume intensity vs uniform"])

    h = b1h[(b1h.kind == "stock")].sort_values(["symbol", "bar_start"]).copy()
    hp = h.groupby(["symbol", "date"])["close"].shift()
    h["absret"] = np.log(h.close / hp.fillna(h.open)).abs() * 1e4
    hv = h.groupby(h.bar_start.dt.strftime("%H:%M"))["absret"].mean()
    L += [f"5m volatility ({s.date.nunique()} sessions, {s.date.min().date()} to {s.date.max().date()}) and 15m volume share; the 15:25/15:28 closing-auction prints are excluded "
          "(`flag_close_anomaly`).", "", img, "", md(tb, index=False), "",
          "Two-year check with 1h bars (mean |hourly return|, bps): " +
          ", ".join(f"{k} {v_:.0f}" for k, v_ in hv.items()) + ".", "",
          "Read: the first hour carries the most movement and a disproportionate share of volume, midday is the "
          "quietest, and activity picks up again into the close. Features that are time-of-day-sensitive "
          "(volume, range) are therefore z-scored within the same clock slot (`h_tod_volume_z`, ORB `rel_volume`).", ""]
    return L


def overnight_intraday(bhav: pd.DataFrame, daily: pd.DataFrame) -> list[str]:
    L = ["### 2b. Overnight vs intraday return decomposition", ""]
    b = bhav[bhav.series == "EQ"].sort_values(["symbol", "date"]).copy()
    g = b.groupby("symbol")
    b["overnight"] = np.log(b.open_adj / g.close_adj.shift())
    b["intraday"] = np.log(b.close_adj / b.open_adj)
    b["med_turn"] = g["turnover_lacs"].transform(lambda x: x.rolling(60, min_periods=40).median().shift())
    bench = pipeline_cfg()["benchmark"]
    n = daily[daily.symbol == bench].set_index("date").sort_index()
    n = n[n.index >= "2015-01-01"]
    rows = []
    for name, x in [("Nifty 50 index (2015+)", pd.DataFrame({"overnight": np.log(n.open / n.close.shift()),
                                                             "intraday": np.log(n.close / n.open)})),
                    ("Nifty 50 stocks", b[b.symbol.isin(set(nifty50()["symbol"]))]),
                    ("liquid stocks (turnover > Rs10cr)", b[b.med_turn > 1000])]:
        rows.append({"universe": name, "n": int(x.intraday.notna().sum()),
                     "overnight mean bps/day": x.overnight.mean() * 1e4, "intraday mean bps/day": x.intraday.mean() * 1e4,
                     "overnight hit %": 100 * (x.overnight > 0).mean(), "intraday hit %": 100 * (x.intraday > 0).mean()})
    L += [md(pd.DataFrame(rows), "{:.2f}", index=False), "",
          "Read: in Indian equities the average **open-to-close return is negative and the close-to-open return "
          "positive** (the opening call auction prices in the overnight demand). An intraday model therefore starts "
          "with a structural headwind on longs bought at the open; its labels must be measured from the actual "
          "entry bar, and long and short signals need separate thresholds. This is also why every 'fwd from next "
          "open' bucket in section 6 is negative: compare buckets with each other, not with zero.", ""]
    return L


def orb(b5: pd.DataFrame, daily: pd.DataFrame) -> list[str]:
    L = ["## 3. Opening-range breakout (ORB 15 / 30)", ""]
    st = daily[daily.kind == "stock"].sort_values(["symbol", "date"]).copy()
    st["atr14"] = g_wilder(true_range(st.high, st.low, st.groupby("symbol").close.shift()), st["symbol"], 14)
    st["atr_prev"] = st.groupby("symbol")["atr14"].shift()
    atr = st.set_index(["symbol", "date"])["atr_prev"]

    s = b5[(b5.kind == "stock") & ~b5.flag_close_anomaly].sort_values(["symbol", "bar_start"])
    s = s.assign(mins=hm_to_min(s.bar_start) - (9 * 60 + 15))
    res = []
    for (sym, d), g in s.groupby(["symbol", "date"], sort=False):
        a = atr.get((sym, d), np.nan)
        for m in (15, 30):
            orw = g[g.mins < m]
            post = g[g.mins >= m]
            if len(orw) < m // 5 or post.empty:
                continue
            hi, lo = orw.high.max(), orw.low.min()
            w = hi - lo
            c, H, Lw = post.close.values, post.high.values, post.low.values
            up = np.nonzero(c > hi)[0]
            dn = np.nonzero(c < lo)[0]
            first_up = up[0] if len(up) else 10**9
            first_dn = dn[0] if len(dn) else 10**9
            if first_up == first_dn == 10**9:
                res.append((sym, d, m, w / a if a else np.nan, "none", np.nan, np.nan))
                continue
            side = "long" if first_up < first_dn else "short"
            i = min(first_up, first_dn)
            tgt = hi + w if side == "long" else lo - w
            stop = lo if side == "long" else hi
            outcome = "eod"
            for j in range(i + 1, len(c)):
                hit_t = H[j] >= tgt if side == "long" else Lw[j] <= tgt
                hit_s = Lw[j] <= stop if side == "long" else H[j] >= stop
                if hit_s:
                    outcome = "stop"
                    break
                if hit_t:
                    outcome = "target"
                    break
            eod_r = (c[-1] / c[i] - 1) * (1 if side == "long" else -1)
            res.append((sym, d, m, w / a if a else np.nan, side + ":" + outcome, eod_r, g.mins.iloc[len(orw) + i]))
    r = pd.DataFrame(res, columns=["symbol", "date", "m", "width_atr", "result", "eod_ret", "breakout_min"])
    r["side"] = r.result.str.split(":").str[0]
    r["outcome"] = r.result.str.split(":").str[-1]
    rows = []
    for m in (15, 30):
        x = r[r.m == m]
        bo = x[x.side != "none"]
        rows.append({"ORB": f"{m}m", "symbol-days": len(x), "breakout %": 100 * len(bo) / len(x),
                     "target(1R) %": 100 * (bo.outcome == "target").mean(), "stop %": 100 * (bo.outcome == "stop").mean(),
                     "neither->EOD %": 100 * (bo.outcome == "eod").mean(),
                     "median OR width (x ATR)": x.width_atr.median(),
                     "median breakout (min after open)": bo.breakout_min.median()})
    tb = pd.DataFrame(rows)
    r30 = r[(r.m == 30) & (r.side != "none")].dropna(subset=["width_atr"]).copy()
    r30["width_tercile"] = pd.qcut(r30.width_atr, 3, labels=["narrow", "mid", "wide"])
    wt = r30.groupby("width_tercile", observed=True).agg(
        n=("outcome", "size"), target_pct=("outcome", lambda o: 100 * (o == "target").mean()),
        stop_pct=("outcome", lambda o: 100 * (o == "stop").mean()), width_atr_median=("width_atr", "median"))
    sd = r30.groupby("side").agg(n=("outcome", "size"), target_pct=("outcome", lambda o: 100 * (o == "target").mean()),
                                 stop_pct=("outcome", lambda o: 100 * (o == "stop").mean()))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(r[r.m == 15].width_atr.dropna().clip(upper=1.5), bins=40, alpha=0.6, label="ORB15")
    ax.hist(r[r.m == 30].width_atr.dropna().clip(upper=1.5), bins=40, alpha=0.6, label="ORB30")
    ax.set_xlabel("opening range width / previous-day ATR14")
    ax.legend()
    img = savefig("orb_width_atr.png")
    L += ["Rules (descriptive): range = high/low of the first m minutes; breakout = first 5m *close* beyond it; "
          "target = 1x range width beyond the level, stop = the opposite side of the range; same-bar touch counts as "
          f"stop (conservative). {r.date.nunique()} sessions x {r.symbol.nunique()} stocks.", "", md(tb, "{:.2f}", index=False), "",
          "By opening-range width (ORB30):", "", md(wt, "{:.2f}"), "", "By side (ORB30):", "", md(sd, "{:.2f}"), "",
          img, "", "Read: the first 30 minutes typically spans a large fraction of the whole day's ATR, so ORB30 "
          "targets are often out of reach. The width-in-ATR features (`orb*_width_atr`) let the model learn when a "
          "breakout has room to run.", ""]
    return L


def regimes(daily: pd.DataFrame) -> list[str]:
    L = ["## 4. Volatility regimes: India VIX / realised-vol terciles", ""]
    bench = pipeline_cfg()["benchmark"]
    nf = daily[daily.symbol == bench].set_index("date").sort_index()
    vix = daily[daily.symbol == "INDIAVIX"].set_index("date")["close"].sort_index()
    df = pd.DataFrame({"ret": np.log(nf.close).diff(), "range": (nf.high - nf.low) / nf.close.shift(),
                       "gap": np.log(nf.open / nf.close.shift())})
    df["vix"] = vix.reindex(df.index)
    df["rv20"] = df.ret.rolling(20).std() * np.sqrt(252)
    df["next_absret"] = df.ret.abs().shift(-1) * 100
    df["next_range"] = df.range.shift(-1) * 100
    df["next_absgap"] = df.gap.abs().shift(-1) * 100
    df["next_5d"] = (np.log(nf.close).shift(-5) - np.log(nf.close)) * 100

    st = daily[(daily.kind == "stock") & (daily.date >= "2015-01-01")]
    piv = np.log(st.pivot(index="date", columns="symbol", values="close")).diff()
    avgc = {}
    dates = piv.index
    arr = piv.values
    for i in range(20, len(dates)):
        w = arr[i - 19:i + 1]
        ok = ~np.isnan(w).any(axis=0)
        if ok.sum() < 20:
            continue
        cm = np.corrcoef(w[:, ok].T)
        n = cm.shape[0]
        avgc[dates[i]] = (cm.sum() - n) / (n * (n - 1))
    df["avg_pair_corr_20d"] = pd.Series(avgc)
    df = df[df.index >= "2015-01-01"].dropna(subset=["vix"])
    df["vix_tercile"] = pd.qcut(df.vix, 3, labels=["low", "mid", "high"])
    df["rv_tercile"] = pd.qcut(df.rv20, 3, labels=["low", "mid", "high"])
    cols = ["vix", "next_absret", "next_range", "next_absgap", "next_5d", "avg_pair_corr_20d"]
    t1 = df.groupby("vix_tercile", observed=True)[cols].mean()
    t2 = df.groupby("rv_tercile", observed=True)[["rv20", *cols[1:]]].mean()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    t1[["next_absret", "next_range"]].plot.bar(ax=ax[0], rot=0, title="Nifty next-day |ret| / range (%) by VIX tercile")
    t1["avg_pair_corr_20d"].plot.bar(ax=ax[1], rot=0, color="#7a4ea5", title="avg pairwise corr (20d) of Nifty-50 stocks")
    img = savefig("vix_terciles.png")
    L += ["Terciles over 2015-2026 (in-sample cut points; the model uses the rolling `vix_pct_252` instead).", "",
          "By India VIX tercile:", "", md(t1), "", "By Nifty 20d realised-vol tercile:", "", md(t2), "", img, "",
          "Read: high-VIX days are followed by roughly double the range of low-VIX days and stocks move together "
          "much more (higher average pairwise correlation), so stock-specific signals matter less in that regime. "
          "Stop/target sizing must scale with ATR, and regime features (`vix`, `vix_pct_252`, `mkt_rvol_20`) "
          "should interact with every other signal.", ""]
    return L


def lead_lag(ta: pd.DataFrame, daily: pd.DataFrame) -> list[str]:
    from ..features import macro
    L = ["## 5. Global lead-lag: overnight world -> Nifty opening gap", ""]
    bench = pipeline_cfg()["benchmark"]
    nf = daily[daily.symbol == bench].set_index("date").sort_index()
    sessions = pd.DatetimeIndex(nf.index[nf.index >= "2015-01-01"])
    mac = macro.build(daily, sessions).set_index("session_date")
    gap = np.log(nf.open / nf.close.shift()).rename("nifty_gap")
    o2c = np.log(nf.close / nf.open).rename("nifty_open_to_close")
    df = mac.join(gap).join(o2c)
    names = [c for c in mac.columns if c.endswith("_ret") and not c.endswith("_5d")]
    tb = pd.DataFrame({"corr with gap": df[names].corrwith(df.nifty_gap),
                       "spearman with gap": df[names].corrwith(df.nifty_gap, method="spearman"),
                       "corr with open->close": df[names].corrwith(df.nifty_open_to_close),
                       "n": df[names].notna().sum()}).sort_values("corr with gap", ascending=False)
    roll = df.nifty_gap.rolling(250, min_periods=150).corr(df.SP500_ret)
    plt.figure(figsize=(9, 3))
    roll.plot(title="rolling 1y corr: Nifty opening gap vs prior S&P 500 session return")
    plt.axhline(0, color="k", lw=0.5)
    img = savefig("leadlag_sp500_gap.png")
    L += ["Each global return is the latest close **known before 09:15 IST** of the Nifty session "
          "(`merge_asof` backward, strict). NIKKEI/HANGSENG therefore come from the *previous* Asian session "
          "(Tokyo closes 12:00 IST), so their low numbers here are by construction, not because Asia is irrelevant "
          "intraday.", "", md(tb), "", img, "",
          "Read: US equity returns explain a meaningful part of the opening gap, but almost nothing of the "
          "open-to-close move: the gap prices the overnight news, the session does not keep drifting. Gap features "
          "belong in the opening-bar model; intraday signals should be measured *after* the gap.", ""]
    return L


def delivery(bhav: pd.DataFrame) -> list[str]:
    L = ["## 6. Delivery % spikes (> 2 sigma) and forward 1-5d returns", ""]
    b = bhav[bhav.series == "EQ"].sort_values(["symbol", "date"]).copy()
    g = b.groupby("symbol")
    b["med_turn"] = g["turnover_lacs"].transform(lambda x: x.rolling(60, min_periods=40).median().shift())
    mu = g["deliv_pct"].transform(lambda x: x.rolling(20, min_periods=15).mean().shift())
    sd = g["deliv_pct"].transform(lambda x: x.rolling(20, min_periods=15).std().shift())
    b["z"] = (b.deliv_pct - mu) / sd
    b["day_ret"] = b.ret_1d
    px = b[["symbol", "date", "open_adj", "close_adj"]].rename(columns={"open_adj": "open", "close_adj": "close"})
    f = fwd_returns(px)
    b = b.merge(f[["symbol", "date", "fwd_1d", "fwd_3d", "fwd_5d"]], on=["symbol", "date"])
    n50 = set(nifty50()["symbol"])
    out = []
    for uni, mask in [("Nifty 50", b.symbol.isin(n50)), ("liquid (median turnover > Rs10cr)", b.med_turn > 1000)]:
        x = b[mask & b.z.notna()]
        for lab, sel in [("spike & up-day", (x.z > 2) & (x.day_ret > 0)), ("spike & down-day", (x.z > 2) & (x.day_ret <= 0)),
                         ("no spike", x.z <= 2)]:
            y = x[sel]
            for h in (1, 3, 5):
                r = y[f"fwd_{h}d"] * 1e4
                out.append({"universe": uni, "bucket": lab, "h": h, "n": int(r.notna().sum()), "mean bps": r.mean(),
                            "median bps": r.median(), "hit %": 100 * (r > 0).mean(), "t": tstat(r)})
    tb = pd.DataFrame(out)
    base = tb[tb.bucket == "no spike"].set_index(["universe", "h"])["mean bps"]
    tb["excess vs no-spike bps"] = tb["mean bps"] - tb.set_index(["universe", "h"]).index.map(base).values
    piv = tb[tb.universe.str.startswith("liquid")].pivot(index="h", columns="bucket", values="excess vs no-spike bps")
    piv.plot.bar(rot=0, figsize=(7, 3.5), title="liquid universe: fwd return in excess of no-spike (bps)")
    img = savefig("delivery_spikes.png")
    L += ["Delivery z-score uses the *previous* 20 sessions (no look-ahead); entry is next open. "
          "t-stats ignore cross-sectional correlation on the same date, so they overstate significance.", "",
          md(tb, "{:.2f}", index=False), "", img, "",
          "Read: use the *excess* column (the negative open-to-close drift of 2b is in every bucket). A delivery spike "
          "on an up-day (accumulation) tends to be followed by better-than-baseline returns over 3-5 days; a spike on "
          "a down-day (distribution) by worse. Effects are tens of bps, i.e. a context feature for Track A, not an "
          "intraday trigger. Implemented as `deliv_accumulation` / `deliv_distribution` / `deliv_pct_z20`.", ""]
    return L


def options(ta: pd.DataFrame, daily: pd.DataFrame) -> list[str]:
    L = ["## 7. PCR and OI build-up quadrants", ""]
    bench = pipeline_cfg()["benchmark"]
    px = daily[daily.kind.isin(["stock"]) | (daily.symbol == bench)][["symbol", "date", "open", "close"]]
    f = fwd_returns(px)
    nf = f[f.symbol == bench].set_index("date")
    idx = ta.drop_duplicates("asof_date").set_index("asof_date")[["nifty_pcr_oi", "nifty_pcr_oi_chg_1d", "nifty_oi_buildup_code"]]
    x = idx.join(nf[["fwd_1d", "fwd_5d"]]).dropna(subset=["nifty_pcr_oi"])
    x["pcr_quintile"] = pd.qcut(x.nifty_pcr_oi, 5, labels=[f"Q{i}" for i in range(1, 6)])
    t1 = x.groupby("pcr_quintile", observed=True).agg(pcr_mean=("nifty_pcr_oi", "mean"), n=("fwd_1d", "size"),
                                                       fwd_1d_bps=("fwd_1d", lambda r: r.mean() * 1e4),
                                                       fwd_5d_bps=("fwd_5d", lambda r: r.mean() * 1e4))
    names = {1: "long build-up (P+ OI+)", 2: "short build-up (P- OI+)", 3: "short covering (P+ OI-)",
             4: "long unwinding (P- OI-)"}
    s = ta[["symbol", "asof_date", "oi_buildup_code", "fut_oi_pct_chg"]].merge(
        f[["symbol", "date", "fwd_1d", "fwd_5d"]], left_on=["symbol", "asof_date"], right_on=["symbol", "date"])
    s = s.dropna(subset=["oi_buildup_code"])
    s["quadrant"] = s.oi_buildup_code.map(names)
    t2 = s.groupby("quadrant").agg(n=("fwd_1d", "size"), fwd_1d_bps=("fwd_1d", lambda r: r.mean() * 1e4),
                                   fwd_5d_bps=("fwd_5d", lambda r: r.mean() * 1e4),
                                   t_1d=("fwd_1d", tstat))
    big = s[s.fut_oi_pct_chg.abs() > s.fut_oi_pct_chg.abs().quantile(0.8)]
    t3 = big.groupby("quadrant").agg(n=("fwd_1d", "size"), fwd_1d_bps=("fwd_1d", lambda r: r.mean() * 1e4),
                                     fwd_5d_bps=("fwd_5d", lambda r: r.mean() * 1e4))
    plt.figure(figsize=(8, 3))
    plt.plot(x.index, x.nifty_pcr_oi)
    plt.title("Nifty options PCR (OI, all expiries)")
    img = savefig("nifty_pcr.png")
    L += ["F&O UDiFF coverage: 2024-07-08 onward (about 2.4 years: small samples, treat as descriptive).", "",
          "Nifty PCR(OI) quintiles vs Nifty forward returns:", "", md(t1, "{:.2f}"), "", img, "",
          "Stock futures OI quadrants (price change x OI change, all stock futures) vs forward stock returns:", "",
          md(t2, "{:.2f}"), "", "Same, only the top-20% |OI change| days:", "", md(t3, "{:.2f}"), "",
          "Read: quadrants are mostly a *state description* (who is adding risk) rather than a stand-alone "
          "predictor; the model gets them as one-hot plus `fut_oi_pct_chg`, `pcr_oi_chg_*` and the OI-wall "
          "distances in ATR units.", ""]
    return L


def survivorship(daily: pd.DataFrame, bhav: pd.DataFrame) -> list[str]:
    st = daily[(daily.kind == "stock")]
    first = st.groupby("symbol").date.min().sort_values()
    late = first[first > "2015-06-30"]
    bsyms = bhav.groupby("symbol").date.max()
    gone = (bsyms < bsyms.max() - pd.Timedelta(days=30)).sum()
    return ["## 8. Survivorship bias - flagged", "",
            "* **The stock universe is today's Nifty 50.** Any backtest over 2015-2026 on these names is "
            "survivor-biased: stocks that were in the index and dropped out (or were removed after crashes) are absent, "
            "and stocks are included *before* they joined the index. Effects: inflated long-side returns and "
            "momentum, understated drawdowns.",
            f"* Short histories (first bar after mid-2015): " + ", ".join(f"{s} ({d.date()})" for s, d in late.items()) + ".",
            f"* Breadth (G2) uses **every** EQ/BE symbol in each day's bhavcopy ({bhav.symbol.nunique()} symbols, "
            f"{gone} of them stopped trading inside the window), so breadth itself is not survivor-biased.",
            "* Mitigation for the model: train Track A on the bhavcopy window only (Dec-2023+), add historical index "
            "membership (NSE publishes constituent change notices) before using pre-2023 history for training, and "
            "report results per year.", ""]


# ------------------------------------------------------------------ main
def main() -> None:
    q = json.loads((PATHS.processed / "quality.json").read_text())
    daily = pd.read_parquet(PATHS.processed / "daily_prices.parquet")
    cal = pd.read_parquet(PATHS.processed / "calendar.parquet")
    bhav = pd.read_parquet(PATHS.processed / "bhavcopy_eq",
                           columns=["symbol", "date", "series", "open_adj", "close_adj", "ret_1d", "deliv_pct", "turnover_lacs"])
    daily_nse_glob = daily  # global series start in the 1920s-80s; NSE stocks are cut at daily_history_start
    ta = pd.read_parquet(PATHS.features / "track_a_daily.parquet")
    b5 = pd.read_parquet(PATHS.processed / "intraday" / "interval=5m.parquet")
    b15 = pd.read_parquet(PATHS.processed / "intraday" / "interval=15m.parquet")
    b1h = pd.read_parquet(PATHS.processed / "intraday" / "interval=1h.parquet")

    L = ["# EDA summary (Phase 2)", "",
         f"Generated from `data/processed` and `data/features`. Universe: Nifty 50 stocks + indices + global series; "
         f"breadth over the full NSE EQ/BE list. All numbers are descriptive and in-sample.", ""]
    for name, fn in [("coverage", lambda: coverage(daily, cal, pd.DatetimeIndex(cal.date), q)),
                     ("seasonality", lambda: seasonality(b5, b15, b1h)),
                     ("overnight", lambda: overnight_intraday(bhav, daily)),
                     ("orb", lambda: orb(b5, daily)),
                     ("regimes", lambda: regimes(daily)),
                     ("lead_lag", lambda: lead_lag(ta, daily)),
                     ("delivery", lambda: delivery(bhav)),
                     ("options", lambda: options(ta, daily)),
                     ("survivorship", lambda: survivorship(daily, bhav))]:
        log.info("section %s", name)
        L += fn()
    out = PATHS.reports / "eda_summary.md"
    out.write_text("\n".join(L), encoding="utf-8")
    log.info("wrote %s", out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    main()
