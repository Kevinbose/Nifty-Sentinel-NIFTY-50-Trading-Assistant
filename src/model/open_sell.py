"""Open-sell study (design fixed in reports/index_open_sell_plan.md before it was run).

    .venv/Scripts/python -m src.model.open_sell
        -> reports/index_open_sell_study.md (+ trial ledger entries)

One trade a day at the first decision bar (09:20, entry 09:25), held to the setup's stop/target or 15:10,
option SOLD (measured decay clock, VIX-elastic implied vol). Two ways to choose what to sell, each with the
9 bigger-move setups (18 trials):
  straddle   - sell the ATM call AND put (same strike), each leg with its own stop/target; no model
  model_side - the bar model's two out-of-fold scores pick one side (put if BUY score >= SELL score)
Reference (not a trial): a random side at the same bar.
No trade on expiry day (the option estimate is not made there).
Gates as every study + a real-price check on the holdout (NSE daily option open/last premiums)."""
from __future__ import annotations

import argparse
import logging
import time

import numpy as np
import pandas as pd

from ..backtest import metrics as M
from ..common.config import PATHS
from ..labels.bar_labels import label_bars, profiles_cfg
from ..labels.option_pricing import (OHLC_DIR, _spot_vix_open_close, atm_iv, atm_strike, bs_price, days_left,
                                     sell_prices)
from ..labels.profiles import FnoCosts
from ..strategy import model_cfg
from . import purged_cv as cv
from .bar_frequency import ledger_load, ledger_save, split_dev
from .bar_model import feature_list, fit_pair, load_track_m, score, walk_forward
from .gates import evaluate_gates

log = logging.getLogger("open_sell")
VARIANT = "open_sell"
WAYS = ("straddle", "model_side")
REPORT = PATHS.reports / "index_open_sell_study.md"
FIRST_BAR = "09:20"
SESSION_OPEN_MIN = 9 * 60 + 15


def study_cfg(cfg: dict | None = None) -> dict:
    cfg = cfg or model_cfg("index.yaml")
    return {**cfg, "instrument": {**cfg["instrument"], "option_dir": "sell", "option_time": "measured",
                                  "option_wing_pts": 0}}


def big_profiles(cfg: dict) -> list[str]:
    return [n for n, p in profiles_cfg(cfg).items() if "hold" in p]


def build(cfg: dict):
    """Bar dataset (as bar_model.build_dataset) keeping what the real-price check needs."""
    t0 = time.time()
    tm = load_track_m(cfg)
    feats = feature_list(tm, cfg)
    lab = label_bars(tm, cfg)
    keep = ("_net", "_net2", "_opt", "_reason", "_exit_px", "_exit_time", "_ok", "_fut")
    profs = big_profiles(cfg)
    cols = ["bar_start", "entry_price", "entry_time", "path_ok"] + [
        c for c in lab.columns if c.startswith(tuple(f"{p}_" for p in profs)) and c.endswith(keep)]
    ds = lab[cols].merge(tm[["bar_start", "date"] + feats], on="bar_start", how="left")
    ds = ds[ds["path_ok"]].sort_values("bar_start").reset_index(drop=True)
    vix_end = tm.set_index("bar_end")["nx_vix"]
    vix_end = vix_end[~vix_end.index.duplicated()]
    log.info("dataset %d bars, %d days (%.0fs)", len(ds), ds["date"].nunique(), time.time() - t0)
    return ds, feats, vix_end, tm.set_index("bar_start")["nx_vix"]


def first_rows(ds: pd.DataFrame, profs: list[str]) -> np.ndarray:
    """Index of the 09:20 bar on each day where every setup's option estimate exists for both sides."""
    t = pd.to_datetime(ds["bar_start"]).dt.strftime("%H:%M")
    ok = (t == FIRST_BAR).to_numpy()
    for p in profs:
        ok &= np.isfinite(ds[f"{p}_L_opt"].to_numpy(float)) & np.isfinite(ds[f"{p}_S_opt"].to_numpy(float))
    return np.flatnonzero(ok)


def trades(ds: pd.DataFrame, rows: np.ndarray, prof: str, way: str, side: np.ndarray | None = None) -> pd.DataFrame:
    """One row per day: net (Rs, 1 lot), net2 (2x slippage), legs, reason(s)."""
    r = ds.iloc[rows]
    L, S = (r[f"{prof}_L_opt"].to_numpy(float), r[f"{prof}_S_opt"].to_numpy(float))
    L2, S2 = r[f"{prof}_L_net2"].to_numpy(float), r[f"{prof}_S_net2"].to_numpy(float)
    if way == "straddle":
        net, net2 = L + S, L2 + S2
        reason = r[f"{prof}_L_reason"].astype(str).to_numpy() + "/" + r[f"{prof}_S_reason"].astype(str).to_numpy()
        sd = np.zeros(len(rows), int)
    else:
        sd = np.asarray(side, int)
        net, net2 = np.where(sd == 1, L, S), np.where(sd == 1, L2, S2)
        reason = np.where(sd == 1, r[f"{prof}_L_reason"], r[f"{prof}_S_reason"]).astype(str)
    return pd.DataFrame({"row": rows, "date": r["date"].to_numpy(), "side": sd, "net": net, "net2": net2,
                         "reason": reason, "y": (net > 0).astype(int)})


def stats(t: pd.DataFrame, n_days: int) -> dict:
    if not len(t):
        return {"trades": 0, "net_rs": np.nan, "net_rs_2x": np.nan, "win_%": np.nan, "per_day": 0.0}
    win, loss = t.loc[t.net > 0, "net"], -t.loc[t.net <= 0, "net"]
    mon = t.groupby(pd.to_datetime(t["date"]).dt.to_period("M"))["net"].sum()
    yr = t.groupby(pd.to_datetime(t["date"]).dt.year)["net"].mean()
    return {"trades": len(t), "per_day": len(t) / max(n_days, 1), "win_%": 100 * len(win) / len(t),
            "avg_win_rs": float(win.mean()) if len(win) else 0.0, "avg_loss_rs": float(loss.mean()) if len(loss) else 0.0,
            "net_rs": float(t["net"].mean()), "net_rs_2x": float(t["net2"].mean()), "total_rs": float(t["net"].sum()),
            "months_pos_%": 100 * float((mon > 0).mean()), "worst_rs": float(t["net"].min()),
            "worst_month_rs": float(mon.min()), "years_pos": f"{int((yr > 0).sum())}/{len(yr)}"}


def daily(t: pd.DataFrame, days) -> pd.Series:
    s = t.groupby("date")["net"].sum() if len(t) else pd.Series(dtype=float)
    return s.reindex(pd.DatetimeIndex(days), fill_value=0.0)


def model_side_from(oof: pd.DataFrame, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows of `rows` that have out-of-fold scores, and the side the scores pick."""
    have = np.intersect1d(rows, oof.index.to_numpy())
    o = oof.loc[have]
    return have, np.where(o["pL"].to_numpy() >= o["pS"].to_numpy(), 1, -1)


def block_paths(t: pd.DataFrame, days, n: int = 6) -> list[float]:
    """No-model rule: CPCV reduces to totals of consecutive blocks of test days."""
    d = daily(t, days)
    return [float(b.sum()) for b in np.array_split(d.to_numpy(), n)]


def cpcv_model_side(ds, X, prof, cfg, feats, rows) -> list[float]:
    from .bar_model import side_frame
    bm = cfg["bar_model"]
    ev = side_frame(ds, prof, 1)
    ev["exit_time"] = np.maximum(ev["exit_time"], side_frame(ds, prof, -1)["exit_time"])
    c = bm["cpcv"]
    splits, paths = cv.cpcv(ev, c["n_groups"], c["k_test"], bm["embargo_days"])
    gid = cv.group_of_day(ev, c["n_groups"])
    per = []
    for i, s in enumerate(splits):
        m = fit_pair(ds, X, prof, {**cfg, "bar_model": {**bm, "rates": []}}, feats, s.train)
        te = np.intersect1d(s.test, rows)
        sc = score(m, X.iloc[te], ds["date"].iloc[te])
        sd = np.where(sc["pL"].to_numpy() >= sc["pS"].to_numpy(), 1, -1)
        t = trades(ds, te, prof, "model_side", sd)
        g = gid[te]
        per.append({grp: float(t["net"].to_numpy()[g == grp].sum()) for grp in s.test_groups})
        log.info("  cpcv split %d/%d", i + 1, len(splits))
    return [sum(per[path[g]][g] for g in range(c["n_groups"])) for path in paths]


# ------------------------------------------------------------------ real-price check (holdout only)
def load_real(dates) -> pd.DataFrame:
    """NSE daily option files: per (date, strike, type, expiry) the opening and last-trade premium."""
    files = sorted(OHLC_DIR.glob("*.csv.gz"))
    want = {pd.Timestamp(d).strftime("%Y%m%d") for d in dates}
    parts = [pd.read_csv(f, usecols=["TradDt", "XpryDt", "StrkPric", "OptnTp", "OpnPric", "LastPric",
                                     "TtlNbOfTxsExctd"]) for f in files if any(w in f.name for w in want)]
    if not parts:                                      # file names without a date: read all, filter
        parts = [pd.read_csv(f, usecols=["TradDt", "XpryDt", "StrkPric", "OptnTp", "OpnPric", "LastPric",
                                         "TtlNbOfTxsExctd"]) for f in files]
    b = pd.concat(parts, ignore_index=True)
    b["date"] = pd.to_datetime(b["TradDt"]).dt.normalize()
    b = b[b["date"].isin(pd.DatetimeIndex(dates).normalize())]
    b["dte"] = (pd.to_datetime(b["XpryDt"]).dt.normalize() - b["date"]).dt.days
    b = b[(b["OpnPric"] > 0) & (b["LastPric"] > 0) & (b["TtlNbOfTxsExctd"] > 0)]
    b["cp"] = np.where(b["OptnTp"] == "CE", 1, -1)
    return b.sort_values("dte").drop_duplicates(["date", "StrkPric", "cp", "dte"])


def real_price_check(ds, t: pd.DataFrame, prof: str, cfg: dict, vix_end: pd.Series, vix_start: pd.Series) -> dict:
    """Re-price holdout trades with real premiums. Correction factor real/model at the open (09:15 state)
    and at the last trade (15:30 state) for the SAME contract, interpolated linearly in time; applied to
    the model's premium at our entry (09:25) and exit. Same charges and slippage."""
    costs = FnoCosts(cfg)
    q, mode = costs.lot, cfg["instrument"]["option_time"]
    legs = []
    for _, tr in t.iterrows():
        r = ds.loc[tr["row"]]
        sides = (1, -1) if tr["side"] == 0 else (int(tr["side"]),)
        for sd in sides:
            k = f"{prof}_{'L' if sd == 1 else 'S'}"
            m0 = (pd.Timestamp(r["entry_time"]).hour * 60 + pd.Timestamp(r["entry_time"]).minute) - SESSION_OPEN_MIN
            xt = pd.Timestamp(r[f"{k}_exit_time"])
            m1 = (xt.hour * 60 + xt.minute) - SESSION_OPEN_MIN
            legs.append({"date": pd.Timestamp(r["date"]).normalize(), "row": tr["row"], "side": sd, "cp": -sd,
                         "entry": r["entry_price"], "exit_px": r[f"{k}_exit_px"],
                         "v0": vix_start.get(r["bar_start"], np.nan), "v1": vix_end.get(r[f"{k}_exit_time"], np.nan),
                         "dte": r["k_dte"], "m0": m0, "m1": m1, "reason": r[f"{k}_reason"], "model_net": r[f"{k}_opt"]})
    lg = pd.DataFrame(legs)
    K, p0, p1, _, _ = sell_prices(lg["side"], lg["entry"], lg["exit_px"], lg["v0"], lg["v1"], lg["dte"],
                                  lg["m0"], lg["m1"], mode)
    lg["K"], lg["p0"], lg["p1"] = K, p0, p1
    ch = np.asarray(costs.opt.charges(lg["p1"] * q, lg["p0"] * q)["total"], float)
    lg["model_net_re"] = (lg["p0"] - lg["p1"]) * q - ch - 2 * costs.opt_slip * q
    sv = _spot_vix_open_close()
    lg = lg.join(sv, on="date")
    real = load_real(lg["date"].unique())
    lg = lg.merge(real[["date", "StrkPric", "cp", "dte", "OpnPric", "LastPric"]],
                  left_on=["date", "K", "cp", "dte"], right_on=["date", "StrkPric", "cp", "dte"], how="left")
    d = lg["dte"].to_numpy(float)
    mo = bs_price(lg["s_open"], lg["K"], days_left(d, 0.0, mode) / 365.0, atm_iv(lg["v_open"], d), lg["cp"])
    mc = bs_price(lg["s_close"], lg["K"], days_left(d, 375.0, mode) / 365.0, atm_iv(lg["v_close"], d), lg["cp"])
    r_open, r_close = lg["OpnPric"] / np.maximum(mo, 0.05), lg["LastPric"] / np.maximum(mc, 0.05)
    f = lambda m: r_open + (r_close - r_open) * (np.asarray(m, float) / 375.0)  # noqa: E731
    lg["rp0"], lg["rp1"] = lg["p0"] * f(lg["m0"]), lg["p1"] * f(lg["m1"])
    rch = np.asarray(costs.opt.charges(lg["rp1"] * q, lg["rp0"] * q)["total"], float)
    lg["real_net"] = (lg["rp0"] - lg["rp1"]) * q - rch - 2 * costs.opt_slip * q
    covered = lg.groupby("row")["real_net"].apply(lambda s: s.notna().all())
    per = lg.groupby("row")[["real_net", "model_net"]].sum(min_count=1)[covered]
    return {"legs": len(lg), "trades": int(covered.sum()), "coverage_%": 100 * float(covered.mean()),
            "model_recompute_max_err_rs": float(np.nanmax(np.abs(lg["model_net_re"] - lg["model_net"]))),
            "median_ratio_open": float(np.nanmedian(r_open)), "median_ratio_close": float(np.nanmedian(r_close)),
            "model_net_rs": float(per["model_net"].mean()) if len(per) else np.nan,
            "real_net_rs": float(per["real_net"].mean()) if len(per) else np.nan,
            "real_win_%": 100 * float((per["real_net"] > 0).mean()) if len(per) else np.nan}


# ------------------------------------------------------------------ study
def run(n_final: int = 3) -> dict:
    t0 = time.time()
    cfg = study_cfg()
    bm, g = cfg["bar_model"], cfg.get("gates") or {}
    ds, feats, vix_end, vix_start = build(cfg)
    ds["k_dte"] = ds["k_dte"] if "k_dte" in ds else np.nan
    cut, dev, hold = split_dev(ds, cfg)
    Xd, Xh = dev[feats].astype("float32"), hold[feats].astype("float32")
    profs = big_profiles(cfg)
    rows_d, rows_h = first_rows(dev, profs), first_rows(hold, profs)
    rng = np.random.default_rng(11)
    table, mat, oofs = [], {}, {}
    for prof in profs:
        oof = walk_forward(dev, Xd, prof, cfg, feats, bm["select_folds"])
        oofs[prof] = oof
        have, sd = model_side_from(oof, rows_d)
        days = np.sort(dev.loc[have, "date"].unique())
        for way in WAYS:
            t = trades(dev, have, prof, way, sd)
            st = stats(t, len(days))
            key = f"{VARIANT}|{prof}|{way}"
            mat[key] = daily(t, days)
            rnd = trades(dev, have, prof, "model_side", rng.choice([1, -1], size=len(have)))
            table.append({"profile": prof, "k": profiles_cfg(cfg)[prof]["k"], "rr": profiles_cfg(cfg)[prof]["rr"],
                          "way": way, **st, "rand_side_rs": float(rnd["net"].mean()),
                          "sharpe_d": M.sharpe(mat[key].to_numpy(), ann=False)})
            log.info("%s %s: trades %d win %.1f%% Rs/trade %.0f (2x %.0f) | random side %.0f", prof, way,
                     st["trades"], st["win_%"], st["net_rs"], st["net_rs_2x"], table[-1]["rand_side_rs"])
    table = pd.DataFrame(table)
    ledger = ledger_load()
    ledger.update({k: float(M.sharpe(v.to_numpy(), ann=False)) for k, v in mat.items()})
    ledger_save(ledger)
    trial_srs, n_trials = list(ledger.values()), len(ledger)
    pbo = M.pbo(pd.DataFrame(mat))["pbo"]
    log.info("trials so far %d, PBO across this study %.2f", n_trials, pbo)

    finals = []
    for _, c in table.sort_values("net_rs", ascending=False).head(n_final).iterrows():
        prof, way = c["profile"], c["way"]
        log.info("finalist %s %s: 5-fold + paths", prof, way)
        oof5 = walk_forward(dev, Xd, prof, cfg, feats, bm["n_folds"])
        have, sd = model_side_from(oof5, rows_d)
        days = np.sort(dev.loc[have, "date"].unique())
        t5 = trades(dev, have, prof, way, sd)
        st5 = stats(t5, len(days))
        d5 = daily(t5, days).to_numpy()
        if way == "straddle":
            paths, shs = block_paths(t5, days), None
        else:
            paths = cpcv_model_side(dev, Xd, prof, cfg, feats, rows_d)
            sh = walk_forward(dev, Xd, prof, cfg, feats, bm["select_folds"], shuffle_seed=7)
            hs_, ssd = model_side_from(sh, rows_d)
            shs = stats(trades(dev, hs_, prof, way, ssd), len(np.unique(dev.loc[hs_, "date"])))
        res = {"oof_trades": st5["trades"], "oof_net_2x": st5["net_rs_2x"], "dev_net": st5["net_rs"],
               "cpcv_pos_frac": float(np.mean(np.array(paths) > 0)), "dsr": M.dsr_null(d5, n_trials),
               "dsr_pooled": M.dsr(d5, trial_srs, n_trials), "sharpe_d": M.sharpe(d5, ann=False), "pbo": pbo,
               "holdout_trades": 0, "holdout_net": np.nan}
        checks = evaluate_gates(res, None, g)["model_checks"]
        finals.append({"profile": prof, "way": way, "stats": st5, "paths": paths, "res": res, "checks": checks,
                       "shuffled": shs, "trades": t5})
        log.info("  -> %s", {k: ("pass" if v else "FAIL") for k, v in checks.items()})

    winner, status = None, "NO_GO"
    passing = [f for f in finals if all(v for k, v in f["checks"].items() if k != "holdout")]
    if passing:
        w = max(passing, key=lambda f: f["stats"]["net_rs"])
        prof, way = w["profile"], w["way"]
        if way == "model_side":                                   # the holdout, opened once
            final = fit_pair(dev, Xd, prof, {**cfg, "bar_model": {**bm, "rates": []}}, feats, np.arange(len(dev)))
            sc = score(final, Xh.iloc[rows_h], hold["date"].iloc[rows_h])
            hsd = np.where(sc["pL"].to_numpy() >= sc["pS"].to_numpy(), 1, -1)
        else:
            final, hsd = None, None
        ht = trades(hold, rows_h, prof, way, hsd)
        hs = stats(ht, hold["date"].nunique())
        rc = real_price_check(hold, ht, prof, cfg, vix_end, vix_start)
        w["res"].update(holdout_trades=hs["trades"], holdout_net=hs["net_rs"])
        gate = evaluate_gates(w["res"], None, g)
        checks = {**gate["model_checks"], "real_prices": bool(np.isfinite(rc["real_net_rs"]) and rc["real_net_rs"] > 0
                                                              and rc["coverage_%"] >= 90)}
        status = "GO" if all(checks.values()) else "NO_GO"
        w["checks"] = checks
        winner = {**w, "final": final, "holdout": hs, "real": rc, "holdout_trades": ht}
        log.info("holdout: %s real %s -> %s", {k: hs.get(k) for k in ("trades", "win_%", "net_rs")}, rc, status)
    out = {"status": status, "cut": str(cut.date()), "n_trials": n_trials, "pbo": pbo, "table": table,
           "finals": finals, "winner": winner, "dev_days": int(dev["date"].nunique()), "secs": time.time() - t0,
           "run_id": pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y%m%d-%H%M%S")}
    write_report(out)
    return out


def _f(v, d=1):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (
        f"{v:,.{d}f}" if isinstance(v, (float, np.floating)) else str(v))


def write_report(out: dict) -> None:
    t = out["table"].sort_values("net_rs", ascending=False)
    cols = ["profile", "way", "trades", "win_%", "net_rs", "net_rs_2x", "months_pos_%", "years_pos", "worst_rs",
            "worst_month_rs", "rand_side_rs", "sharpe_d"]
    nice = {"profile": "Setup", "way": "What is sold", "trades": "Trades", "win_%": "Win %",
            "net_rs": "Rs/trade", "net_rs_2x": "Rs/trade 2x slip", "months_pos_%": "Months +ve %",
            "years_pos": "Years +ve", "worst_rs": "Worst trade Rs", "worst_month_rs": "Worst month Rs",
            "rand_side_rs": "Random side Rs/trade", "sharpe_d": "Daily Sharpe"}
    fmt = ("", "", ".0f", ".1f", ".0f", ".0f", ".0f", "", ".0f", ".0f", ".0f", ".3f")
    lines = [f"# Open-sell study — **{out['status']}**", "",
             f"Run `{out['run_id']}` · dev days before {out['cut']} ({out['dev_days']} days) · trials so far "
             f"(all count): {out['n_trials']} · PBO across these 18: {_f(out['pbo'], 2)} · {out['secs'] / 60:.0f} min",
             "", "Design fixed beforehand: `reports/index_open_sell_plan.md`. One trade a day at the 09:20 bar "
             "(entry 09:25), 1 lot, option SOLD, exit at the setup's stop/target or 15:10. `straddle` = sell the "
             "ATM call and put, a stop on each leg (no model); `model_side` = the model's scores pick put or call. "
             "Out-of-fold, 3-fold walk-forward.", "",
             t[cols].rename(columns=nice).to_markdown(index=False, floatfmt=fmt), "",
             "## Finalists (5-fold, paths, deflated Sharpe, PBO)", ""]
    for f in out["finals"]:
        st, r = f["stats"], f["res"]
        lines += [f"### `{f['profile']}` {f['way']}", "",
                  f"- Trades {st['trades']} · win {_f(st['win_%'])}% · Rs/trade {_f(st['net_rs'])} (2x slippage "
                  f"{_f(st['net_rs_2x'])}) · months positive {_f(st['months_pos_%'])}% · years positive "
                  f"{st['years_pos']} · worst trade Rs {_f(st['worst_rs'], 0)} · worst month Rs "
                  f"{_f(st['worst_month_rs'], 0)}",
                  f"- Path totals (Rs): {', '.join(f'{x:,.0f}' for x in f['paths'])} · daily Sharpe "
                  f"{_f(r['sharpe_d'], 3)} · deflated Sharpe {_f(r['dsr'], 3)} (luck hurdle, {out['n_trials']} "
                  f"trials; old pooled form {_f(r['dsr_pooled'], 3)}) · PBO {_f(r['pbo'], 2)}"]
        if f["shuffled"]:
            s = f["shuffled"]
            lines += [f"- Same model trained on shuffled outcomes: {s['trades']} trades, win {_f(s['win_%'])}%, "
                      f"Rs/trade {_f(s['net_rs'])}"]
        lines += ["- Gates: " + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in f["checks"].items()), ""]
    w = out["winner"]
    if w:
        h, rc = w["holdout"], w["real"]
        lines += ["## Holdout (opened once)", "",
                  f"`{w['profile']}` {w['way']}: trades {h['trades']} · win {_f(h['win_%'])}% · Rs/trade "
                  f"{_f(h['net_rs'])} (2x slippage {_f(h['net_rs_2x'])}) · months positive {_f(h['months_pos_%'])}% · "
                  f"worst trade Rs {_f(h['worst_rs'], 0)} · worst month Rs {_f(h['worst_month_rs'], 0)}", "",
                  f"Real NSE premiums: {rc['trades']} trades priced ({_f(rc['coverage_%'])}% coverage) · Rs/trade "
                  f"{_f(rc['real_net_rs'])} with real premiums vs {_f(rc['model_net_rs'])} model · win "
                  f"{_f(rc['real_win_%'])}% · real/model premium at the open {_f(rc['median_ratio_open'], 2)}, at the "
                  f"close {_f(rc['median_ratio_close'], 2)} (median) · model recompute error "
                  f"{_f(rc['model_recompute_max_err_rs'], 2)} Rs", "",
                  "Gates: " + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in w["checks"].items()), ""]
    else:
        lines += ["## Holdout", "", "Not opened: no finalist passed every other gate.", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    log.info("report -> %s", REPORT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run()


if __name__ == "__main__":
    main()
