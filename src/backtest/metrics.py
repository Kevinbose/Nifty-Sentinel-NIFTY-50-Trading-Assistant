"""Performance and statistical-robustness metrics (Phase 7).

Daily metrics use every trading day of the evaluated period (no-trade days = 0 return).
PSR / DSR follow Bailey & Lopez de Prado (2012, 2014); PBO is CSCV (Bailey et al. 2017).
All Sharpe ratios inside PSR/DSR are per-period (daily), annualised only for display.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

ANN = 252
EULER = 0.5772156649015329


# ------------------------------------------------------------------ daily-return metrics
def sharpe(r: pd.Series | np.ndarray, ann: bool = True) -> float:
    r = np.asarray(r, dtype=float)
    if len(r) < 2 or np.std(r, ddof=1) == 0:
        return 0.0
    s = np.mean(r) / np.std(r, ddof=1)
    return float(s * np.sqrt(ANN)) if ann else float(s)


def sortino(r) -> float:
    r = np.asarray(r, dtype=float)
    dn = r[r < 0]
    dd = np.sqrt(np.mean(np.square(dn))) if len(dn) else 0.0
    return float(np.mean(r) / dd * np.sqrt(ANN)) if dd > 0 else 0.0


def drawdown(r) -> tuple[float, int]:
    eq = np.cumprod(1 + np.asarray(r, dtype=float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    dd = eq / peak - 1
    longest, cur = 0, 0
    for x in dd:
        cur = cur + 1 if x < 0 else 0
        longest = max(longest, cur)
    return float(dd.min()) if len(dd) else 0.0, int(longest)


def psr(r, sr_benchmark: float = 0.0) -> float:
    """P[true per-period SR > sr_benchmark] given skew/kurtosis of the sample."""
    r = np.asarray(r, dtype=float)
    n = len(r)
    if n < 3 or np.std(r, ddof=1) == 0:
        return float("nan")
    sr = np.mean(r) / np.std(r, ddof=1)
    g3, g4 = stats.skew(r), stats.kurtosis(r, fisher=False)
    den = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return float(stats.norm.cdf((sr - sr_benchmark) * np.sqrt(n - 1) / den))


def expected_max_sr(trial_srs, n_trials: int) -> float:
    """SR* = E[max of N per-period SRs under the null] (False Strategy Theorem)."""
    if n_trials < 2:
        return 0.0
    v = np.var(np.asarray(trial_srs, dtype=float), ddof=1) if len(trial_srs) > 1 else 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(max(v, 0.0)) * ((1 - EULER) * z1 + EULER * z2))


def dsr(r, trial_srs, n_trials: int) -> float:
    """Old form: hurdle from the spread of the trials' Sharpe ratios (pooled). Kept for reports."""
    return psr(r, expected_max_sr(trial_srs, n_trials))


def expected_max_sr_null(n_trials: int, n_obs: int) -> float:
    """E[max of N per-period SR estimates] when every trial's true SR is 0: each estimate has noise
    sd 1/sqrt(T-1) (Bailey & Lopez de Prado). Independent trials assumed -> cautious for correlated ones."""
    if n_trials < 2 or n_obs < 3:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * np.e))
    return float(((1 - EULER) * z1 + EULER * z2) / np.sqrt(n_obs - 1))


def dsr_null(r, n_trials: int) -> float:
    """Deflated Sharpe: P[true SR > what the best of n_trials zero-edge strategies would show by luck]."""
    r = np.asarray(r, dtype=float)
    return psr(r, expected_max_sr_null(n_trials, len(r)))


def pbo(returns: pd.DataFrame, n_blocks: int = 8) -> dict:
    """Probability of Backtest Overfitting by CSCV. returns: days x trials (same days)."""
    m = returns.dropna(how="all").fillna(0.0).to_numpy()
    t, n = m.shape
    if n < 2 or t < n_blocks * 2:
        return {"pbo": float("nan"), "n_combos": 0, "logits": []}
    blocks = np.array_split(np.arange(t), n_blocks)
    logits = []
    for is_ids in combinations(range(n_blocks), n_blocks // 2):
        is_rows = np.concatenate([blocks[i] for i in is_ids])
        oos_rows = np.concatenate([blocks[i] for i in range(n_blocks) if i not in is_ids])
        sr_is = _col_sr(m[is_rows])
        sr_oos = _col_sr(m[oos_rows])
        best = int(np.argmax(sr_is))
        rank = stats.rankdata(sr_oos)[best] / (n + 1)
        logits.append(np.log(rank / (1 - rank)))
    lg = np.array(logits)
    return {"pbo": float(np.mean(lg <= 0)), "n_combos": len(lg), "logits": lg.tolist()}


def _col_sr(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0, ddof=1)
    return np.where(sd > 0, x.mean(axis=0) / np.where(sd > 0, sd, 1), 0.0)


# ------------------------------------------------------------------ summary tables
def summarize(trades: pd.DataFrame, daily_ret: pd.Series, capital: float) -> dict:
    r = daily_ret.to_numpy(dtype=float)
    n_days = len(r)
    tot = float(np.prod(1 + r) - 1) if n_days else 0.0
    years = n_days / ANN if n_days else np.nan
    cagr = (1 + tot) ** (1 / years) - 1 if n_days and years > 0 and tot > -1 else np.nan
    mdd, mdd_len = drawdown(r)
    out = {"days": n_days, "trades": len(trades), "total_return": tot, "cagr": cagr,
           "sharpe": sharpe(r), "sortino": sortino(r), "max_dd": mdd, "max_dd_days": mdd_len,
           "calmar": (cagr / abs(mdd)) if mdd < 0 and np.isfinite(cagr) else np.nan,
           "psr": psr(r)}
    if len(trades):
        net, gross = trades["net"], trades["gross"]
        wins, losses = net[net > 0], net[net <= 0]
        costs = trades["charges"] + trades["slippage"]
        out.update({
            "net_pnl": float(net.sum()), "gross_pnl": float(gross.sum()), "costs": float(costs.sum()),
            "win_rate": float((net > 0).mean()), "avg_win": float(wins.mean()) if len(wins) else 0.0,
            "avg_loss": float(losses.mean()) if len(losses) else 0.0,
            "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else np.inf,
            "expectancy_rs": float(net.mean()), "expectancy_r": float(trades["r_net"].mean()),
            "cost_drag_of_gross_wins": float(costs.sum() / gross[gross > 0].sum()) if (gross > 0).any() else np.nan,
            "turnover_x_capital_per_yr": float(2 * trades["notional"].sum() / capital / years) if years else np.nan,
        })
    return out


def breakdown(trades: pd.DataFrame, by: str) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    g = trades.groupby(by)
    return pd.DataFrame({
        "trades": g.size(), "win_rate": g["net"].apply(lambda x: (x > 0).mean()),
        "net_pnl": g["net"].sum(), "gross_pnl": g["gross"].sum(),
        "costs": g.apply(lambda x: (x["charges"] + x["slippage"]).sum(), include_groups=False),
        "expectancy_rs": g["net"].mean(), "expectancy_r": g["r_net"].mean(),
    })


def vix_regime(v: pd.Series, bins) -> pd.Series:
    return pd.cut(v, bins=bins, labels=["low", "mid", "high"][:len(bins) - 1], include_lowest=True)
