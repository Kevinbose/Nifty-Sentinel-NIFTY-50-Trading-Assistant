# Nifty index model: decision point 2 — **NO_GO**

Payoff profile `p1`, 1 lot futures, Zerodha charges + slippage. Dev period ends 2024-10-01; walk-forward out-of-fold (OOF) results below cover the dev days after the first 500 training days. Multiple-testing set for the deflated Sharpe: 40 rule x profile combinations.

**What this means:** neither the model nor any plain rule clears the bar. Buy/sell alerts stay marked PAPER (for watching and learning, not for real money). Levels, morning kit, sharp-move alerts and reports still run.

Best plain rule (picked on the earliest training days only): `gap_go`. Holdout opened: no (other gates failed first).

| Check | Model | Best plain rule | Needs |
|---|---|---|---|
| OOF trades | 854 | 437 | 150 |
| Win % | 50.12 | 46.91 | – |
| Break-even win % | 57.60 | 59.42 | – |
| Net points / trade | -6.90 | -12.69 | > 0 |
| Net points / trade at 2x slippage | -8.40 | -14.19 | > 0 |
| Share of CPCV paths positive | 0.00 | 0.17 | 0.7 |
| Deflated Sharpe (prob.) | 0.00 | 0.00 | 0.95 |
| PBO | 0.00 | 0.50 | <= 0.3 |

| Gate | Model | Rule |
|---|---|---|
| enough_trades | pass | pass |
| positive_at_2x_slippage | FAIL | FAIL |
| cpcv_paths_positive | FAIL | FAIL |
| dsr | FAIL | FAIL |
| pbo | pass | FAIL |
| holdout | FAIL | FAIL |

## Model picks by rule (OOF)

| strategy_id   |   trades |   net_pts |   win_pct |   all_trades |   all_net_pts |
|:--------------|---------:|----------:|----------:|-------------:|--------------:|
| gap_fade      |    126.0 |      -2.9 |      56.3 |        545.0 |          -6.7 |
| gap_go        |    119.0 |     -11.4 |      49.6 |        437.0 |         -12.7 |
| lvl_bo        |      0.0 |       0.0 |       0.0 |        110.0 |         -19.7 |
| lvl_rej       |    157.0 |      -6.3 |      51.6 |       3297.0 |         -11.8 |
| open_drive    |      1.0 |    -128.3 |       0.0 |         46.0 |          -6.3 |
| orb15         |    243.0 |      -4.0 |      49.8 |       1717.0 |         -10.3 |
| orb30         |    208.0 |     -10.1 |      46.2 |       1537.0 |         -10.6 |
| vwap_pb       |      0.0 |       0.0 |       0.0 |        302.0 |         -10.7 |

## CPCV path totals (net points)

-6,049, -8,496, -10,250, -6,988, -4,323

## Final model (fit on all dev days), cut-off 0.54, break-even 0.62

Largest weights (standardised features; + favours a winning trade):

|                      |   weight |
|:---------------------|---------:|
| strategy_id=vwap_pb  |    0.274 |
| strategy_id=lvl_bo   |   -0.139 |
| strategy_id=orb15    |   -0.137 |
| strategy_id=lvl_rej  |   -0.115 |
| ctx_vix              |    0.111 |
| strategy_id=gap_fade |    0.107 |
| stop_dist_atr        |    0.096 |
| ctx_cpr_width_pct    |   -0.091 |
| ctx_dist_ema20       |   -0.088 |
| clv                  |   -0.083 |
| minutes_since_open   |   -0.075 |
| ret_since_open       |   -0.054 |
