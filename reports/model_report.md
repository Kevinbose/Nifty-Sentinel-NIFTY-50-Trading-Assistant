# Model report (Phases 5-9: strategies, labels, costs, backtest, meta-model)

Run `20261207-222725` | config sha256 `0e8b9ee8b922f3a7...` | bundle `models/20261207-222725` | 1163s

## 1. Data and protocol

* Events (primary signals that could be entered): **110,068** over 743 sessions; 87 candidate features (pruned inside each fold).
* Dev 2023-12-07 -> 2026-05-05 (595 days); locked holdout 2026-05-06 -> 2026-12-07 (148 days), scored once.
* Walk-forward OOF period 2023-12-29 -> 2026-05-05 (580 days); fold sizes (train events, test events): [(2089, 17056), (19145, 17298), (36443, 17371), (53814, 17316), (71130, 17243)].
* Entry = next bar open; barriers: stop = structural (capped 0.1-0.75 ATR), target = 1.5R, vertical 15:10 IST; same-bar tie = stop. Label y = 1 iff net return after Zerodha charges + 3.0 bps/leg slippage (+0.05 x bar range) on Rs 100,000 > 0.
* Mean label uniqueness (AFML 4.4): 0.014. Exit mix: vertical 44%, sl 35%, tp 21%


Primary signals (every one taken, before any portfolio constraint):

| strategy_id   | side   |     n |   label_rate |   mean_net_bps |
|:--------------|:-------|------:|-------------:|---------------:|
| lvl_bo        | short  |  7116 |        0.414 |        -15.475 |
| lvl_bo        | long   |  8247 |        0.393 |        -17.444 |
| orb15         | short  | 16343 |        0.422 |        -14.923 |
| orb15         | long   | 14744 |        0.404 |        -15.522 |
| orb30         | short  | 13385 |        0.421 |        -15.94  |
| orb30         | long   | 11990 |        0.41  |        -13.922 |
| vwap_pb       | short  | 18860 |        0.404 |        -15     |
| vwap_pb       | long   | 19383 |        0.383 |        -16.223 |


## 2. Model ladder (identical purged walk-forward folds, out-of-fold)

AUC / log-loss / Brier on raw model probabilities; `exp_net_bps/trade` = mean net return of the signals the policy takes (label level, no portfolio limits); backtest columns = portfolio simulation with capital, leverage 1.0x, max 5 positions, sector cap, daily loss halt.


| level                  | auc    | logloss   | brier   |   signals_taken |   exp_net_bps/trade |   bt_trades |   net_pnl_rs |   costs_rs |   total_ret |   sharpe |   max_dd |   profit_factor |
|:-----------------------|:-------|:----------|:--------|----------------:|--------------------:|------------:|-------------:|-----------:|------------:|---------:|---------:|----------------:|
| L0 all signals         | n/a    | n/a       | n/a     |           86284 |            -15.5207 |        3930 |      -176264 |     182509 |     -0.8813 |  -6.272  |  -0.8813 |          0.5968 |
| L1 logistic            | 0.5141 | 0.6825    | 0.2445  |           26063 |            -14.795  |        2911 |      -139964 |     158738 |     -0.6998 |  -6.9281 |  -0.7019 |          0.5664 |
| L2 LightGBM pooled     | 0.5135 | 0.6746    | 0.2408  |            4779 |            -14.7903 |        1956 |      -122344 |     131978 |     -0.6117 |  -6.5516 |  -0.6148 |          0.5177 |
| L3 LightGBM per-family | 0.5124 | 0.6752    | 0.2411  |           28810 |            -13.6901 |        4602 |      -176958 |     194787 |     -0.8848 | -10.8604 |  -0.8848 |          0.5444 |


Production model chosen by OOF log-loss on dev only: **lgbm_pooled**. Best LightGBM params: `{'max_depth': 3, 'num_leaves': 23, 'min_child_samples': 250, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'colsample_bytree': 0.7, 'subsample': 0.7, 'learning_rate': 0.03}`


LightGBM random search (each row is one logged trial):

|   i |   max_depth |   num_leaves |   min_child_samples |   reg_alpha |   reg_lambda |   colsample_bytree |   subsample |   learning_rate |    auc |   logloss |   n_taken |   exp_net_taken |   sharpe |
|----:|------------:|-------------:|--------------------:|------------:|-------------:|-------------------:|------------:|----------------:|-------:|----------:|----------:|----------------:|---------:|
|   0 |           3 |           23 |                 100 |         1   |            5 |               0.7  |         0.6 |            0.03 | 0.5113 |    0.6747 |     32370 |         -0.0015 |  -7.6468 |
|   1 |           3 |            7 |                 100 |         5   |           20 |               0.7  |         0.8 |            0.03 | 0.5103 |    0.6766 |     46412 |         -0.0014 |  -6.4232 |
|   2 |           4 |            7 |                 250 |         1   |            5 |               0.55 |         0.6 |            0.03 | 0.5116 |    0.6749 |     13394 |         -0.0011 |  -5.8632 |
|   3 |           5 |           15 |                 100 |         5   |            5 |               0.55 |         0.7 |            0.01 | 0.515  |    0.6747 |     11225 |         -0.0016 |  -5.8964 |
|   4 |           3 |           15 |                 250 |         0.1 |           20 |               0.7  |         0.6 |            0.02 | 0.5102 |    0.6747 |     53381 |         -0.0014 |  -7.6887 |
|   5 |           3 |           23 |                 250 |         1   |            1 |               0.7  |         0.7 |            0.03 | 0.5135 |    0.6746 |      4779 |         -0.0015 |  -6.5516 |
|   6 |           5 |           23 |                 250 |         0.1 |            5 |               0.55 |         0.7 |            0.01 | 0.5169 |    0.6746 |     21177 |         -0.0014 |  -5.6696 |
|   7 |           4 |            7 |                 250 |         5   |           20 |               0.7  |         0.7 |            0.03 | 0.5121 |    0.6748 |     28735 |         -0.0016 |  -7.9843 |


## 3. Best pooled LightGBM policy - OOF backtest detail

| metric                    |        value |
|:--------------------------|-------------:|
| days                      |     580      |
| trades                    |    1956      |
| total_return              |      -0.6117 |
| cagr                      |      -0.337  |
| sharpe                    |      -6.5516 |
| sortino                   |      -4.8606 |
| calmar                    |      -0.5482 |
| max_dd                    |      -0.6148 |
| max_dd_days               |     580      |
| net_pnl                   | -122344      |
| gross_pnl                 |    9634.28   |
| costs                     |  131978      |
| cost_drag_of_gross_wins   |       0.708  |
| win_rate                  |       0.4039 |
| avg_win                   |     166.216  |
| avg_loss                  |    -217.543  |
| profit_factor             |       0.5177 |
| expectancy_rs             |     -62.5481 |
| expectancy_r              |      -0.2982 |
| turnover_x_capital_per_yr |     300.364  |
| psr                       |       0      |


By side:

| side   |   trades |   win_rate |   net_pnl |   gross_pnl |   costs |   expectancy_rs |   expectancy_r |
|:-------|---------:|-----------:|----------:|------------:|--------:|----------------:|---------------:|
| long   |      999 |       0.39 |  -65593.6 |     2909.25 | 68502.8 |          -65.66 |          -0.33 |
| short  |      957 |       0.41 |  -56750.5 |     6725.02 | 63475.5 |          -59.3  |          -0.26 |


By strategy_id:

| strategy_id   |   trades |   win_rate |   net_pnl |   gross_pnl |    costs |   expectancy_rs |   expectancy_r |
|:--------------|---------:|-----------:|----------:|------------:|---------:|----------------:|---------------:|
| lvl_bo        |      257 |       0.41 | -25726.4  |      761.7  | 26488.1  |         -100.1  |          -0.54 |
| orb15         |      657 |       0.42 | -33324.6  |    -1208.8  | 32115.8  |          -50.72 |          -0.19 |
| orb30         |       91 |       0.41 |  -2984.23 |     -462.22 |  2522.01 |          -32.79 |          -0.12 |
| vwap_pb       |      951 |       0.39 | -60308.9  |    10543.6  | 70852.4  |          -63.42 |          -0.32 |


By year:

|   year |   trades |   win_rate |   net_pnl |   gross_pnl |     costs |   expectancy_rs |   expectancy_r |
|-------:|---------:|-----------:|----------:|------------:|----------:|----------------:|---------------:|
|   2023 |        7 |       0.14 |  -1418.68 |     -815.39 |    603.29 |         -202.67 |          -0.82 |
|   2024 |     1340 |       0.4  | -96250.1  |    10010.3  | 106260    |          -71.83 |          -0.32 |
|   2025 |      426 |       0.44 | -16735.4  |     2663.89 |  19399.3  |          -39.29 |          -0.23 |
|   2026 |      183 |       0.39 |  -7939.85 |    -2224.48 |   5715.37 |          -43.39 |          -0.27 |


By vix_regime:

| vix_regime   |   trades |   win_rate |   net_pnl |   gross_pnl |   costs |   expectancy_rs |   expectancy_r |
|:-------------|---------:|-----------:|----------:|------------:|--------:|----------------:|---------------:|
| low          |      370 |       0.45 |  -13240.7 |     6769.84 | 20010.5 |          -35.79 |          -0.21 |
| mid          |      480 |       0.4  |  -31733.2 |     1180.98 | 32914.2 |          -66.11 |          -0.35 |
| high         |     1045 |       0.39 |  -73437   |     1296.52 | 74733.5 |          -70.27 |          -0.31 |


Long vs short: 2419 long signals taken (mean net -13.6 bps), 2360 short (mean net -16.0 bps). Thresholds per fold (inner-slice optimised):

|   fold |   long |   short |
|-------:|-------:|--------:|
|      0 |   0.4  |    0.38 |
|      1 |   0.42 |    0.42 |
|      2 |   0.47 |    0.43 |
|      3 |   0.43 |    0.47 |
|      4 |   0.39 |    0.39 |


Signals the portfolio could not take: symbol_open 797, max_positions 1472, no_capital 386, sector_cap 108, max_trades_day 44, bad_bars 15, entry_bar_range 1


## 4. Slippage stress (OOF period)

| slippage   | policy         |   trades |   net_pnl |   costs |   sharpe |   max_dd |
|:-----------|:---------------|---------:|----------:|--------:|---------:|---------:|
| 1x         | L0 all signals |     3930 |   -176264 |  182509 |    -6.27 |    -0.88 |
| 1x         | L2 LightGBM    |     1956 |   -122344 |  131978 |    -6.55 |    -0.61 |
| 2x         | L0 all signals |     3907 |   -191044 |  207881 |    -8.96 |    -0.96 |
| 2x         | L2 LightGBM    |     1941 |   -152389 |  159271 |    -9.4  |    -0.76 |
| 3x         | L0 all signals |     3746 |   -196980 |  206798 |   -11.99 |    -0.98 |
| 3x         | L2 LightGBM    |     1946 |   -171387 |  174901 |   -11.41 |    -0.86 |


## 5. Calibration (fitted on each fold's inner slice, scored on the outer test fold)

| method   |    auc |   logloss |   brier |    ece |
|:---------|-------:|----------:|--------:|-------:|
| raw      | 0.5135 |    0.6746 |  0.2408 | 0.0034 |
| sigmoid  | 0.5045 |    0.6772 |  0.242  | 0.0226 |
| isotonic | 0.5108 |    0.6811 |  0.2415 | 0.0176 |

Reliability of the production calibrator (OOF):

| bin     |     n |   mean_p |   hit_rate |
|:--------|------:|---------:|-----------:|
| 0.2-0.3 |     6 |    0.295 |      0.333 |
| 0.3-0.4 | 54417 |    0.369 |      0.402 |
| 0.4-0.5 | 31834 |    0.416 |      0.41  |
| 0.5-0.6 |    27 |    0.51  |      0.593 |


## 6. Bet sizing (same OOF probabilities and thresholds)

| mode    |   trades |   net_pnl |   total_return |   sharpe |   max_dd |
|:--------|---------:|----------:|---------------:|---------:|---------:|
| binary  |     1359 |   -145477 |         -0.727 |   -4.763 |   -0.728 |
| sigmoid |     1956 |   -122344 |         -0.612 |   -6.552 |   -0.615 |
| kelly   |     1964 |   -119834 |         -0.599 |   -6.554 |   -0.602 |


## 7. Feature-group ablation (cumulative, best params)

| groups                                                                                    |   n_features |    auc |   logloss |   n_taken |   exp_net_taken_bps |   net_pnl |   sharpe |
|:------------------------------------------------------------------------------------------|-------------:|-------:|----------:|----------:|--------------------:|----------:|---------:|
| G6_intraday + G1_daily                                                                    |           34 | 0.5162 |    0.6748 |      8475 |            -14.0936 |   -107206 |  -5.3624 |
| G6_intraday + G1_daily + G2_breadth_delivery                                              |           37 | 0.5151 |    0.6749 |     33700 |            -16.0849 |   -121138 |  -6.0576 |
| G6_intraday + G1_daily + G2_breadth_delivery + G3_fno                                     |           40 | 0.5142 |    0.675  |     33905 |            -16.0908 |   -129628 |  -6.6655 |
| G6_intraday + G1_daily + G2_breadth_delivery + G3_fno + G4_global                         |           46 | 0.5074 |    0.6749 |     39514 |            -15.3176 |   -141720 |  -7.0558 |
| G6_intraday + G1_daily + G2_breadth_delivery + G3_fno + G4_global + G5_hourly             |           53 | 0.5056 |    0.6749 |     42254 |            -16.4027 |   -161915 |  -9.1237 |
| G6_intraday + G1_daily + G2_breadth_delivery + G3_fno + G4_global + G5_hourly + G7_levels |           87 | 0.5135 |    0.6746 |      4779 |            -14.7903 |   -122344 |  -6.5516 |


Symbol-ID test: without symbol log-loss 0.6746 / net P&L -122,344; with symbol log-loss 0.6746 / net P&L -125,933. A gain only with the symbol ID means stock memorisation. Symbols with >= 200 dev events (the rest share one 'rare' level): 50.


## 8. Feature importance (out-of-fold)

Clustered MDA (permute each correlated cluster jointly on the test fold; > 0 = useful):

| cluster                      |   logloss_increase |
|:-----------------------------|-------------------:|
| ctx_SP500_ret                |            0.00014 |
| i_d_cam_l3_atr (+6)          |            8e-05   |
| ctx_BRENT_ret                |            8e-05   |
| gap_from_prev_close_atr (+3) |            6e-05   |
| ctx_atr_pct (+1)             |            6e-05   |
| ctx_dist_ema50 (+5)          |            5e-05   |
| orb30_rel_volume (+1)        |            4e-05   |
| i_d_cam_h3_atr (+4)          |            4e-05   |
| ctx_nifty_pcr_oi             |            3e-05   |
| ev_orb_width_atr (+2)        |            3e-05   |
| i_d_fib20_236_atr (+3)       |            2e-05   |
| minutes_since_open           |            1e-05   |
| ctx_vix_pct_252              |            1e-05   |
| ctx_breadth_pct_above_sma50  |            1e-05   |
| h_tod_volume_z               |            1e-05   |


TreeSHAP mean |contribution| (log-odds):

| feature                     |   mean_abs_shap |
|:----------------------------|----------------:|
| ctx_SP500_ret               |          0.02   |
| ctx_USDINR_ret              |          0.009  |
| ctx_breadth_pct_above_sma50 |          0.0065 |
| i_d_cam_l3_atr              |          0.0062 |
| ctx_nifty_pcr_oi            |          0.0058 |
| sector_id                   |          0.0054 |
| ctx_us_overnight_mean       |          0.0052 |
| ctx_BRENT_ret               |          0.0051 |
| i_d_prev_low_atr            |          0.0044 |
| ctx_vix_pct_252             |          0.0039 |
| ctx_vix                     |          0.0039 |
| i_d_5d_high_atr             |          0.0036 |
| ctx_atr_pct                 |          0.0035 |
| ctx_breadth_mcclellan       |          0.0034 |
| orb15_rel_volume            |          0.0028 |


Collinearity pruning on the production fit dropped 18 features (|rho| > 0.9), e.g. i_d_prev_close_atr->gap_from_prev_close_atr, i_d_r1_atr->i_d_cam_h3_atr, ctx_us_overnight_mean->ctx_SP500_ret, i_d_pivot_atr->i_d_cpr_tc_atr, ctx_vol_yz_20->ctx_atr_pct, i_d_2d_high_atr->i_d_prev_high_atr, i_d_r2_atr->i_d_prev_high_atr, orb30_dist_high_atr->orb15_dist_high_atr.


## 9. Robustness: CPCV, PSR, DSR, PBO

CPCV(6, 2) -> 5 full OOS paths. Path Sharpe mean -3.87, min -7.46, max -2.02 (take-all baseline -6.34).

|   path |   sharpe |   total_return |   trades |   L0_sharpe |
|-------:|---------:|---------------:|---------:|------------:|
|      0 |   -2.022 |         -0.145 |      597 |      -6.341 |
|      1 |   -7.46  |         -0.704 |     2942 |      -6.341 |
|      2 |   -3.292 |         -0.311 |      947 |      -6.341 |
|      3 |   -3.134 |         -0.273 |      847 |      -6.341 |
|      4 |   -3.435 |         -0.356 |     1715 |      -6.341 |


* Cumulative trials in `reports/experiment_registry.jsonl`: **53**; expected max daily SR under the null SR* = 0.3376.
* PSR (P[SR > 0]) of the best OOF policy: 0.000; **DSR** (P[SR > SR*]): 0.000.
* PBO across the LightGBM search (CSCV, 70 combinations): 0.586 (> 0.5 = the in-sample winner is usually below median out of sample).


## 10. Locked holdout (scored once with the production bundle)

| level                    | auc    | logloss   | brier   |   signals_taken |   exp_net_bps/trade |   bt_trades |   net_pnl_rs |   costs_rs |   total_ret |   sharpe |   max_dd |   profit_factor |
|:-------------------------|:-------|:----------|:--------|----------------:|--------------------:|------------:|-------------:|-----------:|------------:|---------:|---------:|----------------:|
| L0 all signals           | n/a    | n/a       | n/a     |           21695 |            -15.3198 |         992 |    -73953.2  |   78167.7  |     -0.3698 |  -5.1488 |  -0.3868 |          0.6159 |
| production (lgbm_pooled) | 0.5165 | 0.6762    | 0.2416  |             209 |            -18.8708 |          71 |      1156.31 |    4252.91 |      0.0058 |   0.4307 |  -0.0149 |          1.1347 |


## 11. Reading this report

* The model only filters and sizes the four primary strategies; L0 is the honest benchmark.
* Trust order: holdout and CPCV path distribution > walk-forward OOF > anything in-sample.
* A positive OOF/holdout result is a candidate for paper trading, not for capital: the DSR must stay high as trials accumulate, and the 3-year run must agree.
