# Nifty swing rules study (1-10 day holds)

Daily Nifty 2008-01-01 → 2026-12-04. Dev before 2023-02-24, holdout from 2023-02-24 (opened only for rules that pass on dev).

Costs: 1 lot Nifty futures (Zerodha charges at the entry price + 0.75 pt slippage per leg); stop 1.5 x ATR14; rollover cost ignored. `net_pct` = net return per trade on the contract value, in %.

Pass on dev = >= 100 trades, positive at 2x slippage, t > 2 and better than the 'every day' baseline for that side. 18 trials, so ~2.4 is the t a pure-luck best row would reach; treat t between 2 and that with caution.

## Dev

| rule              |   hold_days |   n |   win_% |   breakeven_% |   edge_pp |   net_pct |   net_pts |   t_stat |   net_pct_2x |   rs_per_lot |   pos_years_% |   stops_% |   baseline_net_pct | beats_baseline   | pass   |
|:------------------|------------:|----:|--------:|--------------:|----------:|----------:|----------:|---------:|-------------:|-------------:|--------------:|----------:|-------------------:|:-----------------|:-------|
| pullback_long     |           3 | 188 |   49.47 |         50.18 |     -0.72 |     -0.02 |     -8.08 |    -0.16 |        -0.04 |      -525.36 |         43.75 |     27.66 |              -0.10 | True             | False  |
| rally_short       |           3 | 104 |   44.23 |         48.27 |     -4.04 |     -0.15 |     -9.47 |    -0.61 |        -0.17 |      -615.49 |         31.25 |     16.35 |              -0.06 | False            | False  |
| breakout20_long   |           3 | 244 |   45.90 |         56.64 |    -10.74 |     -0.24 |    -17.21 |    -2.48 |        -0.26 |     -1118.70 |         20.00 |     17.21 |              -0.10 | False            | False  |
| breakdown20_short |           3 | 136 |   44.12 |         51.21 |     -7.09 |     -0.28 |    -28.42 |    -1.19 |        -0.30 |     -1847.14 |         18.75 |     26.47 |              -0.06 | False            | False  |
| nr7_long          |           3 | 178 |   46.63 |         55.04 |     -8.41 |     -0.21 |    -15.91 |    -1.75 |        -0.23 |     -1034.41 |         25.00 |     24.16 |              -0.10 | False            | False  |
| nr7_short         |           3 |  86 |   46.51 |         49.32 |     -2.81 |     -0.11 |    -11.11 |    -0.37 |        -0.13 |      -722.37 |         43.75 |      6.98 |              -0.06 | False            | False  |
| pullback_long     |           5 | 147 |   47.62 |         46.38 |      1.24 |      0.05 |     -2.55 |     0.25 |         0.03 |      -165.95 |         53.33 |     38.10 |              -0.07 | True             | False  |
| rally_short       |           5 |  79 |   37.97 |         44.63 |     -6.65 |     -0.31 |    -19.85 |    -0.93 |        -0.34 |     -1290.33 |         26.67 |     22.78 |              -0.12 | False            | False  |
| breakout20_long   |           5 | 197 |   44.67 |         51.42 |     -6.75 |     -0.20 |     -8.31 |    -1.49 |        -0.22 |      -540.11 |         33.33 |     27.92 |              -0.07 | False            | False  |
| breakdown20_short |           5 | 112 |   42.86 |         51.13 |     -8.27 |     -0.40 |    -23.46 |    -1.20 |        -0.42 |     -1524.76 |         25.00 |     34.82 |              -0.12 | False            | False  |
| nr7_long          |           5 | 167 |   47.31 |         49.37 |     -2.06 |     -0.07 |     -9.30 |    -0.41 |        -0.09 |      -604.33 |         31.25 |     35.93 |              -0.07 | True             | False  |
| nr7_short         |           5 |  80 |   51.25 |         45.48 |      5.77 |      0.27 |     15.97 |     0.80 |         0.25 |      1037.88 |         50.00 |     18.75 |              -0.12 | True             | False  |
| pullback_long     |          10 | 126 |   39.68 |         36.36 |      3.33 |      0.17 |     12.11 |     0.64 |         0.15 |       786.95 |         46.67 |     52.38 |               0.05 | True             | False  |
| rally_short       |          10 |  57 |   35.09 |         44.80 |     -9.71 |     -0.60 |    -40.02 |    -1.21 |        -0.63 |     -2601.00 |         26.67 |     49.12 |              -0.22 | False            | False  |
| breakout20_long   |          10 | 140 |   46.43 |         40.42 |      6.01 |      0.28 |     22.21 |     1.04 |         0.26 |      1443.68 |         66.67 |     40.71 |               0.05 | True             | False  |
| breakdown20_short |          10 |  91 |   32.97 |         42.23 |     -9.27 |     -0.61 |    -33.78 |    -1.41 |        -0.63 |     -2195.98 |         18.75 |     58.24 |              -0.22 | False            | False  |
| nr7_long          |          10 | 147 |   38.10 |         37.15 |      0.94 |      0.05 |     -1.20 |     0.18 |         0.03 |       -78.13 |         50.00 |     49.66 |               0.05 | False            | False  |
| nr7_short         |          10 |  68 |   47.06 |         41.63 |      5.43 |      0.43 |      8.65 |     0.67 |         0.40 |       562.42 |         43.75 |     45.59 |              -0.22 | True             | False  |

## Holdout

Not opened: no rule passed on dev.
