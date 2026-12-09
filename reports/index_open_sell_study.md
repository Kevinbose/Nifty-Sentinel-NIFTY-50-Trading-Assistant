# Open-sell study — **GO**

Run `20261208-233623` · dev days before 2024-10-03 (2147 days) · trials so far (all count): 288 · PBO across these 18: 0.00 · 5 min

Design fixed beforehand: `reports/index_open_sell_plan.md`. One trade a day at the 09:20 bar (entry 09:25), 1 lot, option SOLD, exit at the setup's stop/target or 15:10. `straddle` = sell the ATM call and put, a stop on each leg (no model); `model_side` = the model's scores pick put or call. Out-of-fold, 3-fold walk-forward.

| Setup   | What is sold   |   Trades |   Win % |   Rs/trade |   Rs/trade 2x slip |   Months +ve % | Years +ve   |   Worst trade Rs |   Worst month Rs |   Random side Rs/trade |   Daily Sharpe |
|:--------|:---------------|---------:|--------:|-----------:|-------------------:|---------------:|:------------|-----------------:|-----------------:|-----------------------:|---------------:|
| k50r2   | straddle       |     1345 |    72.5 |        623 |                493 |             79 | 6/7         |           -15759 |            -9397 |                    414 |          0.336 |
| k50r15  | straddle       |     1345 |    71.4 |        555 |                425 |             82 | 6/7         |           -15759 |           -10300 |                    302 |          0.322 |
| k35r2   | straddle       |     1345 |    70.5 |        452 |                322 |             73 | 6/7         |           -10693 |            -8980 |                    283 |          0.231 |
| k50r1   | straddle       |     1345 |    57.0 |        438 |                308 |             77 | 6/7         |            -7044 |           -11579 |                    152 |          0.315 |
| k35r15  | straddle       |     1345 |    71.4 |        366 |                236 |             73 | 6/7         |           -10693 |           -14260 |                    118 |          0.213 |
| k35r2   | model_side     |     1345 |    51.7 |        365 |                300 |             78 | 7/7         |            -9365 |           -16579 |                    264 |          0.147 |
| k50r2   | model_side     |     1345 |    54.6 |        318 |                253 |             66 | 5/7         |           -11934 |           -47396 |                    367 |          0.110 |
| k50r15  | model_side     |     1345 |    54.8 |        300 |                235 |             62 | 5/7         |           -11934 |           -38332 |                    389 |          0.106 |
| k35r1   | model_side     |     1345 |    59.3 |        293 |                228 |             76 | 7/7         |            -9365 |           -29324 |                     54 |          0.141 |
| k35r1   | straddle       |     1345 |    51.4 |        262 |                132 |             72 | 6/7         |            -6767 |            -7319 |                    141 |          0.233 |
| k35r15  | model_side     |     1345 |    51.5 |        258 |                193 |             71 | 5/7         |            -9365 |           -22769 |                    126 |          0.110 |
| k50r1   | model_side     |     1345 |    56.0 |        232 |                167 |             61 | 5/7         |           -11934 |           -42891 |                    317 |          0.088 |
| k25r2   | straddle       |     1345 |    67.2 |        223 |                 93 |             61 | 6/7         |            -6997 |           -12422 |                    158 |          0.122 |
| k25r2   | model_side     |     1345 |    43.5 |        209 |                144 |             67 | 7/7         |            -7566 |           -25086 |                    178 |          0.101 |
| k25r15  | model_side     |     1345 |    47.7 |        185 |                120 |             66 | 7/7         |            -7566 |           -30144 |                     90 |          0.098 |
| k25r15  | straddle       |     1345 |    68.6 |        139 |                  9 |             59 | 4/7         |            -6997 |           -11957 |                    116 |          0.092 |
| k25r1   | model_side     |     1345 |    56.7 |        127 |                 62 |             66 | 6/7         |            -7566 |           -14660 |                     32 |          0.080 |
| k25r1   | straddle       |     1345 |    37.6 |         15 |               -115 |             44 | 4/7         |            -6588 |           -12980 |                     50 |          0.017 |

## Finalists (5-fold, paths, deflated Sharpe, PBO)

### `k50r2` straddle

- Trades 1345 · win 72.5% · Rs/trade 622.9 (2x slippage 492.9) · months positive 79.3% · years positive 6/7 · worst trade Rs -15,759 · worst month Rs -9,397
- Path totals (Rs): -18,944, 73,142, 248,791, 221,098, 167,529, 146,199 · daily Sharpe 0.336 · deflated Sharpe 1.000 (luck hurdle, 288 trials; old pooled form 0.916) · PBO 0.00
- Gates: enough_trades pass, positive_at_2x_slippage pass, cpcv_paths_positive pass, dsr pass, pbo pass, holdout pass, real_prices pass

### `k50r15` straddle

- Trades 1345 · win 71.4% · Rs/trade 554.8 (2x slippage 424.8) · months positive 81.7% · years positive 6/7 · worst trade Rs -15,759 · worst month Rs -10,300
- Path totals (Rs): -29,585, 62,337, 234,118, 201,826, 162,020, 115,460 · daily Sharpe 0.322 · deflated Sharpe 1.000 (luck hurdle, 288 trials; old pooled form 0.840) · PBO 0.00
- Gates: enough_trades pass, positive_at_2x_slippage pass, cpcv_paths_positive pass, dsr pass, pbo pass, holdout FAIL

### `k35r2` straddle

- Trades 1345 · win 70.5% · Rs/trade 452.4 (2x slippage 322.4) · months positive 73.2% · years positive 6/7 · worst trade Rs -10,693 · worst month Rs -8,980
- Path totals (Rs): -14,755, 69,970, 194,587, 144,407, 123,197, 91,124 · daily Sharpe 0.231 · deflated Sharpe 1.000 (luck hurdle, 288 trials; old pooled form 0.048) · PBO 0.00
- Gates: enough_trades pass, positive_at_2x_slippage pass, cpcv_paths_positive pass, dsr pass, pbo pass, holdout FAIL

## Holdout (opened once)

`k50r2` straddle: trades 422 · win 70.4% · Rs/trade 573.2 (2x slippage 443.2) · months positive 88.9% · worst trade Rs -12,080 · worst month Rs -22,917

Real NSE premiums: 422 trades priced (100.0% coverage) · Rs/trade 580.2 with real premiums vs 573.2 model · win 64.5% · real/model premium at the open 1.01, at the close 1.00 (median) · model recompute error 0.00 Rs

Gates: enough_trades pass, positive_at_2x_slippage pass, cpcv_paths_positive pass, dsr pass, pbo pass, holdout pass, real_prices pass
