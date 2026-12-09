# Frequency study — **NO_GO**

Run `20261208-225932` · variant `sell_v2` · dev days before 2024-10-03 (2147 days) · configurations tried so far (all count against the result): 216 · 24 min

**What this means:** no configuration makes money after costs on days it never saw at the required confidence. Cards stay PAPER.

**Question:** can the model give about 0.5 / 1 / 2 trades a day (one open trade at a time) that make money after costs, trading 1 lot of the ATM option on the signal's side, SOLD (put for BUY, call for SELL), no hedge? Option P&L is Black-Scholes repricing at entry and exit (implied volatility = fitted ratio x India VIX, measured time decay: 1.00 of a day per session, from NSE option open/last prices). The model scores chance of a win after costs (classification).

## Best configurations (dev days, 3-fold walk-forward, out-of-fold)

| Profile   |   Stop x ATR |   Target x stop |   Aimed /day |   Trades |   Got /day |   Win % |   Needs % |   Rs/trade (option) |   Rs/trade 2x slip |   Rs/trade (futures) |   Months +ve % |   Random win % |   Random Rs/trade |   Random Rs/trade (luckiest 5%) |
|:----------|-------------:|----------------:|-------------:|---------:|-----------:|--------:|----------:|--------------------:|-------------------:|---------------------:|---------------:|---------------:|------------------:|--------------------------------:|
| k50r2     |         0.5  |             2   |          1   |     1596 |       0.97 |    57.1 |      48.3 |               493.9 |              423.3 |                -63.9 |           74.4 |           52.9 |              41.9 |                           150.0 |
| k50r2     |         0.5  |             2   |          2   |     1699 |       1.03 |    56.6 |      48.8 |               440.4 |              369.5 |               -125.9 |           74.4 |           52.3 |             -13.6 |                           102.7 |
| k35r15    |         0.35 |             1.5 |          0.5 |      833 |       0.51 |    55.8 |      46.7 |               400.8 |              330.6 |               -113.9 |           66.7 |           50.4 |               9.9 |                           130.8 |
| k50r2     |         0.5  |             2   |          0.5 |      759 |       0.46 |    57.3 |      50.1 |               386.6 |              316.6 |               -175.2 |           62.5 |           52.5 |              -7.2 |                           132.1 |
| k35r2     |         0.35 |             2   |          2   |     1865 |       1.13 |    52.7 |      45.6 |               351.6 |              280.8 |               -190.0 |           73.2 |           49.8 |              10.7 |                            81.0 |
| k50r15    |         0.5  |             1.5 |          1   |     1595 |       0.97 |    55.9 |      49.4 |               347.7 |              277.3 |               -343.3 |           68.3 |           52.6 |               2.5 |                            84.9 |
| k50r15    |         0.5  |             1.5 |          2   |     1723 |       1.05 |    56.6 |      50.5 |               338.4 |              267.6 |               -273.5 |           69.5 |           52.6 |             -20.1 |                            66.3 |
| k35r15    |         0.35 |             1.5 |          1   |     1576 |       0.96 |    55.3 |      48.1 |               325.7 |              255.3 |               -223.9 |           72.0 |           49.9 |             -21.7 |                            42.6 |
| k35r1     |         0.35 |             1   |          1   |     1478 |       0.90 |    59.9 |      52.3 |               322.0 |              251.5 |               -183.5 |           72.0 |           52.1 |            -100.1 |                           -13.9 |
| k50r1     |         0.5  |             1   |          0.5 |      824 |       0.50 |    58.1 |      51.9 |               311.2 |              241.4 |               -316.8 |           60.5 |           54.4 |              -6.3 |                            89.8 |
| k50r1     |         0.5  |             1   |          1   |     1584 |       0.96 |    58.1 |      52.4 |               293.5 |              223.4 |               -321.6 |           65.9 |           54.2 |             -14.0 |                            56.9 |
| k35r2     |         0.35 |             2   |          1   |     1559 |       0.95 |    53.3 |      47.2 |               287.2 |              216.7 |               -302.9 |           72.0 |           50.1 |              22.1 |                           105.6 |
| k35r15    |         0.35 |             1.5 |          2   |     2004 |       1.22 |    53.7 |      47.9 |               278.6 |              208.1 |               -300.5 |           73.2 |           50.3 |              -9.6 |                            71.5 |
| k50r15    |         0.5  |             1.5 |          0.5 |      758 |       0.46 |    55.7 |      50.9 |               241.0 |              171.8 |               -404.1 |           63.0 |           53.0 |              -8.7 |                           111.4 |
| k50r1     |         0.5  |             1   |          2   |     1898 |       1.15 |    57.6 |      53.2 |               235.0 |              164.4 |               -432.4 |           70.7 |           53.3 |             -59.1 |                            46.5 |

![frequency frontier](../docs/images/frequency_frontier_sell_v2.png)

## Every configuration

| Profile   |   Stop x ATR |   Target x stop |   Aimed /day |   Trades |   Got /day |   Win % |   Needs % |   Rs/trade (option) |   Rs/trade 2x slip |   Rs/trade (futures) |   Months +ve % |   Random win % |   Random Rs/trade |   Random Rs/trade (luckiest 5%) |
|:----------|-------------:|----------------:|-------------:|---------:|-----------:|--------:|----------:|--------------------:|-------------------:|---------------------:|---------------:|---------------:|------------------:|--------------------------------:|
| k50r2     |         0.5  |             2   |          1   |     1596 |       0.97 |    57.1 |      48.3 |               493.9 |              423.3 |                -63.9 |           74.4 |           52.9 |              41.9 |                           150.0 |
| k50r2     |         0.5  |             2   |          2   |     1699 |       1.03 |    56.6 |      48.8 |               440.4 |              369.5 |               -125.9 |           74.4 |           52.3 |             -13.6 |                           102.7 |
| k35r15    |         0.35 |             1.5 |          0.5 |      833 |       0.51 |    55.8 |      46.7 |               400.8 |              330.6 |               -113.9 |           66.7 |           50.4 |               9.9 |                           130.8 |
| k50r2     |         0.5  |             2   |          0.5 |      759 |       0.46 |    57.3 |      50.1 |               386.6 |              316.6 |               -175.2 |           62.5 |           52.5 |              -7.2 |                           132.1 |
| k35r2     |         0.35 |             2   |          2   |     1865 |       1.13 |    52.7 |      45.6 |               351.6 |              280.8 |               -190.0 |           73.2 |           49.8 |              10.7 |                            81.0 |
| k50r15    |         0.5  |             1.5 |          1   |     1595 |       0.97 |    55.9 |      49.4 |               347.7 |              277.3 |               -343.3 |           68.3 |           52.6 |               2.5 |                            84.9 |
| k50r15    |         0.5  |             1.5 |          2   |     1723 |       1.05 |    56.6 |      50.5 |               338.4 |              267.6 |               -273.5 |           69.5 |           52.6 |             -20.1 |                            66.3 |
| k35r15    |         0.35 |             1.5 |          1   |     1576 |       0.96 |    55.3 |      48.1 |               325.7 |              255.3 |               -223.9 |           72.0 |           49.9 |             -21.7 |                            42.6 |
| k35r1     |         0.35 |             1   |          1   |     1478 |       0.90 |    59.9 |      52.3 |               322.0 |              251.5 |               -183.5 |           72.0 |           52.1 |            -100.1 |                           -13.9 |
| k50r1     |         0.5  |             1   |          0.5 |      824 |       0.50 |    58.1 |      51.9 |               311.2 |              241.4 |               -316.8 |           60.5 |           54.4 |              -6.3 |                            89.8 |
| k50r1     |         0.5  |             1   |          1   |     1584 |       0.96 |    58.1 |      52.4 |               293.5 |              223.4 |               -321.6 |           65.9 |           54.2 |             -14.0 |                            56.9 |
| k35r2     |         0.35 |             2   |          1   |     1559 |       0.95 |    53.3 |      47.2 |               287.2 |              216.7 |               -302.9 |           72.0 |           50.1 |              22.1 |                           105.6 |
| k35r15    |         0.35 |             1.5 |          2   |     2004 |       1.22 |    53.7 |      47.9 |               278.6 |              208.1 |               -300.5 |           73.2 |           50.3 |              -9.6 |                            71.5 |
| k50r15    |         0.5  |             1.5 |          0.5 |      758 |       0.46 |    55.7 |      50.9 |               241.0 |              171.8 |               -404.1 |           63.0 |           53.0 |              -8.7 |                           111.4 |
| k50r1     |         0.5  |             1   |          2   |     1898 |       1.15 |    57.6 |      53.2 |               235.0 |              164.4 |               -432.4 |           70.7 |           53.3 |             -59.1 |                            46.5 |
| k25r2     |         0.25 |             2   |          2   |     2279 |       1.38 |    46.7 |      41.1 |               234.3 |              163.7 |               -289.4 |           69.5 |           45.4 |             -11.0 |                            37.8 |
| k35r2     |         0.35 |             2   |          0.5 |      818 |       0.50 |    51.3 |      46.6 |               212.8 |              142.7 |               -438.6 |           55.6 |           50.9 |              88.4 |                           218.6 |
| k35r1     |         0.35 |             1   |          2   |     2371 |       1.44 |    58.2 |      53.9 |               191.8 |              120.9 |               -352.7 |           72.0 |           52.2 |             -74.5 |                            19.8 |
| k35r1     |         0.35 |             1   |          0.5 |      787 |       0.48 |    58.3 |      54.1 |               186.6 |              116.2 |               -295.5 |           58.8 |           52.6 |             -86.5 |                            53.1 |
| k25r2     |         0.25 |             2   |          1   |     1578 |       0.96 |    47.1 |      42.7 |               165.6 |               95.4 |               -403.6 |           67.9 |           45.3 |               0.9 |                            61.1 |
| k25r15    |         0.25 |             1.5 |          2   |     2514 |       1.53 |    50.1 |      46.1 |               154.2 |               83.7 |               -356.2 |           70.7 |           46.8 |             -64.1 |                            -8.2 |
| k20r15    |         0.2  |             1.5 |          0.5 |      796 |       0.48 |    53.3 |      48.1 |               151.4 |               81.6 |               -202.0 |           65.0 |           44.8 |            -100.7 |                            -7.8 |
| k20r2     |         0.2  |             2   |          0.5 |      831 |       0.50 |    50.4 |      45.7 |               141.7 |               71.6 |               -289.1 |           60.0 |           43.0 |             -79.0 |                            35.4 |
| k25r15    |         0.25 |             1.5 |          0.5 |      912 |       0.55 |    50.0 |      46.0 |               138.8 |               68.7 |               -377.5 |           63.7 |           46.2 |             -54.4 |                            41.1 |
| k25r2     |         0.25 |             2   |          0.5 |      860 |       0.52 |    46.0 |      42.6 |               130.4 |               60.4 |               -419.3 |           54.3 |           45.0 |               7.4 |                           111.8 |
| k25r1     |         0.25 |             1   |          0.5 |      868 |       0.53 |    59.6 |      56.2 |               109.0 |               39.1 |               -278.3 |           61.3 |           51.0 |            -103.0 |                             0.0 |
| k20r2     |         0.2  |             2   |          1   |     1575 |       0.96 |    48.5 |      45.5 |                91.5 |               21.2 |               -385.8 |           56.8 |           44.3 |             -46.5 |                             1.6 |
| k20r2     |         0.2  |             2   |          2   |     2756 |       1.67 |    47.9 |      45.1 |                91.1 |               20.5 |               -411.8 |           62.2 |           43.5 |             -74.4 |                           -21.7 |
| k20r15    |         0.2  |             1.5 |          2   |     3061 |       1.86 |    51.0 |      48.1 |                86.3 |               15.6 |               -383.8 |           63.4 |           45.4 |            -102.2 |                           -46.6 |
| k25r15    |         0.25 |             1.5 |          1   |     1604 |       0.97 |    48.9 |      46.9 |                78.1 |                7.6 |               -448.6 |           64.2 |           45.8 |             -73.0 |                           -16.8 |
| k15r15    |         0.15 |             1.5 |          0.5 |      898 |       0.55 |    50.8 |      47.5 |                77.7 |                7.7 |               -295.4 |           57.0 |           42.7 |            -106.8 |                           -45.2 |
| k25r1     |         0.25 |             1   |          1   |     1574 |       0.96 |    57.8 |      55.5 |                74.7 |                4.2 |               -385.4 |           61.0 |           51.3 |            -101.1 |                           -60.1 |
| k25r1     |         0.25 |             1   |          2   |     3060 |       1.86 |    56.4 |      54.8 |                54.8 |              -15.8 |               -435.8 |           57.3 |           51.1 |            -114.1 |                           -49.7 |
| k20r1     |         0.2  |             1   |          0.5 |      814 |       0.49 |    58.2 |      56.5 |                42.7 |              -26.7 |               -402.3 |           51.9 |           50.8 |            -122.4 |                           -59.0 |
| k15r2     |         0.15 |             2   |          2   |     3306 |       2.01 |    43.9 |      42.6 |                34.3 |              -36.3 |               -425.4 |           57.3 |           39.7 |             -90.1 |                           -52.2 |
| k15r2     |         0.15 |             2   |          0.5 |      828 |       0.50 |    43.5 |      42.5 |                25.7 |              -44.5 |               -444.8 |           54.3 |           38.7 |            -105.3 |                           -33.6 |
| k20r15    |         0.2  |             1.5 |          1   |     1546 |       0.94 |    49.1 |      48.2 |                25.1 |              -45.5 |               -474.0 |           55.6 |           45.5 |             -98.2 |                           -42.0 |
| k15r2     |         0.15 |             2   |          1   |     1561 |       0.95 |    44.3 |      44.4 |                -1.4 |              -71.8 |               -462.6 |           49.4 |           39.7 |             -87.3 |                           -41.9 |
| k15r15    |         0.15 |             1.5 |          1   |     1532 |       0.93 |    47.9 |      48.1 |                -3.6 |              -73.8 |               -450.5 |           50.6 |           42.7 |            -123.5 |                           -74.5 |
| k20r1     |         0.2  |             1   |          2   |     3163 |       1.92 |    56.6 |      56.7 |                -4.0 |              -74.5 |               -462.5 |           47.6 |           50.6 |            -141.9 |                          -115.4 |
| k20r1     |         0.2  |             1   |          1   |     1493 |       0.91 |    56.2 |      57.1 |               -22.2 |              -92.3 |               -467.2 |           51.2 |           50.8 |            -131.9 |                           -68.3 |
| k15r15    |         0.15 |             1.5 |          2   |     3133 |       1.90 |    47.9 |      48.9 |               -24.7 |              -95.3 |               -480.6 |           43.9 |           42.9 |            -131.5 |                           -93.2 |
| k15r1     |         0.15 |             1   |          0.5 |      898 |       0.55 |    58.2 |      59.8 |               -33.4 |             -104.2 |               -434.9 |           46.8 |           49.3 |            -181.6 |                          -123.9 |
| k10r1     |         0.1  |             1   |          0.5 |      840 |       0.51 |    58.8 |      64.1 |               -69.7 |             -137.9 |               -504.7 |           39.0 |           49.7 |            -163.9 |                          -135.3 |
| k15r1     |         0.15 |             1   |          1   |     1616 |       0.98 |    56.9 |      60.6 |               -76.9 |             -147.7 |               -505.8 |           40.7 |           50.0 |            -174.2 |                          -129.8 |
| k10r2     |         0.1  |             2   |          0.5 |      868 |       0.53 |    39.3 |      43.3 |               -77.8 |             -148.1 |               -546.0 |           38.8 |           34.9 |            -156.1 |                           -58.2 |
| k15r1     |         0.15 |             1   |          2   |     3017 |       1.83 |    55.8 |      60.1 |               -89.5 |             -160.4 |               -540.5 |           31.7 |           50.2 |            -169.9 |                          -151.5 |
| k10r1     |         0.1  |             1   |          1   |     1545 |       0.94 |    55.5 |      63.2 |              -102.6 |             -171.1 |               -578.4 |           31.7 |           49.4 |            -163.2 |                          -133.7 |
| k10r1     |         0.1  |             1   |          2   |     2905 |       1.76 |    55.4 |      63.0 |              -103.1 |             -171.8 |               -582.9 |           18.3 |           49.4 |            -168.7 |                          -156.0 |
| k10r15    |         0.1  |             1.5 |          0.5 |      901 |       0.55 |    45.8 |      52.0 |              -105.1 |             -175.6 |               -528.1 |           37.5 |           40.6 |            -179.5 |                          -135.8 |
| k10r2     |         0.1  |             2   |          1   |     1777 |       1.08 |    40.1 |      45.6 |              -107.3 |             -178.0 |               -546.3 |           33.3 |           34.6 |            -168.7 |                          -122.8 |
| k10r15    |         0.1  |             1.5 |          1   |     1614 |       0.98 |    46.0 |      52.4 |              -108.8 |             -179.7 |               -524.5 |           32.9 |           40.1 |            -198.3 |                          -167.4 |
| k10r15    |         0.1  |             1.5 |          2   |     3070 |       1.86 |    46.0 |      52.4 |              -113.1 |             -184.0 |               -560.3 |           26.8 |           40.4 |            -187.6 |                          -162.3 |
| k10r2     |         0.1  |             2   |          2   |     3187 |       1.94 |    39.1 |      45.1 |              -120.1 |             -191.0 |               -574.3 |           22.0 |           34.9 |            -165.0 |                          -140.0 |

## Finalists (5-fold walk-forward, CPCV, deflated Sharpe, PBO)

### `k50r2` at 1 trades/day

- Trades 1560 (0.95/day) · win 54.2% vs needs 49.4% · Rs/trade 256.4 (2x slippage 186.1, futures -456.8) · months positive 59.8%
- CPCV path totals (Rs): 366,644, 574,742, 335,962, 498,051, 405,364 · daily Sharpe 0.072 · deflated Sharpe 0.557 (vs the luck hurdle for 216 trials; old pooled form 0.000) · PBO 0.00
- Same model trained on shuffled outcomes (leakage check): 1797 trades, win 53.3%, Rs/trade 182.6
- Gates: enough_trades pass, positive_at_2x_slippage pass, cpcv_paths_positive pass, dsr FAIL, pbo pass, holdout FAIL

### `k50r2` at 2 trades/day

- Trades 1694 (1.03/day) · win 53.6% vs needs 50.0% · Rs/trade 194.6 (2x slippage 124.1, futures -506.6) · months positive 58.5%
- CPCV path totals (Rs): 416,006, 695,597, 364,201, 452,636, 497,256 · daily Sharpe 0.056 · deflated Sharpe 0.300 (vs the luck hurdle for 216 trials; old pooled form 0.000) · PBO 0.00
- Same model trained on shuffled outcomes (leakage check): 1797 trades, win 53.3%, Rs/trade 182.6
- Gates: enough_trades pass, positive_at_2x_slippage pass, cpcv_paths_positive pass, dsr FAIL, pbo pass, holdout FAIL

### `k35r15` at 0.5 trades/day

- Trades 769 (0.47/day) · win 50.7% vs needs 46.5% · Rs/trade 182.9 (2x slippage 113.2, futures -416.2) · months positive 61.0%
- CPCV path totals (Rs): 231,937, 261,359, 134,953, 130,572, 142,521 · daily Sharpe 0.046 · deflated Sharpe 0.178 (vs the luck hurdle for 216 trials; old pooled form 0.000) · PBO 0.00
- Same model trained on shuffled outcomes (leakage check): 2099 trades, win 49.9%, Rs/trade 119.6
- Gates: enough_trades pass, positive_at_2x_slippage pass, cpcv_paths_positive pass, dsr FAIL, pbo pass, holdout FAIL

## Holdout

Not opened: no finalist passed every other gate.

## How the option money is computed (and checked)

- Strike = nearest 50 to the entry price; call for BUY, put for SELL; 1 lot = 65 units; charges as Zerodha's calculator; slippage ₹0.5 of premium per leg (2x in the stress column).
- Implied volatility = ratio x India VIX at entry and at exit; ratio by days to expiry: 1d 1.10, 2d 1.00, 3d 1.00, 4d 0.82, 5d 0.87, 6d 0.89, 7d 0.91, 8-14d 0.92, 15-31d 0.94, 32-400d 0.95.
- Checked on NSE bhavcopy closes the ratio was NOT fitted on (second half of ['2024-07-08', '2026-12-07']): ATM premium level within 7.1% (median); next-day change of the same contract: correlation 0.971 (old estimate 0.931); on 120+ pt days in the option's favour Black-Scholes is 4.8 pts high (old estimate -16.5), against it -5.5 pts (old -27.7).
- Expiry day: no option estimate (premiums collapse intraday); futures money is used instead.
- Rates: cut-offs chosen on the last 25% of each training window to give about [0.5, 1.0, 2.0] trades a day; 'Got /day' is what actually happened on the test days. One open trade at a time.
- Random = on each day the model traded, the same number of random bars with a random side, same stop/target/costs (20 draws): what luck looks like at the same rate.
