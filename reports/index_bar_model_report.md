# Nifty bar-level model — **NO_GO**

Run `20261208-162849` · dev days before 2024-10-03 · holdout opened: no (other gates failed first)

**What this means:** the model does NOT beat costs out of sample. Signals stay PAPER (watch and learn, not money).

The model scores every 5-minute bar 09:25-14:30 for a BUY and a SELL trade (entry next bar's open). Money is in rupees per 1 lot (65 units), ATM option bought (futures on expiry day), after charges + slippage.

## Payoff profiles tried (dev days, quick 3-fold walk-forward; one is chosen, then frozen)

| Profile | Stop (x daily ATR) | Target (x risk) | Trades | Per day | Win % | Needs % | Net Rs/trade |
|---|---|---|---|---|---|---|---|
| k10r1 **(chosen)** | 0.1 | 1.0 | 574 | 0.35 | 61.0 | 69.3 | -96.6 |
| k10r15 | 0.1 | 1.5 | 598 | 0.36 | 46.7 | 58.4 | -193.7 |
| k10r2 | 0.1 | 2.0 | 796 | 0.48 | 37.8 | 51.2 | -240.7 |
| k15r1 | 0.15 | 1.0 | 634 | 0.38 | 58.8 | 66.3 | -151.8 |
| k15r15 | 0.15 | 1.5 | 956 | 0.58 | 47.2 | 52.1 | -99.7 |
| k15r2 | 0.15 | 2.0 | 769 | 0.47 | 38.2 | 45.9 | -195.9 |
| k20r1 | 0.2 | 1.0 | 1137 | 0.69 | 56.6 | 62.7 | -136.9 |
| k20r15 | 0.2 | 1.5 | 842 | 0.51 | 45.1 | 49.4 | -120.5 |
| k20r2 | 0.2 | 2.0 | 670 | 0.41 | 39.9 | 45.5 | -143.1 |

## Chosen profile `k10r1`: full walk-forward, out-of-sample

| | Model | Shuffled-outcome null |
|---|---|---|
| Signals | 275 (0.17 per day) | 46 |
| Win % | 61.1 | 45.7 |
| Win % needed to break even | 70.5 | 72.0 |
| Avg win / avg loss (Rs) | 247 / 591 | – |
| Net Rs per trade (options) | -79.2 | -363.9 |
| Net Rs per trade at 2x slippage | -145.4 | -432.4 |
| Net Rs per trade if done in futures | -399.9 | – |
| Total Rs (1 lot, all signals) | -21,782 | -16,739 |

Cut-offs (final model): BUY p >= 0.70 (break-even 0.70), SELL p >= 0.70 (break-even 0.70).

| Gate | Result |
|---|---|
| enough_trades | pass |
| positive_at_2x_slippage | FAIL |
| cpcv_paths_positive | FAIL |
| dsr | FAIL |
| pbo | pass |
| holdout | FAIL |

CPCV path totals (Rs): -2,556, -14,932, 3,897, -5,109, -14,314 · deflated Sharpe over 10 trials: 0.000 · PBO: 0.01

## Calibration (OOF signals): does '64% confident' mean 64% wins?

| bin     |   n |   mean_p |   hit_rate |
|:--------|----:|---------:|-----------:|
| 0.7-0.8 | 238 |     0.73 |       0.61 |
| 0.8-0.9 |  14 |     0.85 |       0.71 |
| 0.9-1.0 |  23 |     1.00 |       0.57 |

## By side / how trades ended

|   side |   trades |   win |   net_rs |
|-------:|---------:|------:|---------:|
|     -1 |   229.00 |  0.61 |   -85.73 |
|      1 |    46.00 |  0.63 |   -46.72 |

| reason   |   trades |
|:---------|---------:|
| tp       |      168 |
| sl       |      107 |

## Most-used features (gain)

| BUY model          | SELL model         |
|:-------------------|:-------------------|
| vwap_z             | i_d_cam_h3_atr     |
| vwap_slope         | k_dte              |
| ctx_vix_chg_1d     | ctx_vix_chg_1d     |
| m_first30_ret      | nx_vix_ret_open    |
| minutes_since_open | minutes_since_open |
| i_d_cam_h3_atr     | vwap_slope         |
| nx_bnf_rel         | m_first30_ret      |
| ctx_BRENT_ret      | orb30_width_atr    |
| orb15_width_atr    | m_rv12             |
| b_vix_chg3         | i_d_swing_sup_atr  |
| nx_vix_ret_open    | ctx_mkt_ret_1d     |
| i_d_swing_sup_atr  | ctx_cpr_width_pct  |
| t60_ret_1          | ctx_DXY_ret        |
| ctx_vix            | ctx_HANGSENG_ret   |
| orb30_dist_low_atr | nx_bnf_rel         |

## Notes

- Option P&L uses an ATM approximation (premium from VIX and days to expiry, delta 0.5, time decay). Checked against real NIFTY ATM closing premiums (Jul 2024+): within about ±10% at 1-3 days to expiry and about 15% high at 4-8 days (higher premium -> slightly more decay charged, i.e. conservative).
- Constituent breadth and F&O features exist only from 2024; LightGBM handles the missing years natively.
- Research benchmark: 5-minute index direction models typically reach 50-54%; a credible edge must survive costs out of sample, which is what the gates test.
