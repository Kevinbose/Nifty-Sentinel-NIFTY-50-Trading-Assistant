# EDA summary (Phase 2)

Generated from `data/processed` and `data/features`. Universe: Nifty 50 stocks + indices + global series; breadth over the full NSE EQ/BE list. All numbers are descriptive and in-sample.

## 1. Coverage, missingness, calendar

| dataset | rows | first | last |
|---|---|---|---|
| daily stock | 140148 | 2015-01-01 | 2026-12-04 |
| daily index | 53658 | 2007-09-17 | 2026-12-04 |
| daily global | 127194 | 1927-12-30 | 2026-12-05 |
| fno_futures | 379318 | 2024-07-08 | 2026-12-04 |
| fno_options_agg | 782192 | 2024-07-08 | 2026-12-04 |
| bhavcopy_eq | 1783658 | 2023-12-06 | 2026-12-04 |
| intraday 1h | 327213 | 2023-12-04 | 2026-12-07 |
| intraday 15m | 94162 | 2026-09-07 | 2026-12-04 |
| intraday 5m | 3929964 | 2016-01-01 | 2026-12-07 |
| intraday 1m | 413342 | 2026-11-09 | 2026-12-04 |

**Stock coverage by year** (late listings = survivorship/short-history names):

![coverage_stocks.png](figures/coverage_stocks.png)

**Feature NaN heatmap (Track A)**: F&O NaN before 2024-07 is structural (UDiFF files start 2024-07-08); swing levels are NaN until a fractal is confirmed.

![nan_heatmap_track_a.png](figures/nan_heatmap_track_a.png)

**Calendar (bhavcopy period)**

| index | weekday holidays |
|---|---|
| 2023 | 1 |
| 2024 | 16 |
| 2025 | 13 |
| 2026 | 15 |

* Special (weekend) sessions: 2024-01-20, 2024-03-02, 2024-05-18, 2025-02-01, 2026-02-01, 2026-11-08 (Budget 2025-02-01 / 2026-02-01, DR-site drills 2024).
* Muhurat sessions: 2024-11-01, 2025-10-21, 2026-11-08. Yahoo has no intraday bars for them (evening session); EOD files exist.
* The calendar is built from the exchange files, so holidays never need a hard-coded list.

**Cleaning findings** (from `data/processed/quality.json`):

* Corporate-action events: {'bhav_gap_snapped': 258, 'bhav_gap_raw': 237, 'yahoo_split': 82, 'manual': 2} - NSE `PREV_CLOSE` is NOT adjusted in `sec_bhavdata_full`, Yahoo split records are sometimes wrong (BAJFINANCE 2025-06-16 recorded 2:1, true factor 1/10), Yahoo misses demergers (TMPV, ITC Hotels) -> one event table, forward adjustment.
* Yahoo daily disagreeing with the exchange by >2% on a day: 41 rows (e.g. 2025-03-18 stale prints) -> exchange bhavcopy is the source inside its coverage.
* Intraday bars Yahoo had back-adjusted (restored to raw, then forward-adjusted): 1h=24101, 5m=258076, 1m=1.
* Opening-auction bars with zero volume: 5m=52578, 1h=46870 (Yahoo puts the 09:00-09:08 call-auction volume nowhere).

## 2. Intraday seasonality (IST): the U-shape

5m volatility (746 sessions, 2023-12-04 to 2026-12-07) and 15m volume share; the 15:25/15:28 closing-auction prints are excluded (`flag_close_anomaly`).

![u_shape.png](figures/u_shape.png)

| bucket | mean |5m ret| bps | % of day volume | volume intensity vs uniform |
|---|---|---|---|
| open 09:15-10:15 | 18.977 | 18.120 | 1.133 |
| mid 10:15-14:30 | 9.419 | 59.287 | 0.872 |
| close 14:30-15:30 | 9.976 | 22.593 | 1.412 |

Two-year check with 1h bars (mean |hourly return|, bps): 09:15 75, 10:15 39, 11:15 33, 12:15 31, 13:15 30, 13:45 43, 14:15 34, 14:20 51, 15:15 19, 15:20 18, 18:00 50.

Read: the first hour carries the most movement and a disproportionate share of volume, midday is the quietest, and activity picks up again into the close. Features that are time-of-day-sensitive (volume, range) are therefore z-scored within the same clock slot (`h_tod_volume_z`, ORB `rel_volume`).

### 2b. Overnight vs intraday return decomposition

| universe | n | overnight mean bps/day | intraday mean bps/day | overnight hit % | intraday hit % |
|---|---|---|---|---|---|
| Nifty 50 index (2015+) | 2935 | 10.74 | -6.88 | 66.54 | 46.92 |
| Nifty 50 stocks | 37200 | 8.99 | -5.05 | 55.29 | 47.34 |
| liquid stocks (turnover > Rs10cr) | 515461 | 18.74 | -18.79 | 59.99 | 43.42 |

Read: in Indian equities the average **open-to-close return is negative and the close-to-open return positive** (the opening call auction prices in the overnight demand). An intraday model therefore starts with a structural headwind on longs bought at the open; its labels must be measured from the actual entry bar, and long and short signals need separate thresholds. This is also why every 'fwd from next open' bucket in section 6 is negative: compare buckets with each other, not with zero.

## 3. Opening-range breakout (ORB 15 / 30)

Rules (descriptive): range = high/low of the first m minutes; breakout = first 5m *close* beyond it; target = 1x range width beyond the level, stop = the opposite side of the range; same-bar touch counts as stop (conservative). 744 sessions x 50 stocks.

| ORB | symbol-days | breakout % | target(1R) % | stop % | neither->EOD % | median OR width (x ATR) | median breakout (min after open) |
|---|---|---|---|---|---|---|---|
| 15m | 37056 | 93.47 | 34.38 | 20.71 | 44.91 | 0.44 | 35.00 |
| 30m | 37056 | 89.13 | 26.49 | 16.13 | 57.38 | 0.50 | 60.00 |

By opening-range width (ORB30):

| width_tercile | n | target_pct | stop_pct | width_atr_median |
|---|---|---|---|---|
| narrow | 10994 | 39.08 | 25.25 | 0.34 |
| mid | 10994 | 25.65 | 15.65 | 0.48 |
| wide | 10994 | 14.80 | 7.47 | 0.72 |

By side (ORB30):

| side | n | target_pct | stop_pct |
|---|---|---|---|
| long | 15510 | 26.62 | 15.84 |
| short | 17472 | 26.41 | 16.37 |

![orb_width_atr.png](figures/orb_width_atr.png)

Read: the first 30 minutes typically spans a large fraction of the whole day's ATR, so ORB30 targets are often out of reach. The width-in-ATR features (`orb*_width_atr`) let the model learn when a breakout has room to run.

## 4. Volatility regimes: India VIX / realised-vol terciles

Terciles over 2015-2026 (in-sample cut points; the model uses the rolling `vix_pct_252` instead).

By India VIX tercile:

| vix_tercile | vix | next_absret | next_range | next_absgap | next_5d | avg_pair_corr_20d |
|---|---|---|---|---|---|---|
| low | 12.231 | 0.486 | 0.780 | 0.271 | 0.089 | 0.183 |
| mid | 15.349 | 0.627 | 1.042 | 0.323 | 0.109 | 0.235 |
| high | 22.051 | 0.982 | 1.462 | 0.607 | 0.389 | 0.302 |

By Nifty 20d realised-vol tercile:

| rv_tercile | rv20 | next_absret | next_range | next_absgap | next_5d | avg_pair_corr_20d |
|---|---|---|---|---|---|---|
| low | 0.087 | 0.511 | 0.830 | 0.276 | 0.234 | 0.156 |
| mid | 0.124 | 0.629 | 1.018 | 0.357 | -0.068 | 0.224 |
| high | 0.211 | 0.955 | 1.436 | 0.567 | 0.422 | 0.341 |

![vix_terciles.png](figures/vix_terciles.png)

Read: high-VIX days are followed by roughly double the range of low-VIX days and stocks move together much more (higher average pairwise correlation), so stock-specific signals matter less in that regime. Stop/target sizing must scale with ATR, and regime features (`vix`, `vix_pct_252`, `mkt_rvol_20`) should interact with every other signal.

## 5. Global lead-lag: overnight world -> Nifty opening gap

Each global return is the latest close **known before 09:15 IST** of the Nifty session (`merge_asof` backward, strict). NIKKEI/HANGSENG therefore come from the *previous* Asian session (Tokyo closes 12:00 IST), so their low numbers here are by construction, not because Asia is irrelevant intraday.

| index | corr with gap | spearman with gap | corr with open->close | n |
|---|---|---|---|---|
| SP500_ret | 0.470 | 0.486 | -0.032 | 2935 |
| DOW_ret | 0.464 | 0.479 | -0.025 | 2935 |
| NASDAQ_ret | 0.444 | 0.455 | -0.021 | 2935 |
| WTI_CRUDE_ret | 0.086 | 0.079 | 0.023 | 2935 |
| GOLD_ret | 0.082 | 0.038 | 0.029 | 2935 |
| BRENT_ret | 0.074 | 0.080 | -0.015 | 2935 |
| NIKKEI_ret | 0.029 | -0.018 | 0.056 | 2935 |
| USDINR_ret | 0.024 | 0.002 | -0.002 | 2935 |
| HANGSENG_ret | -0.022 | 0.009 | 0.013 | 2935 |
| US10Y_ret | -0.036 | -0.034 | -0.019 | 2935 |
| DXY_ret | -0.153 | -0.159 | 0.008 | 2935 |

![leadlag_sp500_gap.png](figures/leadlag_sp500_gap.png)

Read: US equity returns explain a meaningful part of the opening gap, but almost nothing of the open-to-close move: the gap prices the overnight news, the session does not keep drifting. Gap features belong in the opening-bar model; intraday signals should be measured *after* the gap.

## 6. Delivery % spikes (> 2 sigma) and forward 1-5d returns

Delivery z-score uses the *previous* 20 sessions (no look-ahead); entry is next open. t-stats ignore cross-sectional correlation on the same date, so they overstate significance.

| universe | bucket | h | n | mean bps | median bps | hit % | t | excess vs no-spike bps |
|---|---|---|---|---|---|---|---|---|
| Nifty 50 | spike & up-day | 1 | 484 | -2.93 | -7.62 | 46.28 | -0.37 | 2.15 |
| Nifty 50 | spike & up-day | 3 | 484 | 29.16 | 17.03 | 53.10 | 2.12 | 27.44 |
| Nifty 50 | spike & up-day | 5 | 467 | 44.25 | 42.11 | 52.89 | 2.44 | 35.21 |
| Nifty 50 | spike & down-day | 1 | 656 | -6.34 | -3.06 | 48.02 | -1.09 | -1.26 |
| Nifty 50 | spike & down-day | 3 | 656 | 3.55 | -12.40 | 47.71 | 0.33 | 1.83 |
| Nifty 50 | spike & down-day | 5 | 648 | 16.38 | 0.79 | 49.54 | 1.19 | 7.34 |
| Nifty 50 | no spike | 1 | 35260 | -5.08 | -7.67 | 47.19 | -6.15 | 0.00 |
| Nifty 50 | no spike | 3 | 35160 | 1.72 | -2.98 | 49.14 | 1.14 | 0.00 |
| Nifty 50 | no spike | 5 | 35085 | 9.04 | 2.60 | 50.01 | 4.57 | 0.00 |
| liquid (median turnover > Rs10cr) | spike & up-day | 1 | 8373 | -19.81 | -25.19 | 42.60 | -7.81 | -1.04 |
| liquid (median turnover > Rs10cr) | spike & up-day | 3 | 8353 | 0.01 | -11.88 | 48.16 | 0.00 | 19.19 |
| liquid (median turnover > Rs10cr) | spike & up-day | 5 | 8256 | -14.25 | -25.50 | 46.68 | -2.29 | 4.81 |
| liquid (median turnover > Rs10cr) | spike & down-day | 1 | 12972 | -17.49 | -23.42 | 43.37 | -8.31 | 1.28 |
| liquid (median turnover > Rs10cr) | spike & down-day | 3 | 12930 | -18.35 | -27.58 | 45.88 | -4.56 | 0.83 |
| liquid (median turnover > Rs10cr) | spike & down-day | 5 | 12852 | -29.78 | -35.30 | 45.94 | -5.40 | -10.72 |
| liquid (median turnover > Rs10cr) | no spike | 1 | 493246 | -18.77 | -24.38 | 43.37 | -54.85 | 0.00 |
| liquid (median turnover > Rs10cr) | no spike | 3 | 491566 | -19.18 | -27.82 | 45.75 | -30.83 | 0.00 |
| liquid (median turnover > Rs10cr) | no spike | 5 | 490004 | -19.06 | -29.24 | 46.33 | -23.49 | 0.00 |

![delivery_spikes.png](figures/delivery_spikes.png)

Read: use the *excess* column (the negative open-to-close drift of 2b is in every bucket). A delivery spike on an up-day (accumulation) tends to be followed by better-than-baseline returns over 3-5 days; a spike on a down-day (distribution) by worse. Effects are tens of bps, i.e. a context feature for Track A, not an intraday trigger. Implemented as `deliv_accumulation` / `deliv_distribution` / `deliv_pct_z20`.

## 7. PCR and OI build-up quadrants

F&O UDiFF coverage: 2024-07-08 onward (about 2.4 years: small samples, treat as descriptive).

Nifty PCR(OI) quintiles vs Nifty forward returns:

| pcr_quintile | pcr_mean | n | fwd_1d_bps | fwd_5d_bps |
|---|---|---|---|---|
| Q1 | 0.73 | 120 | 2.82 | -0.52 |
| Q2 | 0.85 | 120 | -4.39 | 5.08 |
| Q3 | 0.95 | 119 | 5.15 | -9.57 |
| Q4 | 1.07 | 120 | -12.24 | -0.27 |
| Q5 | 1.26 | 120 | -1.74 | 13.95 |

![nifty_pcr.png](figures/nifty_pcr.png)

Stock futures OI quadrants (price change x OI change, all stock futures) vs forward stock returns:

| quadrant | n | fwd_1d_bps | fwd_5d_bps | t_1d |
|---|---|---|---|---|
| long build-up (P+ OI+) | 7173 | -10.53 | -6.57 | -5.96 |
| long unwinding (P- OI-) | 5880 | -2.57 | 8.92 | -1.35 |
| short build-up (P- OI+) | 9272 | 0.09 | 3.11 | 0.06 |
| short covering (P+ OI-) | 7225 | -4.93 | -4.01 | -2.91 |

Same, only the top-20% |OI change| days:

| quadrant | n | fwd_1d_bps | fwd_5d_bps |
|---|---|---|---|
| long build-up (P+ OI+) | 1638 | -11.36 | -15.81 |
| long unwinding (P- OI-) | 671 | -7.36 | 27.66 |
| short build-up (P- OI+) | 2322 | -2.58 | -8.78 |
| short covering (P+ OI-) | 1279 | -7.57 | 10.51 |

Read: quadrants are mostly a *state description* (who is adding risk) rather than a stand-alone predictor; the model gets them as one-hot plus `fut_oi_pct_chg`, `pcr_oi_chg_*` and the OI-wall distances in ATR units.

## 8. Survivorship bias - flagged

* **The stock universe is today's Nifty 50.** Any backtest over 2015-2026 on these names is survivor-biased: stocks that were in the index and dropped out (or were removed after crashes) are absent, and stocks are included *before* they joined the index. Effects: inflated long-side returns and momentum, understated drawdowns.
* Short histories (first bar after mid-2015): INDIGO (2015-11-10), BSE (2017-02-03), SBILIFE (2017-10-03), HDFCLIFE (2017-11-17), MAXHEALTH (2020-08-21), ETERNAL (2021-07-23), JIOFIN (2023-08-21).
* Breadth (G2) uses **every** EQ/BE symbol in each day's bhavcopy (3379 symbols, 394 of them stopped trading inside the window), so breadth itself is not survivor-biased.
* Mitigation for the model: train Track A on the bhavcopy window only (Dec-2023+), add historical index membership (NSE publishes constituent change notices) before using pre-2023 history for training, and report results per year.
