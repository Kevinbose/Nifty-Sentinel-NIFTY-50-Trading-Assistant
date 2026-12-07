# Free datasets (Nifty 50 universe)

Downloaded 2026-12-05 by `src/data/download_free.py`. Check them with `src/data/check_data.py`.
Files are gzip CSV, readable directly with `pd.read_csv(path)`.

| Folder | Source | Contents | Range |
|---|---|---|---|
| `meta/nifty50_list.csv` | NSE | Current Nifty 50 constituents (symbol, sector/industry, ISIN) | current |
| `raw/yahoo/1d/` | Yahoo | Daily OHLCV + Adj Close + dividends/splits: 50 stocks, 13 indices, 10 global series | full history (median start 2002) |
| `raw/yahoo/1h/` | Yahoo | Hourly bars, stocks + indices | ~2 years |
| `raw/yahoo/15m/`, `5m/` | Yahoo | Intraday bars | last 60 days |
| `raw/yahoo/1m/` | Yahoo | 1-minute bars | last ~4 weeks |
| `raw/nse_bhavcopy/YYYY/` | NSE archives | Daily OHLC, volume, trades, delivery qty & %, for every NSE symbol | Dec 2023 → now (772 days) |
| `raw/nse_fo/futures/` | NSE archives | All stock + index futures rows (OI, change in OI, volume) | Jul 2024 → now (596 days) |
| `raw/nse_fo/options_oi/` | NSE archives | Call/put OI, change in OI, volume summed per underlying & expiry (for PCR) | Jul 2024 → now |

Update anytime: re-run the downloader (existing files are skipped). For intraday files, delete the old ones first so they're re-fetched with the latest bars.
| `raw/nse_fo/options_strikes/` | NSE archives | Strike-level option OI (|strike/spot − 1| ≤ 25%, OI > 0) for OI walls | Jul 2024 → now |
| `raw/smartapi/<interval>/` | Angel One SmartAPI | Same raw schema as Yahoo files; filled by `python -m src.live.smartapi_feed backfill` (needs your API keys) | up to ~3 years of 5m |

## Derived folders (rebuild any time, never edit by hand)
| Folder | Built by | Contents |
|---|---|---|
| `processed/` | `python -m src.clean.run_clean` | Snappy Parquet: `daily_prices`, `bhavcopy_eq/` (year partitions), `intraday/interval=*`, `fno_*`, `calendar`, `corporate_actions` (event table), `quality.json` |
| `features/` | `python -m src.features.build` | `track_a_daily`, `levels_daily`, `track_a_hourly`, `track_b_5m` |
| `live/<date>/` | `python -m src.live.premarket` | frozen pre-market context, `levels_today.csv` in traded prices, history bars, streamed features |

Prices in `processed/` and `features/` are forward-adjusted (`price / ca_cum`); `*_raw` columns hold traded prices.

Not available free: multi-year 5-min history (Dhan/Kite paid step), past FII/DII flows, past index membership.
