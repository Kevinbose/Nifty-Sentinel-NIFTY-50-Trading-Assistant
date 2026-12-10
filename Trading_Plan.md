# Trading Learning Sprint + ML/Agentic Pipeline Plan

## Context
This is a two-person project:
- **You (tech):** you build the ML model and the agent pipeline.
- **Your friend (CA student, markets side):** owns the strategy and trading rules.

Both of you need the overall picture of trading in a 24–36 h sprint, then a low-cost, accurate ML + agent stack on Zerodha/Groww. You also asked for a reasoned comparison: build your own pipeline vs. plug a demat MCP into Claude Desktop.

How I used the browser: only your YouTube session, only for search and reading transcripts. I didn't open Zerodha, Groww or any other account.

---

## Part 1: Video ranking (24 videos checked)

**Method:** for each video I pulled the full transcript and counted how many of 20 core concepts it really teaches (≥2 mentions each). The concepts: trend/market structure, support/resistance, candles, chart patterns, breakouts, pullbacks, volume, moving averages, RSI, VWAP, timeframes, stop-loss, risk:reward, position sizing, order types, Fibonacci, psychology, journaling, backtesting, options. I also counted promo spam (Telegram, "join my…", discount codes) and read samples to check the teaching quality.

### Top 5: the overall picture (watch in this order)
| # | Video | Lang · Length | Coverage | Score | What you get |
|---|---|---|---|---|---|
| 1 | **Zerodha Varsity: Complete Guide to Technical Analysis** (12 lessons): youtube.com/playlist?list=PLX2SHiKfualH_xMbGM-3zWC47s9gUjGR_ | EN · ~1.5 h | foundation | **9/10** | The cleanest foundation: charts, timeframes, candlesticks, MA/MACD/RSI, trade structure (entry, stop, target). Short, accurate, no fluff. |
| 2 | **Market Pulse: Learn Technical Analysis Completely (Free Course)**: youtube.com/watch?v=YW3A5deSxiA | HI · 5.7 h | **14/20**, 0 promo in transcript | **9/10** | The most complete structured course found. Chapters: candles → reading candles live → S/R & market structure → trends & momentum → candles + S/R → advanced patterns → chart patterns & execution → **fakeouts & traps** → psychology & risk → putting it together. Explains breakout + volume confirmation well. |
| 3 | **Fortune Talks: Pure "Price Action Mastery" Course**: youtube.com/watch?v=OmZZarBK_M8 | EN · 3.5 h | **13/20**, 0 promo | **8.5/10** | Best English price-action course. Breakout vs pullback trading, including the *weaknesses* of each setup, plus MAs, volume, stop placement and R:R. |
| 4 | **Neeraj Joshi: Intraday Trading FULL COURSE for Beginners**: youtube.com/watch?v=8t0_xs0399g | HI · 75 min | 21 chapters | **8/10** | Intraday-specific end to end: MIS, short selling (live demo), stock selection, uptrend/downtrend/sideways, S/R, timeframes, candle and chart patterns, RSI, MA, stop-loss (live demo), risk:reward. 3.5M views, and the content holds up. |
| 5 | **Neeraj Joshi: Technical Analysis in Trading FULL COURSE**: youtube.com/watch?v=PIgh6gmBgzo | HI · 76 min | **11/20**, 0 promo | **8/10** | Fills gaps from #4: double top/bottom with neckline entries, trend, S/R, MA, stop-loss and quantity. |

**If you prefer English over Hindi:** after #1 and #3, watch **Mind Math Money: "PRICE ACTION Trading Made Simple"** (youtube.com/watch?v=tWiErAItlpY, 73 min, 7/10). It's strong on breakouts, failed breakouts and volume.

### Strategy pack: specific, rule-based setups (also the first things to code)
| Video | Lang · Length | Score | Setup |
|---|---|---|---|
| **Bear Bull Traders: 5-Min Opening Range Breakout**: youtube.com/watch?v=tv0oXA0bIBQ | EN · 10 min | 8/10 | ORB + VWAP confirmation, worked live trades |
| **Nataraj Malavade: Everything about ORB**: youtube.com/watch?v=wch7m96yZ2M | EN (Indian) · 21 min | 8/10 | ORB on NSE, how to set the range window, stop placement, mentions backtesting |
| **Abhishek Kar: VWAP Trading Tutorial**: youtube.com/watch?v=bcKZCLqHgdY | HI · 12 min | 7.5/10 | VWAP longs/shorts, filtered by index trend |
| **Neeraj Joshi: 9:20 AM VWAP + MA Strategy**: youtube.com/watch?v=GXSNSC3LHZY | HI · 16 min | 7/10 | Fully mechanical first-5-min-candle breakout with conditions, easy to code |
| **Humbled Trader: Risk Management & Position Sizing**: youtube.com/watch?v=gM65dEuNsMw | EN · 17 min | 7.5/10 | 1%-risk sizing, R:R, win-rate math |
| **The Trade Room (Mayank Raj): Master Risk Management**: youtube.com/watch?v=VmOVGTeIrdI | HI · 17 min | 7.5/10 | Quantity from stop distance, worked on Indian charts |

### Checked but ranked lower
| Video | Why lower |
|---|---|
| GTF Complete Course (18M views) | 52 hours long and in Hindi. A reference library, not a sprint |
| Mete Kaplan 9-h Price Action | Highest raw coverage (15/20) but very heavy promo, forex/crypto focus |
| Mind Math Money 6-h course | Broad, but signals are shown on hand-picked charts. Their 73-min PA course is better |
| Brad Goh Complete PA (7/20), Jason Graystone (10/20) | Forex/UK market focus |
| Pushkar Raj Thakur PA (9/20) / TA (7/20) | Shorter, mixes in investing and market commentary |
| Booming Bulls Basic→Advanced (11/20) | Mostly candles and options |
| Craig Percoco (7/20), Umar Punjabi (4/20), Neeraj 10-day Day 1 (3/20) | Overview/roadmap only |
| freeCodeCamp ML Quant course | Good coding later. It lacks a cost/slippage model |
| López de Prado "7 Reasons ML Funds Fail" | Excellent for you (tech side), see Part 2 |

**Sprint split:** your friend takes 1→5 + the strategy pack (~12 h). You take 1, 3, the strategy pack and the López de Prado talk, and start Part 2.

---

## Part 2: ML + agentic pipeline (free or almost free)

### Approach used in practice
Quant traders don't ask a model "will price go up?" on raw candles. They combine **simple rule-based setups** (ORB, VWAP pullback, breakout + volume, the ones in the strategy pack) with an **ML filter** that learns *which* signals to take and how big to trade. This is called **meta-labelling** (López de Prado). It is more accurate and more stable than predicting direction directly.

- **Primary signal:** your friend's rules, coded exactly (ORB / VWAP / breakout + volume).
- **Labels:** triple-barrier, meaning which comes first: target, stop or time exit (for example 2×ATR / 1×ATR / 15:10).
- **Model:** one LightGBM classifier pooled across all stocks → probability → take/skip + position size (details in Part 2B).
- **Features:** lagged returns, distance from VWAP, opening-range width, ATR, relative volume, gap %, time of day, stock vs Nifty relative strength, Nifty regime (trend/volatility), sector move.
- **Validation:** purged walk-forward cross-validation with embargo, plus a locked final hold-out period.
- **Metrics:** net-of-cost P&L, profit factor, Sharpe, max drawdown, trade count. Accuracy isn't the target metric.
- **Cost model (Zerodha intraday):** ₹20 or 0.03% brokerage per order, 0.025% STT on sell, 0.003% stamp duty on buy, exchange charges + GST, plus slippage.
- **Hardware:** your G16 is more than enough. LightGBM trains in seconds on CPU.
- **Video for you:** López de Prado, "The 7 Reasons Most ML Funds Fail" (youtube.com/watch?v=BRUlSm4gdQ4, 74 min, **9.5/10**). It covers labelling, meta-labelling, purged CV and overfitting.

### Agent layer (LangGraph or plain Python, all free)
| Agent | Job | Tech |
|---|---|---|
| Data | Minute candles + live ticks → Parquet/SQLite | Kite Connect |
| Signal | Primary rules + LightGBM probability | Python |
| Risk | Per-trade risk %, daily loss cap, max trades, square-off time | Deterministic code |
| Execution | Paper mode → live orders with one-tap confirm | Kite Connect Personal API |
| News/Review | Results/news summary for the watchlist, end-of-day journal review | Local Ollama (Qwen/Llama on your GPU, free) or Claude Haiku (very cheap) |

### Costs (verified Dec 2026)
| Item | Cost |
|---|---|
| Angel One SmartAPI (live WebSocket + historical candles, for Angel One account holders) | No API fee |
| Kite Connect Personal (orders, positions) | Free |
| Kite Connect with live + historical data | ₹500/month |
| Groww Trading API (alternative) | ~₹499/month + tax |
| Python, LightGBM, vectorbt/backtesting.py, LangGraph, Ollama | Free |
| Static IP for API orders (SEBI rule, in force since Apr 2026) | ISP add-on or a small Mumbai VPS. Needed only when placing live API orders |

Under **10 orders/sec** you don't need exchange algo registration. Every API order gets an algo tag automatically.

### Project layout (repository root)
Built (data engineering, see Part 2C) and still to build:
```
configs/         pipeline.yaml, features.yaml, model.yaml   ← every threshold/window lives here
data/raw/        downloads (Yahoo, NSE bhavcopy, NSE F&O; later SmartAPI 5m)
data/processed/  cleaned Parquet (Phase 1)           data/features/  model tables (Phase 3)
data/live/<day>/ pre-market context, levels sheet, streamed features
src/data/        download_free.py, check_data.py                    [built]
src/clean/       yahoo, nse, corporate_actions, sessions, run_clean [built]
src/eda/         run_eda.py -> reports/eda_summary.md               [built]
src/features/    daily(G1) bhav(G2) fno(G3) macro(G4) hourly(G5) intraday(G6) levels(G7) build [built]
src/validation/  pit.py, audit.py, transforms.py -> reports/feature_audit.md [built]
src/live/        bar_aggregator, engine, premarket, smartapi_feed   [built, needs your API keys]
src/strategy/    base, orb, vwap_pullback, breakout_volume       ← friend's rules   [built, Part 2D]
src/labels/      triple_barrier.py                                                  [built]
src/backtest/    costs (Zerodha/Angel One), engine (portfolio), metrics (PSR/DSR/PBO) [built]
src/model/       dataset, sample_weights, purged_cv, pipeline, calibration, train,
                 inference (ModelBundle + LiveScorer), registry, report             [built]
models/<run_id>/ bundle.pkl + manifest.json (the live model)   reports/model_report.md
tests/           pit_leakage, live_parity, costs, triple_barrier, purged_cv,
                 null_baselines, inference_parity                [built]
src/agents/      graph.py, risk.py, execution.py, review_llm.py  [later]
.env             API keys (never committed)
```

### Build order
1. **Week 1:** ~~free data + cleaning + features + leakage tests~~ (done, Part 2C). ~~SmartAPI 5-min backfill (3 years, Nifty 50)~~ and ~~cost model~~ done. Remaining: start the live tick recorder.
2. **Week 2:** ~~code 2–3 strategy-pack setups and backtest the raw rules~~ (done, Part 2D: ORB-15/30, VWAP pullback, level breakout).
3. **Weeks 3–4:** ~~triple-barrier labels, one pooled LightGBM meta-model across all stocks, purged walk-forward CV~~ (done, Part 2D). ~~Re-run on the 3-year SmartAPI data~~ (done: no edge after costs; see Part 2D results and the next steps listed there).
4. **Weeks 5–6:** add the news pipeline (layer 6) and the positioning/calendar layers, each kept only if it improves results.
5. **Then:** agent loop in paper mode on live ticks, and compare against the backtest.
6. **Then:** live orders with confirm-before-send, plus monthly/quarterly retraining.

### Verification
- Cost model matches Zerodha's brokerage calculator on 3 sample trades. **Done:** 4 trades, long and short, exact to the paisa (`tests/test_costs.py`).
- Leakage test: no feature reads future bars, and a shuffled-label baseline should score ~zero. **Done:** shuffled labels give AUC ≈ 0.50, and a planted leak is caught (`tests/test_null_baselines.py`).
- Paper vs backtest results tracked weekly.

---

## Part 2B: Data plan and model design

### Where the data comes from
| Source | What you get | Cost | Role |
|---|---|---|---|
| **NSE bhavcopy** (nseindia.com archives) | Official daily open/high/low/close and volume for every stock, delivery %, F&O open interest, FII/DII flows | Free | Daily context features |
| **yfinance** (`TCS.NS`) | 5-min bars for the last 60 days only; 1-min bars only 7 days at a time, within the last 30 days | Free | Quick prototyping only. Unofficial, too short to train on |
| **Dhan Data API** | About 5 years of 1/5/15-min bars (current stocks only) | ~₹499–999/month | Best option for deep minute history |
| **Kite Connect** (Zerodha) | Live ticks, 5-level order book, historical minute bars | ₹500/month | Live feed + execution broker |
| **Fyers / Upstox APIs** | About 1 year of minute bars | Free or cheap | Backup source |
| **Own recorder** | Ticks + order-book depth saved live from day 1 | Free | Nobody gives order-book history away free, so record it yourself |

**Plan:** take one month of Dhan or Kite Connect, download 3–5 years of 5-min bars for ~50–100 liquid NSE stocks, store them locally as Parquet, and keep a subscription only for the live feed. Add the free NSE bhavcopy for daily context, and start the tick/order-book recorder immediately.

**Data hygiene (must do):**
- **Corporate actions:** adjust prices for splits and bonuses.
- **Index membership:** use the Nifty 100 list as it stood on each past date, not today's list. Otherwise you only test on companies that survived.
- **Data checks:** remove duplicate bars, fill or flag missing bars, and align every source to the 09:15–15:30 session.

### Trader strategies are part of the model
Strategies aren't an add-on; they're the primary signal. Traders act at the same levels (VWAP, the opening-range high, the previous day's high, round numbers), so price really reacts there, and coding those levels captures that.
- The model is asked an easy question: "this ORB/VWAP signal fired; will it hit the target before the stop?" It isn't asked to predict raw direction from noise.
- **Handling changing markets (regime change):**
  - Retrain every month or quarter on a rolling window.
  - Add regime features (India VIX, Nifty trend, realised volatility).
  - Track live hit-rate per strategy and pause a setup when it drifts.

### Feature layers (add in this order)
| Layer | Data | Example features |
|---|---|---|
| 1. Price/volume (core) | 5-min OHLCV | Returns over the last 1/3/12 bars, candle body/wick ratios, relative volume |
| 2. Trader indicators | Computed from OHLCV | VWAP distance, EMA 9/20 slope, RSI, ATR, opening-range high/low, previous-day high/low/close, pivots, gap % |
| 3. Market context | Nifty, Bank Nifty, sector index, India VIX | Relative strength vs Nifty, sector move, volatility regime |
| 4. Breadth | NSE advance/decline | % of stocks above VWAP |
| 5. Positioning (daily) | F&O open interest, put-call ratio, delivery %, FII/DII flows | Change in open interest, delivery spikes |
| 6. Company news | NSE announcements + headlines → local LLM | Sentiment (−1…+1), event type, surprise vs expectations, minutes since news |
| 7. Calendar/events | Results dates, expiry days | Results day, expiry day, time of day, weekday |
| 8. Microstructure (recorded live) | Kite 5-level order book | Bid/ask imbalance, spread |
| 9. Global (daily) | GIFT Nifty, US close, USD/INR, crude | Overnight gap context |

Charts and candlestick pictures are just drawings of OHLCV numbers. The model uses the numbers directly, not images. Each new layer stays only if it improves out-of-sample results after costs.

### One shared model across all stocks (not one per company)
- **One LightGBM model** is trained on all ~100 stocks together. It learns patterns that hold across companies, and each stock's own row of features (its news, volume, VWAP position, sector, results day) drives its individual decision. Pooling gives far more examples per situation than any single stock has, so it generalises better than per-stock models.
- **How per-company differences are covered:**
  - Company news enters as features (layer 6).
  - Moves are normalised per stock (%, multiples of that stock's ATR, relative volume).
  - Sector ID, beta to Nifty and liquidity are features.
  - A stock-ID feature allows small per-company adjustments.
- **Hard event rules in the risk agent:** no trades in a stock in the 15 minutes around its results announcement; skip stocks under a circuit limit or an F&O ban.
- **When to split:** per strategy (ORB model, VWAP model) or per group (large caps vs volatile mid/small caps), never per single stock. Train both ways and keep whichever scores better out of sample after costs.

### Where the MCP fits
- **No MCP per company.** One Python scanner checks every stock each 5-min bar and sends signals to the risk and execution agents.
- **Optionally, one MCP server of your own** with tools like `get_signals`, `explain_signal(symbol)` and `backtest_stats(strategy)`, so Claude Desktop can query everything, alongside Zerodha's Kite MCP for account data.

Sources: [Dhan data timeframes](https://dhan.co/support/platforms/dhanhq-api/what-timeframe-data-is-available-through-dhan-s-historical-data-apis/) · [Dhan API plans](https://dhan.co/support/platforms/dhanhq-api/what-are-the-available-api-subscription-plans-and-how-can-i-subscribe-to-them/) · [Fyers historical API](https://fyers.in/api-docs/v3/api/market-data/historical-data/) · [Upstox intraday candles](https://upstox.com/developer/api-documentation/v3/get-intra-day-candle-data) · [Historical data APIs compared](https://onetradejournal.com/trading-apis/historical-data-api-india) · [yfinance limits](https://github.com/ranaroussi/yfinance/issues/2451)

---

## Part 2C: Data engineering pipeline (built Dec 2026)

Everything below exists in the repo and runs end to end on the free data. Commands:
```
.venv/Scripts/python -m src.run_all                  # full rebuild: clean -> features -> EDA -> audit -> tests
.venv/Scripts/python -m src.run_all --evening --premarket   # nightly refresh + tomorrow's context
.venv/Scripts/python -m src.live.smartapi_feed backfill --interval 5m --days 1100   # once, needs .env
.venv/Scripts/python -m src.live.smartapi_feed backfill --interval 1h --days 1100   # once, needs .env
.venv/Scripts/python -m src.live.smartapi_feed stream   # market hours
```
Credentials live only in `.env` (git-ignored; template `.env.example`). After the two backfills, `run_all` automatically switches 5m/1h bars to the broker's multi-year history (`intraday_source: auto`), and Track B is built year by year (bit-identical to a single pass).

### Two tracks
| | Track A: production context | Track B: intraday prototype |
|---|---|---|
| Data | Daily 2015→now, bhavcopy Dec-2023→now, F&O Jul-2024→now, hourly 2y | 5-min bars, last 60 sessions (Yahoo) |
| Row | (stock, as-of date T), used in session S = next NSE session | (stock, 5-min bar), usable at the bar's close |
| Size | 37,200 rows × 192 cols (+ hourly 248k rows) | 220,000 rows × 99 cols |
| Scales to | — | a 3–5 year 5-min drop: change `intraday_source` in `configs/pipeline.yaml`, no code change |

### Phase 1: cleaning decisions (what the raw data really looked like)
- **Time:** all timestamps are IST. A bar is stamped at its open (`bar_start`), `bar_end` = open + interval (capped at 15:30), and `available_at` = `bar_end`. Every join is a backward `merge_asof` on `available_at`, so nothing can be read before it existed. EOD files (bhavcopy/F&O) count as available at 18:30. Global closes use their own exchange clock (S&P 16:00 New York ≈ 02:30 IST next day; Nikkei 15:30 Tokyo = 12:00 IST, so it is *not* known at the NSE open).
- **Session:** regular 09:15–15:30. The 09:15 bar is the auction bar (Yahoo gives it zero volume, a live feed does not), so it is excluded from volume statistics in *both* training and live. Bars from 15:15 carry Yahoo's closing-auction artefact and are not `usable`.
- **Corporate actions: the biggest problem found.**
  - NSE's `sec_bhavdata` PREV_CLOSE is **not** adjusted (the HDFCBANK 1:1 bonus showed as a −70% day).
  - Yahoo back-adjusts using future information and records some events wrongly (BAJFINANCE 2025-06-16 recorded as 2:1; the real factor was 1/10).
  - Yahoo misses demergers (Tata Motors PV/CV, ITC Hotels), and its 1-minute files mix adjusted and raw bars.
  - Fix: one event table (`corporate_actions.parquet`) built from exchange opening gaps (snapped to clean ratios), Yahoo split records and manual demerger overrides. Every table is then **forward-adjusted**: adjusted = raw / cumulative factor. This uses no future data, and live prices convert with today's factor.
- **Source of truth:** inside the bhavcopy window, stock prices come from NSE itself. Yahoo disagreed by more than 2% on 41 stock-days (e.g. stale prints on 2025-03-18).
- **Symbols:** ZOMATO→ETERNAL, TATAMOTORS→TMPV, M&M/BAJAJ-AUTO kept as NSE writes them. Bhavcopy keeps EQ (BE as fallback) and sets delivery % to NaN with a flag when missing (never forward-filled).
- **Calendar:** built from the exchange files: weekday holidays are inferred; weekend sessions are flagged (Budget 2025-02-01 and 2026-02-01, DR drills 2024); Muhurat sessions flagged.

### Phase 3: feature groups
| Group | What | Examples |
|---|---|---|
| G1 daily | returns, volatility, trend | Garman-Klass / Parkinson / Yang-Zhang vol, ATR, vol-of-vol, **EMA 20/50/200 distance, EMA-50 slope, above-EMA-50 flag, EMA 20/50 cross state + days since cross**, 52-week high/low distance, 60-day beta, beta-adjusted alpha, relative strength vs Nifty and sector, cross-sectional ranks |
| G2 breadth + delivery | whole NSE (3,379 symbols) | advance/decline, McClellan oscillator + sum, % above SMA 20/50, up/down volume, new highs/lows; delivery z-scores, price-delivery divergence, accumulation/distribution spikes |
| G3 F&O | stock + Nifty/BankNifty | PCR (OI/volume, 1d/5d change), long/short build-up quadrants, annualised basis, rollover, call/put OI walls (distance in ATRs) |
| G4 global | known before 09:15 | S&P/Nasdaq/Dow/Nikkei/Hang Seng/USDINR/crude/gold/DXY/US10Y overnight return + shock, rolling corr of Nifty gap vs S&P |
| G5 hourly | 2 years | hourly RSI, ATR %, 7-bar efficiency ratio, time-of-day volume z-score |
| G6 intraday | per 5-min bar | session VWAP ±1σ/2σ, z-score, slope; ORB 15/30 (high/low/width in ATR, breakout state, relative volume); CLV, 6-bar flow imbalance, minutes since open; distance to every G7 level |
| G7 levels ("base") | from sessions ≤ yesterday | yesterday + day-before high/low/close, 5-day range, classic pivots R1/S1/R2/S2, CPR, Camarilla H3/L3, **swing support/resistance with touch count (base strength)**, **Fibonacci 23.6/38.2/50/61.8/78.6% of the 20- and 60-day swing** |

### Phase 2: what the data says (full report: `reports/eda_summary.md`)
- **U-shape:** mean |5-min move| is about 19 bps in 09:15–10:15, 9 bps midday and 9 bps after 14:30. The last 15 minutes before 15:15 carry the biggest volume share.
- **Overnight vs intraday:** Nifty since 2015 averages **+10.7 bps overnight and −6.9 bps open→close per day**. Liquid stocks show +18.7 / −18.8 bps. Buying at the open starts with a headwind, so long and short setups need separate thresholds.
- **ORB:** ORB-15 breaks out on 96% of stock-days. A 1×range target is hit first in 39% of cases, the stop in 24%, and 37% reach the close with neither. Narrow opening ranges (≈0.3 ATR) hit their target 45% of the time vs 16% for wide ones (≈0.7 ATR).
- **Regimes:** in the top VIX tercile the next day's Nifty range is ~1.9× the low tercile, and stocks are much more correlated (avg pairwise corr 0.30 vs 0.18).
- **Global lead-lag:** the prior S&P session explains the Nifty *gap* (corr 0.47) but nothing of open→close (−0.03).
- **Delivery spikes:** a >2σ delivery spike on an up-day was followed by +27 / +35 bps over 3/5 days vs baseline (Nifty 50). Down-day spikes showed no positive edge (liquid universe: −11 bps vs baseline at 5 days).
- **Survivorship:** the universe is *today's* Nifty 50. This is flagged in the report; train on the bhavcopy window or add historical index membership before using older years.

### Phase 4: validation (full report: `reports/feature_audit.md`)
- **Point-in-time test:** every input value that became available after the decision time is scrambled, and features up to that time must stay **bit-identical**. Covered: Track A daily/levels/hourly at two dates, and Track B at an intraday cutoff. To prove the test works, a deliberately planted look-ahead was caught at once.
- **Live parity test:** one recorded session is replayed as ticks through the live aggregator and engine. The bars and all 99 features match the offline table bit-for-bit.
- **Stationarity (ADF):** 167 of 180 features pass. The rest (52-week distances, EMA-200 distance, beta, 63-day returns) get a rolling 252-day z-score or first difference, both PIT-safe.
- **Rank IC:** top Track A signals for the next session's open→close were futures basis, delivery %, price-delivery divergence and PCR-volume (positive), and the previous day's return/gap (negative, i.e. mean reversion). |IC| is around 0.03–0.06; this is in-sample and only a hint.
- **Collinearity:** 67 pairs have |ρ| > 0.9, e.g. the three volatility estimators. Prune them inside each walk-forward fold, not globally.

### Live pipeline: how history and live data meet
The model was trained on history; live it needs the same features at 09:20, 09:25, … So the rule is: **one set of feature functions, two feeders.**

| Time (IST) | Job | What happens |
|---|---|---|
| ~18:30–20:00 (day D) | EOD refresh (`run_all --evening`) | Fetches what the live feed never contains: delivery %, F&O open interest / PCR for every strike, all ~3,300 stocks for breadth, global closes, corporate actions. Replaces today's self-built candles with the broker's official candles (incremental backfill). Then clean + features |
| 08:30–09:00 (D+1) | `premarket` | Builds Track A for session D+1 and freezes it: G1–G5 context, **levels from yesterday and the day before** (high/low/close, pivots, CPR, Camarilla, swing bases, Fibonacci), today's corporate-action factor, the last 25 sessions of 5-min bars and 120 sessions of hourly bars (for ORB relative volume, time-of-day volume and hourly RSI/ATR warm-up). It writes `data/live/<date>/`, including `levels_today.csv` in **real traded prices** for your friend |
| 09:00–15:30 | `smartapi_feed stream` | Angel One SmartAPI WebSocket 2.0 (Quote mode) ticks → `BarAggregator` (5-min and 60-min bars on the 09:15 grid). Volume comes from the *cumulative day volume* in the tick, so dropped ticks lose nothing. Bars get the same flags as training bars |
| every 5 min | `LiveEngine` | Appends the bar (converted to the training scale) and calls the **same** `build_track_b` used for training on history + today; it returns the newest feature row per stock in ~1.8 s for 50 stocks |
| 15:30 | close | Bars persisted; tonight's refresh turns today into tomorrow's "yesterday" |

- **Backfill / warm-up:** `smartapi_feed backfill --interval 5m --days 1100` pulls ~3 years of 5-min candles (100 days per request, ≤40 requests/min) into `data/raw/smartapi/5m/`. It uses the same raw schema as the Yahoo files, so `run_clean` and every feature runs unchanged; this is the zero-refactor path for the multi-year Track B dataset. If the stream starts late, the same call fills today's missed bars.
- **SmartAPI facts used:**
  - Candle intervals 1m…1d. Max days per request: 1m 30, 5m 100, 1h 400, 1d 2000.
  - Candle rate limit: 2/s, 40/min, 2000/h.
  - WebSocket: up to 3 connections, 1000 subscriptions per session, `ping` every 30 s, prices in paise.
  - Token lookup via the public scrip-master JSON.
  - Login is client code + PIN + TOTP, read from environment variables (never in code). Since 1 Apr 2026 broker APIs also need a registered static IP (SEBI retail-algo framework).
- **Repos analysed:**
  - **angel-one/smartapi-python:** official SDK (`SmartConnect`, `SmartWebSocketV2`); used directly.
  - **marketcalls/openalgo:** broker-agnostic layer with a unified WebSocket proxy on port 8765 and REST `history()`. Its Historify module stores candles in DuckDB. Worth adopting if you later want to swap brokers (Angel/Zerodha/Upstox) without touching the feature code: point `smartapi_feed` at OpenAlgo instead.
  - **marketcalls/proxy-websockets:** a SmartAPI-only WebSocket fan-out; useful if several processes need the same ticks (Angel allows only 3 connections).
  - **Marketcalls' ClickHouse tick-storage guide:** the pattern for recording raw ticks/depth from day 1 (order-book history isn't available free).

  The design above takes the parts that matter for correctness (the cumulative-volume bar builder, the pre-market context freeze, one feature code path) and keeps the broker behind a thin adapter.

### EMA 50 and Fibonacci (your friend's question)
- **EMA 50 was already in, and now it's explicit:**
  - `dist_ema50`: distance from EMA 50, in % and ranked across stocks.
  - `ema50_slope_5d`: is the EMA 50 itself rising?
  - `above_ema50`.
  - The EMA 20/50 cross state and days since the cross.
  - Nifty's own distance from its EMA 50 (`mkt_dist_ema50`) as a market-trend filter.

  These describe trend; the model decides how much weight to give them per setup (e.g. take ORB longs only above a rising EMA 50).
- **Fibonacci added (G7):**
  - For the last 20 and 60 sessions the pipeline finds the swing high/low, works out the swing direction from which came first, and stores the 23.6/38.2/50/61.8/78.6% retracement prices.
  - It also stores the position inside the swing (0 = swing low, 1 = swing high), the nearest Fib level and the distance to it in ATRs.
  - Live, every 5-min bar carries its distance to each Fib level (`i_d_fib*`), next to the pivots/CPR/Camarilla and swing "bases".

  In the audit, Fib distances from the 60-day swing ranked among the stronger intraday 1-hour signals. They are kept as features, and the model, not a fixed rule, decides whether a 61.8% touch matters in the current regime.
- **"Base" = swing support/resistance + touch count:**
  - Swing highs and lows are confirmed only 3 bars later, so no look-ahead.
  - Points within 0.5 ATR are clustered.
  - The number of touches is the strength of the base.

Sources: [SmartAPI Historical API](https://smartapi.angelone.in/docs/Historical) · [SmartAPI WebSocket 2.0](https://smartapi.angelone.in/docs/WebSocket2) · [SmartAPI rate limits](https://smartapi.angelone.in/docs/RateLimit) · [SmartAPI instruments](https://smartapi.angelone.in/docs/Instruments) · [angel-one/smartapi-python](https://github.com/angel-one/smartapi-python) · [OpenAlgo README](https://raw.githubusercontent.com/marketcalls/openalgo/main/README.md) · [OpenAlgo Historify](https://docs.openalgo.in/new-features/historify) · [Marketcalls: SmartAPI historical data](https://www.marketcalls.in/datafeed/how-to-fetch-historical-stock-market-data-using-smartapi-python-library-angelone-trading-account.html) · [Marketcalls: ticks into ClickHouse](https://www.marketcalls.in/python/storing-websocket-stock-market-data-in-clickhouse-using-python-a-comprehensive-guide.html) · [SEBI algo framework timeline](https://exchangecirculars.com/circulars/sebi/2025/sebi-2025-09-30-d568daa55c373ea8-extension-of-timeline-for-implementation-of-sebi-circular-dated-february-04-2025/) · [NSE circular on static IP](https://nsearchives.nseindia.com/content/circulars/INSP77559.pdf)

---

## Part 2D: Modeling, backtesting & validation layer (built Dec 2026)

**The idea in one line:** your friend's rules propose trades, and the model only decides *which of those to take and how big* (meta-labeling). It never invents a direction on its own.

```
Track B 5-min rows ─► 4 primary strategies ─► candidate trades (stop, target, side)
                       │
                       ▼
        triple-barrier labels on the real future path, net of Zerodha costs + slippage
                       │
                       ▼
  events table ─► purged walk-forward / CPCV ─► logistic vs LightGBM (pooled / per family)
                       │
                       ▼
     calibration ─► separate long / short thresholds ─► bet size ─► portfolio backtest
                       │
                       ▼
       models/<run_id>/bundle.pkl ─► LiveScorer: signal + probability + quantity + top-3 reasons
```

### Phase 5: primary strategies (`src/strategy/`, all thresholds in `configs/model.yaml`)
| id | rule | stop |
|---|---|---|
| `orb15` / `orb30` | First 5-min close above or below the 15/30-minute opening range, 09:30/09:45 to 11:30, on the VWAP side, range ≤ 1 ATR | Opposite side of the range |
| `vwap_pb` | Trend on one side of a sloping VWAP (≥ 4 of the last 6 bars) → pullback to within 0.1 ATR of VWAP → strong close back in the trend on ≥ average same-slot volume | Pullback swing low/high − 0.05 ATR |
| `lvl_bo` | Close crosses yesterday's high/low, the 2-day or 5-day extreme, a swing "base" (≥ 2 touches) or Fib 61.8/38.2, on ≥ 1.5× same-slot volume, at most 0.3 ATR past the level | Back inside the level − 0.1 ATR |

Shared rules for all four strategies:
- Every stop is kept between 0.10 and 0.75 ATR.
- At most one signal per stock, day, strategy and side.
- Only closed, usable bars count.
- The same code runs offline on years of history and live on "today so far".

### Phase 6: labels (`src/labels/triple_barrier.py`)
- **Entry** is the *next* bar's open, never the signal bar's close. A signal is dropped if:
  - no next bar exists, or
  - it is too late in the day, or
  - the next bar opens already through the stop.
- **Barriers:**
  - The structural stop.
  - A target of 1.5R.
  - A hard exit at the close of the bar ending **15:10**.
- **Worst-case rules:**
  - If one bar touches both stop and target, it counts as a stop.
  - A bar that opens beyond the stop fills at that worse open.
- **Label:** y = 1 only if the trade made money **after all charges and slippage**.

### Phase 7: costs and backtest (`src/backtest/`)
- **Charges** (2026 rates, checked on zerodha.com and angelone.in):
  - Brokerage per leg, STT 0.025% on the sell side, NSE 0.00297% + IPFT 0.0001%, SEBI ₹10/crore, stamp 0.003% on the buy side, GST 18%.
  - The calculator's rounding is copied (STT and stamp to the whole rupee).
- **Calculator parity:** results match Zerodha's own calculator to the paisa on 4 trades, long and short (`tests/test_costs.py`). The ₹200.62 example is exact.
- **Slippage:** 3 bps per leg plus 5% of the fill bar's range, stress-tested at 2× and 3×.
- **Portfolio rules:**
  - Starting capital ₹2,00,000 at 1× leverage.
  - 0.75% risk per trade × the bet size.
  - At most 5 positions, at most 2 per sector, at most 10 trades a day.
  - A −2% day halts new entries.
  - Corporate-action ex-dates, broken bar paths and freak entry bars are blocked.
  - Simultaneous signals are filled in order of expected value.
- **Metrics:**
  - CAGR, Sharpe/Sortino/Calmar, drawdown and its length, profit factor, expectancy in ₹ and in R, and cost drag.
  - Splits by side, strategy, year and VIX regime.
  - PSR, DSR (using the honest trial count from `reports/experiment_registry.jsonl`) and PBO.

### Phase 8: meta-model (`src/model/`)
- **Sample weights:** average uniqueness of overlapping trades across all 50 stocks (AFML ch. 4), with a mild time decay.
- **Validation:**
  - The last 20% of days are a **locked holdout**, scored once.
  - Purged, expanding walk-forward folds on the rest.
  - CPCV(6, 2): 15 splits giving 5 full out-of-sample paths.
  - A 5-day embargo after test blocks.
- **Inside every fold, on training rows only:**
  - Winsorising and imputation.
  - Collinearity pruning (|ρ| > 0.9; the feature with the higher in-fold IC is kept).
  - Category vocabularies.
  - Early stopping, calibration and the long/short thresholds come from an inner slice at the end of the training fold. The test fold is never used for any choice.
- **Model ladder on identical folds:**
  - L0: take every signal.
  - L1: L2-logistic.
  - L2: heavily regularised LightGBM, random search; every configuration is logged as a trial.
  - L3: pooled model vs. one model per family (ORB / VWAP / level).
- **Diagnostics:** feature-group ablation, a symbol-ID memorisation test, clustered MDA plus TreeSHAP, a calibration comparison (Platt vs isotonic) and a bet-sizing comparison (binary / sigmoid / Kelly).
- **Live bundle:** `models/<run_id>/bundle.pkl` plus a manifest (feature list, thresholds, config SHA-256). `LiveScorer` prints each signal with its probability, ₹ quantity and top-3 reason codes for your friend to review. **It never places an order.**

### Phase 9: tests (all must pass; `pytest -q`)
| test | what it proves |
|---|---|
| `test_costs` | Exact Zerodha calculator parity, long and short; Angel One min/cap |
| `test_triple_barrier` | t+1 open entry; tie → stop; gap fills; 15:10 exit; future/past perturbation doesn't change labels; real events enter at the next open |
| `test_purged_cv` | No train/test label-interval overlap; embargo respected; CPCV paths valid |
| `test_null_baselines` | Shuffled labels → AUC ≈ 0.50 and no selection edge; a planted leak *is* caught (positive control) |
| `test_inference_parity` | Bar-by-bar live replay = offline: same signals, same probabilities/sizes within 1e-9 |

### Where I deliberately changed the spec (judgement calls)
- **Null test:** "shuffled model must lose money" is not a valid leak test, because a random filter of a profitable strategy still profits. It now checks:
  - AUC ≈ 0.5.
  - The taken trades are not better than all trades.
  - A planted-leak positive control is caught.
- **Thresholds and calibration** come from each training fold's own last days, not from the test fold. This is the only way to "tune on OOS" without touching the test data.
- **Directional features are flipped by side.** For example, "distance above VWAP" becomes "distance in the trade's favour", so one pooled model treats longs and shorts consistently. It's a fixed per-row transform, identical live.
- **Allowlist of features:** only Track B columns plus event features can enter the model. This was added after a smoke run caught the sample-weight column leaking into the features.
- **TreeSHAP comes from LightGBM's built-in `pred_contrib`.** It's exact and fast, and the live bundle needs no `shap` package.
- **Leverage stays 1×** as you asked. With 0.75% risk and stops near 0.5% of price, one trade can need most of the capital, so the portfolio is capital-bound. MIS (~5×) is one config value (`backtest.leverage`).

### Result on 3 years of SmartAPI data (run 7 Dec 2026, `models/20261207-193716`)
Data: Angel One 5-min candles for all 50 stocks + 13 indices, 4 Dec 2023 → 7 Dec 2026 (747 trading days, 3.49 M bars). Small gaps: SBILIFE has no candles Nov 2025–Feb 2026 at Angel, ETERNAL starts Mar 2024, JIOFIN misses 2 days. Full numbers are in `reports/model_report.md`. In plain words:

| what | result |
|---|---|
| Candidate trades | 110,068 over 743 sessions (ORB-15 31,087 · ORB-30 25,375 · VWAP 38,243 · level 15,363) |
| Raw rules | Before costs every rule makes only **+1 to +2 bps** per trade. The round trip costs **~17 bps** on ₹1 lakh, so every rule nets **−15 to −17 bps**. Win rate after costs is 38–42%. |
| Long vs short | Almost no difference now (gross +2.0 bps short vs +1.6 long). The 60-day "shorts are better" pattern didn't hold up. |
| Model skill (out-of-fold AUC) | 0.512 to 0.514 for every model, which is **barely better than a coin flip** |
| Walk-forward portfolio, 580 days, ₹2 L capital | Take-all −₹1.76 L · logistic −₹1.40 L · LightGBM −₹1.22 L · per-family −₹1.77 L. Costs paid (₹1.3–1.9 L) exceed all gross profit (≈ ₹10k). |
| CPCV, 5 paths | Model Sharpe −2.0 to −7.5 (take-all −6.3). The model loses *less* than taking everything, but it still loses on every path. |
| Overfitting checks | PSR 0.00, DSR 0.00, PBO 0.59 (35 trials logged) |
| Locked holdout, last 148 days | Take-all −₹74k · production model **+₹1.2k on 71 trades** (the signals it took averaged −19 bps; with 71 trades this is luck, not edge) |
| Slippage stress | The model goes from −₹1.22 L (1×) to −₹1.52 L (2×) to −₹1.71 L (3×) |
| What the model leans on | Last night's S&P 500 move, USD/INR, breadth, Camarilla L3, put-call ratio. Every effect is tiny. |

**Verdict:**
- The 3-year test confirms the 60-day prototype: **these four intraday rules have no edge after costs.** There is a real but very small move in the trade's favour (~2 bps), and costs are ~8× bigger.
- The model is honest: it cannot pick winners well enough (AUC 0.51) to fix that. It only loses more slowly than taking every signal.
- As they stand, these rules lose money in every test (walk-forward, all 5 CPCV paths, 2× and 3× slippage). The holdout's +₹1.2k is noise.
- What could actually change the result (to test next, in order):
  1. **Fewer, bigger trades.** Costs are a fixed ~17 bps per round trip, so the target move has to be much larger. Try holding to the close only, wider targets (2–3R), or multi-day swing trades where 17 bps is small next to a 2–5% move.
  2. **Cheaper execution.** Zero-brokerage plans and limit orders instead of market orders cut costs; slippage is assumed at 3 bps per leg.
  3. **Different signal families** (news/events layer, F&O positioning) instead of more features on the same four rules. The ablation shows extra feature groups don't help these rules.

The earlier 60-day prototype gave the same picture (all rules net negative, AUC 0.50–0.51, DSR 0.01). It is kept in the experiment log.

### Commands
```
.venv\Scripts\python -m src.run_all --train      # data → events → model ladder → bundle → reports → all tests
.venv\Scripts\python -m src.model.train --fast   # quick smoke run (separate trial log)
```
The 3-year backfill is done (Dec 2026). Nightly, `smartapi_feed backfill --interval 5m` adds only the new bars; re-run `src.run_all --train` after changing any strategy or cost setting.

---

## Part 2E: Nifty-index trader's assistant (built Dec 2026)

**Why:** the trader trades the **Nifty 50 index as a whole** (options or futures, his choice per trade), holds intraday and sometimes 1–5 days, and has a job. The system watches the market for him and tells him what is happening; **he places every order himself**.

### What the system will do each day
| Time (IST) | System | Trader gets (Telegram + dashboard) |
|---|---|---|
| 08:15–09:05 | refresh global/VIX/F&O, build levels | **Morning kit**: global cues, VIX, PCR/OI walls, expiry, levels, expected range |
| 09:15–15:30 | stream Nifty + 50 stocks + VIX, score rules | **Signal card** (entry zone, stop, targets, reasons), then entry/target/stop/time-exit updates |
| any time | monitors | **Immediate alerts**: sharp move, VIX spike, key level broken, feed down |
| 15:35–15:45 | save the day, update journal | **End-of-day report**: every signal's outcome and why it worked or failed |
| 18:45 / Saturday | nightly data refresh / weekly retrain | weekly scorecard: live vs backtest |

Reports are fixed plain-English templates (free, no AI). It runs on the laptop first, then moves to a free server.

### Built so far
- **Notifications** (`src/notify/`): Telegram bot with de-duplication, rate limit, quiet hours, `/mute`, `/status`, `/levels`, `/today`, and Took/Skipped buttons. Every message is also saved to `data/live/<date>/outbox.jsonl`. A dry-run mode needs no Telegram.
- **Index features** (`src/features/index_intraday.py`, "Track N"):
  - Index bars have no volume, so the 50 stocks' rupee turnover stands in for it (session VWAP and volume rules work).
  - Intraday breadth (% of stocks above their VWAP), heavyweights' move, VIX and BankNifty moves.
  - The index's own pivots, CPR, Camarilla, Fibonacci and days to expiry.
- **8 index rules:** ORB-15/30, VWAP pullback, level breakout, level rejection, gap-and-go, gap-fill and opening drive.
- **Five payoff profiles** (target 0.5R / 1R / 1.5R / 2R / hold to 15:10).
- **F&O costs exact to Zerodha's calculator** (Budget-2026 STT: futures 0.05%, options 0.15% of premium). One lot of Nifty futures costs about ₹990 per round trip, which is **~15–16 index points including slippage**.
- **Clean-up:**
  - The live stream now always stops after 15:30 and reconnects if it drops.
  - Nightly runs refresh Yahoo daily and global data.
  - NSE holiday calendar and next-expiry lookup.
  - `backfill --since/--probe` to extend index history.

### Decision point 1: do the index rules make money on their own? (`reports/index_rules_study.md`)
Re-run on **10 years** of Nifty 5-minute data (Jan 2016 – Dec 2026, after the `--since 2016` backfill).
- **Data:** 13,975 signals; dev period Jan 2016 – Sep 2024 (10,141 trades), holdout Oct 2024 onward (locked).
- **Before costs:** all rules together make **+0.2 to +3.7 points** per trade, which is essentially zero.
- **After costs (~16 points):** every rule and profile loses **7–12 points** per trade on average. Option buying (approximate) loses too.
- **Win rate vs profit:** with a 1R target the rules win 46% but need 62% to break even. With a 0.5R target they win 41% and need 67%.
- **No combination passes**, so the holdout stays closed.

### Multi-day holds (`reports/index_swing_study.md`)
- **Data:** Nifty daily 2008–2026; 6 rules × 3/5/10-day holds = 18 tries; futures costs.
- **Nothing passes** (needs positive at 2× slippage, t > 2 and beating "buy every day").
- **Best looking:**
  - 20-day breakout long, 10 days: +22 pts/trade, t = 1.0.
  - Pullback long, 10 days: +12 pts/trade, t = 0.6.
  - With 18 tries, a lucky best row would reach t ≈ 2.4, so these are noise.
- The earlier "+80 points" preview did not survive a proper dev/holdout split.

### Decision point 2: can a model pick the good signals? (`reports/index_model_report.md`) — **NO_GO**
- **Model:** small logistic model, 25 hand-picked features plus the rule name, walk-forward on the dev period, each fold choosing its own cut-off.
- **Picks:** 854 trades, wins 50% but needs 58%, so **−6.9 points/trade** after costs.
- **Checks:**
  - 0% of CPCV paths positive.
  - Deflated Sharpe 0.00.
  - The best plain rule (gap-and-go) is worse: −12.7 points.
- **Gates** (`src/model/gates.py`: ≥150 trades, positive at 2× slippage, ≥70% CPCV paths positive, DSR ≥ 0.95, PBO ≤ 0.3, holdout ≥ 0.5× dev):
  - Status is saved to `models/index/gate_status.json`.
  - Every buy/sell alert reads it, so alerts are tagged **PAPER** automatically until a weekly re-check says GO.

### Built in this round (all runs on the laptop)
- **Morning kit** (`src/reports/premarket.py`). Contents:
  - Global cues and VIX with its 1-year percentile.
  - Expected move from VIX and ATR.
  - Put/call ratio, futures OI build-up and OI walls.
  - Expiry and events (`configs/events.yaml`).
  - Levels table (pivots, CPR, Camarilla, previous/5-day high-low, swing levels).

  Every hint shows its measured history:
  - "Up" bias days closed up 59% of the time vs 53% for all days (includes the opening gap).
  - Narrow vs wide CPR makes **no** difference to the day's range (0.93 vs 0.94× ATR), and the kit says so.
- **Signal card** (`src/reports/signal_card.py`, text in `configs/reasons.yaml`). Contents:
  - Entry, "don't chase beyond", stop, target, stretch target, exit time.
  - ATM option estimate.
  - The rule's history (win %, break-even %, points after costs, how often the stretch target was reached).
  - 2 reasons for and 1 against.
  - Took / Skipped / Exited buttons.
- **Live monitors** (`src/ops/monitors.py`, thresholds in `configs/ops.yaml`):
  - Opening gap, sharp 5-minute move, big day (1× and 1.5× ATR from the open).
  - VIX spike.
  - Key levels crossed (once per level and direction; levels crossed together go in one message).
  - Feed stale and missing stocks (sent to you, not the trader).
- **Trade tracker** (`src/ops/tracker.py`): Entry → Target / Stop / Time-exit messages. It uses the same code as the backtest labels; the test checks they match on real trades.
- **End-of-day report** (`src/reports/eod.py`):
  - Day type and range.
  - Every signal (including ones not sent) with outcome and a fixed "why" checklist: false breakout, both barriers in one bar, nearly worked, turned at a level, VIX up, breadth or BankNifty against, no follow-through.
  - Rows are appended to `data/ops/journal.parquet`.
- **Daemon** (`src/ops/daemon.py`, `jobs.py`, `state.py`, `clock.py`, `live_index.py`). One command runs the day:

  | Time | Job |
  |---|---|
  | 08:15 | Build the kit |
  | 09:05 | Send the kit and start the stream |
  | 15:31 | Stream stops |
  | 15:35 | Close |
  | 15:45 | EOD report |
  | 18:45 | Nightly data refresh |
  | Saturday | Re-check the model gates |

  - Restart-safe job states and a single-instance lock.
  - The stream is restarted (with an alert to you) if its heartbeat stops for 60 s.
  - At most 3 signal cards a day, one open at a time.
- **Replay** (`python -m src.ops.daemon replay --date 2026-12-04`) runs a past day through the exact live path, with no Telegram. On 4 Dec it:
  - rebuilt all 123 feature columns identically to the offline data;
  - produced the same 10 signals;
  - sent the kit, 3 cards, tracker updates and the EOD;
  - sent nothing new on a second run.
- **Tests:** 53 pass (new: gates, tracker = labeller, monitors, card length, full-day replay).

### Added in the next round
- **Dashboard** (`src/dashboard/`):
  - Run with `.venv\Scripts\python -m streamlit run src/dashboard/app.py` and open http://localhost:8501.
  - Read-only; asks for a password if `DASHBOARD_PASSWORD` is set in `.env`.
  - Pages:
    - **Today:** price chart with levels and signals, stocks-rising chart, VIX chart, signal cards with "why", alert list.
    - **Morning kit:** levels table, world markets, F&O, day bias with its track record.
    - **Signals & results:** running total after costs, how signals ended, full table.
    - **Reports:** EOD and weekly scorecard.
    - **10-year test:** points before and after costs per strategy, won % vs needed %.
    - **System health:** jobs, data freshness, settings.
    - **Learn the words:** a glossary for beginners.
  - A "Practice replays" switch shows past days replayed through the live code.
  - It refreshes itself every 30 s during market hours.
- **Weekly scorecard** (`src/reports/weekly.py`, sent on Saturdays). It shows:
  - the week's signals: win %, points before and after costs;
  - the backtest's expected win % with a 95% range, flagging when live results fall outside it;
  - the trader's Took/Skipped buttons and how those trades went;
  - feed uptime.
- **Live-feed hardening:**
  - Each 5-minute bar is scored 3 s after it closes, so slower stocks' bars are included.
  - The heartbeat file shows "closed" after the session.
  - Replays keep their own journal, so they never mix with real results.
- **New tests:**
  - Broker-style ticks give identical features and signals to the offline data.
  - The feed stops by itself at the close.
  - Holiday calendar and weekly-scorecard maths.

### Next
Superseded by Part 2F: the rules above no longer send cards; a trained model does.

Until a rule or model passes the gates, buy/sell alerts are marked **PAPER**; the morning kit, levels and market alerts are useful regardless.

---

## Part 2F: Model-driven signals (built 8 Dec 2026) — **NO_GO, cards stay PAPER**

**Why:** until now, the BUY/SELL cards came from the 8 rules in Part 2E. The trader asked for a trained model instead. It reads every 5-minute candle together with the day so far and the previous days, then decides BUY, SELL or nothing. The card looks the same as before.

The rules no longer trigger anything. They are now just input columns (0 / +1 / −1) that the model may use or ignore.

### What the research said before building
| Source | What it says | What we took |
|---|---|---|
| López de Prado, *Advances in Financial ML* (triple barrier, purged CV, CPCV, deflated Sharpe, PBO) | Label each bar by what comes first: stop, target or time. Test with purged folds so the future never leaks in | Labels, testing and gates |
| freqtrade FreqAI (open source, 57k★) | Use the same inputs on 5m, 15m and 1h candles. Refuse to predict on days unlike the training data | Multi-timeframe inputs, "unusual day" filter |
| Microsoft Qlib benchmarks; Grinsztajn et al. 2022 | Gradient-boosted trees beat LSTM and Transformer models on this kind of table | LightGBM, not deep learning |
| Huddleston et al. 2023; Gao et al. 2018 | The last moves of the index's stocks, and the first 30 minutes, carry a little information | Breadth changes, first-30-min return |
| Candlestick studies (Marshall 2006, Duvinage 2013) | Patterns alone don't make money after costs | Patterns are inputs only |
| Published 5-min index models (a NIFTY model with AUC 0.52; a 944-day MNQ futures study) | Direction accuracy is 50–54%; no credible edge after costs | Realistic expectations, strict gates |

I found no trustworthy open-source NIFTY intraday ML project to copy.

### How it works (every 5-minute bar, 09:25–14:30)
1. **Inputs** (185 columns, "Track M": `src/features/bar_features.py`, `candles.py`):
   - Everything in Track N: levels, VWAP, opening range, breadth, VIX, F&O, global cues and previous days.
   - The same indicators on 5-min, 15-min and 1-hour candles: returns, RSI, EMA distance and slope, ADX, higher highs / lower lows, position in range. Only *finished* 15m and 1h candles are used, so there is no peeking.
   - 11 candlestick patterns, plus "reversal candle at a key level".
   - The old 8 rules as on/off columns.
   - Changes over 5 and 15 minutes in stocks rising, stocks above VWAP, heavyweights and VIX.
   - Calendar: day of week, minutes to close, days to expiry, and the Tuesday-expiry era.
2. **Two models** (`src/model/bar_model.py`). LightGBM asks "would a BUY here win after costs?" and "would a SELL here win after costs?". Both are tightly restrained (15 leaves, ≥300 bars per leaf) so they can't memorise the past.
3. **Decision.** The same code runs offline and live. It signals only if all of these hold:
   - the score clears the break-even win rate (about 70%);
   - only one side qualifies;
   - at least 30 minutes have passed since the last signal on the same side;
   - there have been at most 4 signals today;
   - today doesn't look unlike the training days.
4. **Card.** The same layout as before, plus:
   - the model's score;
   - a **reality check** line showing what its past signals really did;
   - the 3 inputs that pushed the score most (TreeSHAP), plus 1 against, in plain English.

### What "win" means (`src/labels/bar_labels.py`)
- **Entry:** the next bar's open.
- **Stop:** k × the daily ATR, with k = 0.10, 0.15 or 0.20 (about 30–65 pts).
- **Target:** 1, 1.5 or 2 × the risk.
- **Exit:** at 15:10, or after 3 hours.
- **Stop and target in the same bar:** counts as a loss. These are the same rules as the live trade tracker, and a test checks they match exactly.
- **Money:** judged as **buying one lot of the ATM option**, the trader's instrument. The premium comes from VIX and days to expiry, with delta 0.5, time decay, all charges and slippage. Checked against real NSE closing premiums since Jul 2024: within ±10% at 1–3 days to expiry and about 15% high at 4–8 days (slightly pessimistic).

### Testing (no peeking)
- **Periods:** dev runs Jan 2016 – Oct 2024. The holdout (after 3 Oct 2024) stays locked unless everything else passes.
- **Walk-forward:** train on the past only, test on the next block, and leave a gap so trades can't overlap.
- **9 stop/target choices tried:** the best is picked on dev, and every try counts against it (deflated Sharpe).
- **Shuffled-outcome test:** the same model trained on scrambled answers shows what luck looks like.

### Result (run `20261208-162849`, full report `reports/index_bar_model_report.md`) — **NO_GO**
Chosen profile: stop 0.10 × ATR (about 32 pts), target 1 × risk.

| | Model (out of sample) | Same model on shuffled answers |
|---|---|---|
| Signals | 275 (one every ~6 days) | 46 |
| Won | 61% | 46% |
| Needed to break even | 70.5% | 72% |
| Average win / loss, 1 lot | ₹247 / ₹591 | – |
| Net per trade, 1 lot ATM option | **−₹79** | −₹364 |
| Net at double slippage | −₹145 | – |
| Net if done in futures | −₹400 | – |

- **It does find something real:** 61% wins vs 46% by luck. On average the move goes its way by about 3 index points more than chance.
- **It still loses money:** one lot of an ATM option costs more than that in charges, spread and time decay.
- **Gates:**
  - 4 of 5 independent test paths lose money, and the deflated Sharpe is 0.00.
  - Failed: positive at 2× slippage, CPCV and DSR. The holdout was not opened.
- **The scores are over-confident:** when it says 73% it wins 61%. The card shows both numbers.
- **How often it would fire live:**
  - The final model clears its cut-off only rarely: 3 signals in 2023, 1 in 2024, 1 in 2025 and 3 so far in 2026. Expect a card every few months, not every day.
  - Why: its calibration step turns scores into a few fixed levels, and only a handful of bars a year land above 70%.
  - The 3 from 2026, for illustration only (three trades prove nothing):
    - 21 Jan BUY hit its stop: −₹862.
    - 29 Sep BUY hit its target: +₹355.
    - 6 Nov SELL hit its target: +₹821.

### Two books: Telegram follows the trader's taps (`src/ops/books.py`)
| Trader taps | What happens next |
|---|---|
| Skipped | Slot free: the next signal is sent |
| Took it | Slot busy: later signals are held ("you're in a trade") and not sent |
| Exited | Slot free again |
| Took it, then stop / target / time exit | Slot frees itself; Telegram says "Your trade hit its target/stop … You're free for the next signal" |
| No tap before the next signal | The earlier card counts as Skipped ("No tap") |

- **Trade updates** (entry, stop, target) are sent only for cards he took.
- **After a tap,** the card is edited to show his decision. The buttons stay, so he can change his mind; the last tap wins.
- **System's paper book:** every model signal, sent or held, is followed to its end. It is shown separately on the dashboard and in the EOD and weekly reports.
- **Restart-safe:** if the stream restarts mid-day, it silently replays today's saved bars and taps, then carries on.
- **Not captured yet:** what he bought (strike, lots, expiry). You chose "Not now".

### Example card (real signal, 6 Nov 2026, scored by the final model)
```
🧪 PAPER · 🔴 NIFTY SELL — model signal · 10:50

Model score: 100% (needs 70% wins to break even)
Reality check: its 229 past SELL signals, on days it never trained on, won 61% · avg ₹-86 per trade (1 lot options, after costs)

Entry: 24,635 (don't chase beyond 24,627)
Stop: 24,667 (32 pts)
Target: 24,603 (+32 pts) · stretch 24,571
Exit by: 13:50 if neither is hit
Option idea: 24650 PE ≈ ₹154 premium; stop ≈ ₹138, target ≈ ₹170 (rough)

Why (what the model looked at — not a promise)
✅ Price 1,730 pts above the 5-day low
✅ VIX is rising (10.0% since open): nervous market
✅ Time of day (10:50)
⚠️ 1-hour trend up (fast average above slow)

Paper signal: the model has not passed its money tests. Watch it, don't trade it.
```

### Files
| File | What it does |
|---|---|
| `src/features/bar_features.py`, `candles.py` | Track M inputs |
| `src/labels/bar_labels.py` | Per-bar BUY/SELL outcomes for 9 profiles, in option and futures money |
| `src/model/bar_model.py` | Training, walk-forward, gates, report |
| `src/model/bar_scorer.py` | Live scoring |
| `src/reports/model_reasons.py`, `signal_card.build_model_card` | Plain-English "Why" and the card |
| `src/ops/books.py` | The trader's book |
| `src/ops/live_index.py` | Model signals and both books, live and in replay |
| `src/notify/bot.py` | Edits the card after a tap |

**New tests:** labels = live tracker; inputs don't change when future bars are removed; 1h/15m candles finished only; candle patterns; every tap scenario; card layout; live replay = offline scores. The whole suite passes.

### Commands
Retrain, report and gate (about 5 minutes):
```powershell
.venv\Scripts\python.exe -m src.model.bar_model --config index.yaml
```
Replay a past day with no Telegram:
```powershell
.venv\Scripts\python.exe -m src.ops.daemon replay --date 2026-11-06 --notify dry
```
Run the tests:
```powershell
.venv\Scripts\python.exe -m pytest -q
```

### Next
1. **Longer holds and a softer calibration were tried next:** see Part 2G.
2. **Position capture** (strike, lots, expiry), when you want it.
3. **Deployment** (free server) once laptop runs are clean.

---

## Part 2G: Frequency study, 1–2 trades a day, BUYING options (8 Dec 2026) — **NO_GO (decay measured)**

> Selling the option instead passes every gate: see Part 2H.

**The ask:** a model that reads 5-minute candles and gives at least 1–2 trades a day. 6–7 winners out of 10 is fine, as long as the trades make money.

### Checked first, with plain maths
- One 5-minute Nifty candle moves about 9–12 points. One option round trip (charges + spread + decay) costs ₹300–500, i.e. 10–15 points. **Predicting the next candle cannot pay**, even at 60% accuracy.
- Bigger moves need fewer wins. With proper option pricing, 80–160 point moves need only about 56–62% wins at 1:1. Those had never been tested.

### What was built
| Piece | What it does |
|---|---|
| Black–Scholes option money (`src/labels/option_pricing.py`) | Prices the option at entry and exit (delta, gamma, time decay, VIX change). Implied vol = ratio × India VIX. The ratio by days to expiry is fitted on NSE bhavcopy ATM closes, Jul 2024–Dec 2026 |
| Check on data it was not fitted on | Premium level within 7.4% (median; 13% for ≤ 7 days to expiry). Next-day change of the same contract: correlation 0.97 vs 0.93 for the old "delta 0.5" estimate. On 120+ point days the old estimate was 17–28 points off; Black–Scholes is 5–6 points off |
| 9 bigger-move setups | Stop 0.25 / 0.35 / 0.5 × daily ATR (about 90 / 125 / 180 points today), target 1 / 1.5 / 2 × stop, held until 15:10. 18 setups in total |
| Trade-rate cut-offs | About 0.5, 1 or 2 signals a day. The cut-off is set on the last quarter of each training window only, never by looking at the test day |
| One open trade at a time | As a single trader would. A signal that arrives while a trade is open is skipped (live does the same) |
| Luck baseline | On each day the model traded: the same number of random entries with a random side (20 draws) |
| Trial ledger (`models/index_m/trials.json`) | Every setup ever tried counts against the result (deflated Sharpe). 108 so far |

Two model types were tried, both fixed before seeing any result:
- `base`: chance of a win after costs;
- `ev`: expected rupees after costs.

### Result (dev days 2016 → Oct 2024, out of fold; holdout never opened)
Best 3 of each type, 1 lot (65) ATM option, one trade at a time:

| Type | Setup | Trades / day | Won | Needed | ₹ / trade | At 2× slippage | In futures | Random entries |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| base | stop 0.35 × ATR, 1:1 | 0.56 | 53.9% | 54.8% | **−41** | −111 | −97 | −368 |
| base | stop 0.2 × ATR, 1:1.5 | 0.46 | 44.9% | 46.5% | −55 | −125 | −287 | −267 |
| base | stop 0.5 × ATR, 1:2 | 1.05 | 41.2% | 42.5% | −82 | −153 | −22 | −320 |
| ev | stop 0.5 × ATR, 1:1.5 | 0.57 | 41.8% | 42.5% | **−42** | −112 | −47 | −312 |
| ev | stop 0.5 × ATR, 1:2 | 0.58 | 40.5% | 41.4% | −53 | −123 | −116 | −282 |
| ev | stop 0.1 × ATR, 1:2 | 1.03 | 39.9% | 42.7% | −54 | −120 | −390 | −193 |

- **The picks are better than chance:** all 108 setups beat random entries, by ₹20–330 per trade. 95 of them beat even the luckiest 5% of random draws.
- **None makes money after costs**, in options or in futures.
- **Finalists** (best 3 of each type, retested on 5 folds plus 5 independent paths): all fail "positive at 2× slippage", "CPCV paths" and "deflated Sharpe".
  - The closest was `ev` stop 0.5 × ATR, 1:1.5: **+₹58 per trade** on the 5-fold test.
  - But it was −₹13 at double slippage, and all 5 independent paths lost money. Not robust.
- **Holdout not opened.** Cards stay PAPER, and the live model is unchanged (run `20261208-162849`).
- Reports: `reports/index_frequency_study.md` (base) and `reports/index_frequency_study_ev.md`.

**Why it fails:** a random option trade held for a few hours loses ₹180–400. Most of that is time decay, as this study prices it. The model's picks are typically ₹110–160 better than random, and about ₹300 better for the best setups: close, but not enough.

### The one assumption we have not measured: decay during market hours
The study charges **one full day of time decay per 6h15m session** (cautious). That is an assumption: our stored option data has only daily closes. Published studies point the other way:
- S&P 500 options (Muravyev & Ni, *Journal of Financial Economics* 2020);
- Nifty options 2017–2020 (*Journal of Futures Markets* 2024).

Both find that option buyers lose overnight and do better during market hours. That suggests premiums lose less value intraday than this study charges.

**How much it matters (report-only, `reports/index_decay_sensitivity.md`).** The base study's exact same trades, with the option money recomputed under three decay assumptions:

| Decay charged per 6h15m session | Setups making money (of 54) | …also at 2× slippage | Best setup | Best: ₹ / trade (2× slippage) | Random entries, ₹ / trade |
|---|---:|---:|---|---:|---:|
| One full day (current, cautious) | 0 | 0 | stop 0.35 × ATR, 1:1, 0.56 / day | −41 (−111) | −313 |
| Where Nifty's variance happens (66% of a day) | 6 | 2 | stop 0.5 × ATR, 1:2, 1.05 / day | +107 (+36) | −242 |
| Clock time (26% of a day) | 29 | 19 | stop 0.5 × ATR, 1:2, 1.05 / day | **+347 (+276)** | −152 |

- **With clock-time decay:** the 180-point stop with a 2× target would have made about ₹350 a trade at about 1 trade a day, on days it never trained on. It wins 46% where 40% is needed, and 71% of months are positive.
- **What these numbers are not:**
  - not a result;
  - not on the trial ledger;
  - no CPCV, deflated Sharpe or holdout was run;
  - they do not pick the clock.
- **What they do show:** whether this model pays depends on one measurable fact about Nifty options.
- **The win rate** of that setup is about 46%, not 6–7 of 10, because a win is twice the size of a loss.

How it will be settled was written down before the table above existed (`reports/index_decay_clock_plan.md`):
- Measure the real intraday decay from NSE's daily option open and last-trade prices.
- Use the measured value. If it is below one full day per session, re-run the whole study under it as one more variant: 54 more trials, the same gates, and the holdout still opened only once.

### Measured (8 Dec 2026): premiums DO lose a full day of value per session
You allowed the download.
- **Data:** 601 daily NSE F&O files (Jul 2024–Dec 2026). From them, 4,800 near-the-money Nifty contract-days with 1–7 days to expiry, on 589 days.

| Decay charged per session | Error predicting the open → close premium change (median, points per contract) | Same, on flat days |
|---|---:|---:|
| **One full day (the study's assumption)** | **+0.5** | +3.0 |
| Two-thirds of a day | +6.0 | +8.7 |
| Clock time | +13.2 | +15.5 |

- **Best fit:** s* = 1.00, i.e. one full day per session.
  - It is stable on busy contracts, on flat days, in 2025 and in 2026; 2024 alone gives 0.84.
  - Recorded in `configs/iv_ratio.json` → `clock`.
- **The cautious assumption was right.** The clock-time profits in the table above are not real, and the NO_GO for buying options stands.
- If anything, buying is slightly worse than estimated: on flat days real premiums lose about 3 points more than the model says.

### Files and commands
| File | What it does |
|---|---|
| `src/labels/option_pricing.py` | Black–Scholes, IV ratio fit, decay-clock fit |
| `src/model/bar_frequency.py` | The study, ledger, report and chart |
| `src/labels/bar_labels.py`, `profiles.py` | Per-setup holding time; option money via Black–Scholes |
| `src/model/bar_scorer.py`, `src/ops/live_index.py` | Live: trade-rate cut-off, one open trade, the setup's exit time |
| `src/reports/signal_card.py` | Card: "Option idea" (strike, premium, premium at stop and at target) |

Run a study variant (about 20 minutes, adds 54 trials):
```powershell
.venv\Scripts\python.exe -m src.model.bar_model --study frequency --variant base
```
Re-measure the intraday decay (download, then fit):
```powershell
.venv\Scripts\python.exe src\data\download_free.py --only fo-ohlc
```
```powershell
.venv\Scripts\python.exe -m src.labels.option_pricing --clock
```

---

## Part 2H: Selling options instead of buying (8 Dec 2026) — **GO**: the model signals drop PAPER

**In one line:** buying options loses because a premium loses a full day of value every session (measured in Part 2G). The seller collects that loss. Selling, priced against real NSE premiums, passes every gate, including the one-time final exam and a real-price check.

### Fixed before any selling number was trusted
| Fix | Problem | Effect |
|---|---|---|
| VIX adjustment | Weekly premiums move more than India VIX. The old pricing was 11% too high at VIX ≤ 12 and 21% too low above 20 | Bias by VIX level is now −8% to +5% on data not used to fit it |
| Decay by days to expiry | One full day per session overstated what a seller earns with 1–2 days left (by 7.4 pts a unit with 1 day left) | Measured shares 0.72, 0.89, 1.02, 1.29, 1.63, 1.04, 1.14 (1–7 days). Real open→last seller profit is now matched within ±2.5 pts in every expiry and VIX bucket |
| VIX data bug | 171 days (Jan–Sep 2016, 1 Mar 2021) stored VIX as 0.15 instead of 15. A stopped-out sold option "lost" only the brokerage | Fixed where the data is loaded (live uses the same function). Features were rebuilt. Buying can only look worse |
| Luck test (deflated Sharpe) | The old hurdle came from the spread of ALL trials' results. Mixing losing buy trials with sell trials made it a daily Sharpe of 0.21 (≈ 3.4 a year), which nothing realistic passes | Now the standard question: could the best of N no-edge trials look this good by luck? For 288 trials that is ≈ 0.07 daily. The old number is still shown. Changed before `sell_v2` ran |

### Results on dev days (2016 → Oct 2024, out of fold)
Every design was written down before it ran (`reports/index_sell_variant_plan.md`, `reports/index_open_sell_plan.md`). All 288 setups ever tried count in the luck test.

| Study | Best setup | Trades/day | Won | ₹/trade | 2× slippage | Paths positive | Luck test | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `sell` (old pricing) | stop 0.5 × ATR, 2:1 | 1.04 | 55.0% | +307 | +237 | 5/5 | old form 0.00 | NO_GO |
| `sell_v2` (fixed pricing, VIX bug still in) | stop 0.5 × ATR, 2:1 | 0.95 | 54.2% | +256 | +186 | 5/5 | 0.56 | NO_GO |
| **`sell_v3`** (VIX bug fixed) | **stop 0.5 × ATR, 2:1, ~1 a day** | 0.98 | 55.0% | **+395** | +325 | 5/5 | **0.956** | **GO_MODEL** |
| **`open_sell` straddle** (no model) | **sell ATM call + put at 09:25, stop 0.5 × ATR per leg, 2:1, out by 15:10** | 1 (not on expiry day) | 72.5% | **+623** | +493 | 5/6 | **1.000** | **GO** (report only, see below) |
| `open_sell`, model picks put or call at 09:25 | stop 0.35 × ATR, 2:1 | 1 | 51.7% | +365 | +300 | — | — | not a finalist; no better than a random pick |

### The final exam (Oct 2024 → Dec 2026, never seen before; opened once per study)
| 1 lot | `sell_v3` model (live) | Straddle, no model |
|---|---:|---:|
| Trades | 538 (1.0 a day) | 422 (every non-expiry day) |
| Won | 57% | 70% |
| ₹/trade, model prices | +450 | +573 |
| **₹/trade, real NSE premiums** | **+550** (437 option trades; the 101 expiry-day trades are futures, +203) | **+580** |
| Total over 27 months | +₹2.42 lakh | +₹2.42 lakh |
| Worst drop from a peak | −₹60.7k | −₹35.6k |
| Worst trade / worst day | −₹16.0k / −₹22.0k | −₹12.1k / −₹12.1k |
| Worst month | −₹34.8k (Nov 2024) | −₹22.9k (Apr 2025) |
| Months positive | 18 of 27 | 24 of 27 |
| Longest losing run | 6 trades | 4 days |

**Real-price check:**
- **How it works:** NSE's daily option files give each contract's real opening and last-traded premium.
  - Each trade is re-priced with the real/model ratio for that contract at the open and at the close.
  - The ratio is interpolated through the day, with the same charges and slippage.
- **Coverage:** 100% of trades.
- **Accuracy:** the model's own prices are reproduced exactly.

### What the money really is (plain)
**Mostly it is the time decay a seller collects between the morning and 15:10, not a forecast of direction.**
- The `sell_v3` model trained on *shuffled* outcomes still made +₹167 a trade.
- At 09:25 the model's put/call pick was no better than a coin.
- The model adds roughly ₹230 a trade over its shuffled twin on dev days.

**It depends on the regime:**
- The straddle lost a little in 2017 and 2018 (low VIX, monthly expiries only). It made money every year from 2019, when weekly options began.
- Below VIX ≈ 11 selling loses.
- The first block of the test (2016–17) was the straddle's only losing one.

**Risks:**
- **Margin:** about ₹2 lakh a lot for one sold option, and more for a straddle. Check the broker's calculator.
- **Gaps:** a gap past the stop costs more than the stop.
- **Rare tail days:** these can exceed anything in the test.
- **The market:** SEBI's study found most individual F&O traders lose money.
- **Not advice:** this is a tested strategy description, not personal advice.

### What changed live
- `models/index/gate_status.json` → **GO_MODEL**: run `20261208-233055`, `sell_v3`, stop 0.5 × ATR, target 2× stop, about 1 signal a day, one trade at a time. **Model cards no longer carry PAPER.**
- `configs/index.yaml`: `option_dir: sell`, `option_time: measured`.
- **Card wording:**
  - "Option idea: SELL 24500 CE ≈ ₹179 premium received; buy it back at ≈ ₹272 if the stop hits, ≈ ₹62 at target";
  - exits use the index levels on the card;
  - margin and gap warning;
  - on expiry day the tested trade is futures.
- **Two books, as you decided earlier (restored 9 Dec 2026):**
  - **The trader's slot follows his taps.** Skipped, no tap by the next signal, or Exited frees it, and the next signal is sent. Took it holds it until his trade's stop, target or 15:10.
  - **The system's own paper book is the tested list:** one trade at a time, every signal followed whatever he taps.
  - **Extra cards** that arrive while the system's paper trade is still open are marked as outside the tested list. In the final exam such extras won 58% and made +₹263 a trade, vs +₹450 for the tested list.
  - **Where they are compared:** the end-of-day report, weekly card and dashboard show both books side by side.
  - **Example:** a dry replay of 6 Nov 2026 sent 3 cards (one extra), and all three hit their stops on a strong up day. Taking every card stacks losses on such days.
- **More cards for the trader (9 Dec 2026, your call: "the trader is the one taking the trade"):**
  - **Why:** the model makes about 3.4 picks a day and the old cap of 4 was reached on 86% of signal days. The "about 1 a day" figure is the tested one-at-a-time list, not the number of picks. On 9 Dec the system started at 10:17 (late), 3 of the 4 picks came before that, so only one card reached Telegram.
  - **Now (your rule, same evening):** the tested list is unchanged: the model's first 4 picks of the day feed the system's paper book. Telegram gets **every** pick the model makes (30-minute gap per side still applies), and the daily limit is **8 trades TAKEN** (Took it, or Took it then Exited). Skipped, untapped and held cards don't count (`trader_max_taken_per_day: 8` in `configs/index.yaml`).
  - **By pick of the day** (final exam): picks 1–4 won 58%, +₹292 a trade; picks 5–8 won 55%, +₹107; **picks 9 and later won 52% and lost ₹79 a trade** (−₹149 if fills are twice as bad). The model went past 8 picks on 289 of 538 days (up to 12 in a day). Cards from the 9th pick carry a warning with these numbers; you chose to receive them.
  - **The honest numbers** (final-exam period, frozen live model, descriptive only):

    | Daily cap | Extra picks a day | Won | ₹ a trade | ₹ at 2× slippage |
    |---|---|---|---|---|
    | 6 | 1.45 | 55% | +131 | +60 |
    | **8 (chosen)** | 2.71 | 55% | **+107** | +37 |
    | no cap | 3.94 | 54% | +49 | −21 |

    Extra picks get weaker through the day (11:00 and 12:00 picks made money, 13:00 and 14:00 lost), so there is no "no cap". Cards beyond the 4th say so, with these numbers: much thinner than the +₹450 of the tested list.
  - On 9 Dec this would have sent 4 more BUY cards (11:15, 11:50, 12:20, 12:50); none reached its stop or target (index +15, −33, −4, −18 pts at 15:10).
- **Fixed on the first live day (9 Dec 2026):**
  - **Late start:** if the system starts after 09:20, it fetches the day's finished candles first; signals from before it was ready go to the paper book only.
  - **Restart:** a silent replay after a restart records a card as sent only if Telegram really got it.
  - **False "feed silent" restart:** on Windows the heartbeat file can be busy for an instant; that one failed read restarted a healthy feed at 13:39. It now keeps the last good reading.
  - **Feed hung after 15:31,** so close and the end-of-day report did not run until 18:52. The feed no longer waits on a stuck connection, and the daemon stops a feed still running 10 minutes after the close.
  - **Duplicate end-of-day message:** the job list was saved from an old copy, so close and EOD ran twice. It now re-reads before saving.
  - **Weekly check:** the Saturday retrain of the old index model writes its own file and can no longer overwrite the selling model's GO status.
- **Checked on 10 Dec 2026: "why only BUY cards?"** (9 Dec: 10 BUY, 1 SELL; 10 Dec: 7 BUY, 1 SELL)
  - **Not a bug in the model or its cut-offs.** Scoring 9 Dec offline with the same model gives the same 10 BUY and 1 SELL. The model forms one view per day: in the final exam (Oct 2024 → Dec 2026) 414 of 492 signal days were one-sided (226 all-BUY, 188 all-SELL, 78 mixed), and BUY was 55% of the tested picks. Its tested results already include this. 17–20 Nov were all-SELL days, 4–10 Dec mostly all-BUY.
  - **But three live-data faults were found and fixed:**
    - **Stale or half-day global data.** The morning job downloaded nothing; the day's context came from the evening download, when last night's US / oil / dollar closes did not exist yet (they are final 02:30–03:30 IST), and Brent, gold, the dollar and US bonds were still trading. 9 Dec used Brent −1.7% for a day that closed +0.95% (it did not change that day's picks). 8 Dec used Friday's Nikkei, Hang Seng and VIX, and that flipped the day: live saw 10 SELL bars, the correct inputs give 19 BUY bars. **10 Dec used Tuesday's US closes, half-day oil and rupee, and no US-bond move: live gave 7 BUY + 1 SELL; the correct inputs give 11 SELL and no BUY.** One at a time, the first correct pick (SELL 09:25) runs to 15:10 for +207 pts, ≈ +₹6,900 on 1 sold lot (estimate), instead of the −₹5,700 stop on the 09:45 BUY. One day is not evidence the model is better; it shows the live inputs were wrong. Training always used the correct closes, so live did not match the test on those days.
      - **Fix:** the 08:15 job now re-downloads the global daily closes and India VIX and rebuilds the day's context (~6 min, before the 09:05 kit; a later start skips it and says so). A daily bar still trading is never saved as a close. The kit shows the date of the US, oil and Asian closes it used, and warns if one is older than the last trading day.
    - **Repeated 5-minute candle.** A tick that arrived late re-opened the 13:50 candle on 10 Dec, so it was emitted twice and the day's table had 8 copies of it. That skews trend inputs (RSI, moving averages) after it, and the report said "82 of 75 bars". **Fix:** late ticks for a closed candle are ignored, and the live session drops any candle it has already seen.
    - **8 Dec only:** trend inputs (RSI, ADX) were blank live because that day's history download was incomplete. Already fixed on 9 Dec (history matched).
  - We did not force a BUY/SELL balance or change any cut-off: that would be untested.
- **Held picks are now visible (10 Dec 2026, your request).** A pick held from you (you are in a trade, or at the 8-taken limit) is journaled and followed on paper, shown on the dashboard under "Held from you" and in the end-of-day report, and announced in Telegram as a short note ("⏸ Held, not a signal"), with no buttons. 10 Dec's 7 held picks were added to that day's journal from the live log.
- **Weekly scorecard:** it now scores model signals on the sold option, as tested. The journal records VIX and days to expiry at the signal and VIX at the exit. Expiry-day signals are scored as futures, as in the study. Before this it scored every signal as futures, which would have mismatched the test.
- **Dry replay of 6 Nov 2026** (no Telegram): 2 SELL cards at 09:25 and 09:55. Both hit their stops on a +494 point trend day. That is what the losing side looks like.
- **The straddle is NOT wired live.**
  - The rule written before its result says `sell_v3` stays the live candidate, and `open_sell` is report-only (choosing by final-exam score would be cherry-picking).
  - On dev days alone the straddle was already stronger (luck test 1.000 vs 0.956, daily Sharpe 0.34 vs 0.11).
  - Switching to it needs its own two-leg card and tracker. It is your call.

### Files and commands
| File | What it does |
|---|---|
| `src/model/bar_frequency.py` | Studies, ledger, luck test (both forms), report |
| `src/model/open_sell.py` | One-trade-a-day study at 09:25 and the real-price check |
| `src/backtest/metrics.py` | `dsr_null` (luck hurdle for N trials) next to the old `dsr` |
| `src/features/index_intraday.py` | `vix_units`: the VIX fraction fix |
| `reports/index_frequency_study_sell_v3.md`, `reports/index_open_sell_study.md` | The two GO reports |

```powershell
.venv\Scripts\python.exe -m src.model.bar_model --study frequency --variant sell_v3 --option-dir sell --option-time measured
```
```powershell
.venv\Scripts\python.exe -m src.model.open_sell
```

---

## Part 3: Own pipeline vs. Kite MCP + ask Claude

**Kite MCP in Claude Desktop**
- Zerodha's official hosted Kite MCP is **read-only except GTT orders**. Claude can read holdings, positions, quotes and history. The open-source version can place orders if you self-host it with your own API key.
- Claude reasons over what it reads in the moment. It has no trained, tested model behind its suggestions. Its answer to the same question can differ between runs, and you can't backtest its past advice.
- A chat round-trip is minutes. Intraday entries are decided within a 5-min candle.
- **Strong at:** explaining setups, checking quantity/risk math, summarising news/results, reviewing your trade journal, writing and debugging your pipeline code.

**Your own ML + agent pipeline**
- Every rule and model has a measured, after-cost track record on years of data before it trades.
- It acts in seconds, the same way every time, and the risk limits are enforced in code.
- **Cost:** a few weeks of build time, ₹500/month for data, a static IP at the live stage.

**Verdict: build the pipeline, and use Claude + Kite MCP as the assistant layer around it.** That means news and results summaries, journal review, and coding help. It doesn't make the entry/exit decisions. The pipeline gives you measurable, repeatable decisions. The MCP gives you fast, conversational access to the same account data. Together they beat either one alone.

Sources: [Zerodha Kite MCP (support)](https://support.zerodha.com/category/trading-and-markets/general-kite/others-kite/articles/connect-zerodha-ai-assistant) · [Kite Connect pricing](https://www.marketcalls.in/fintech/zerodha-makes-trading-api-free-for-personal-use-bundles-historical-data-with-connect-api.html) · [Zerodha charges](https://www.zerodha.com/charges) · [Groww Trade API](https://groww.in/trade-api/docs/python-sdk) · [SEBI algo rules, Zerodha explainer](https://inthemoneybyzerodha.substack.com/p/sebi-algo-trading-changes-april-2026) · [Tradetron SEBI summary](https://tradetron.tech/pages/sebi-algo-trading-rules)

---

## Part 4: Foursight (github.com/h0i5/Foursight) vs this plan

### What Foursight is
An open-source **paper-trading and stock-analysis web app** for NSE (MIT licence, 42 stars, last commit May 2026, live at foursight.harshiyer.in). You get virtual money, then buy/sell 2000+ NSE stocks at live prices and track a virtual portfolio, watchlists, charts, top movers, indices and announcements.

### How its API works (checked in the source code)
- **Frontend:** Next.js 14 + Tailwind + Highcharts. All the code in the repo is this frontend.
- **Backend:** a separate Hono API on Cloudflare Workers (`foursight-backend.harshiyer.workers.dev/api/v1`), with Cloudflare D1 (SQLite) for users and trades and KV for caching. **The backend code isn't public**, so the repo alone can't run end to end.
- **Endpoints the frontend calls:**
  - Market data: `/getStockQuote`, `/getCandles`, `/getOrderBook`, `/getIndices`, `/getMarketCap`, `/getTopMovers`, `/topmovers`, `/announcements`.
  - Paper trading: `/transaction/buyScrip`, `/transaction/sellScrip`, `/transaction/getAccountProfit`, watchlist add/remove.
  - Auth: `/login`, `/register`, Google OAuth, with JWTs in Bearer headers.
- **Where its market data comes from:** not visible in the public code. Its GitHub topics list `cloudflare-browser-rendering`, which suggests the backend scrapes public NSE pages through a headless browser rather than using a licensed broker API. That is my inference, not confirmed. It means no broker account or API key is involved, and it never touches a real demat account.
- **It has no ML, strategy, indicator or backtesting code.** It is a simulator for *manual* trading.

### Foursight or this plan?
They solve different problems, so neither replaces the other:

| | Foursight | This plan |
|---|---|---|
| Goal | Practise manual trades with fake money | Build a measured, automated strategy + ML filter |
| Data | Scraped public quotes (inferred), backend closed | Official Kite Connect feed + years of minute history |
| Strategy / ML | None | Rule setups + LightGBM meta-labelling + purged CV |
| Backtesting | None (forward paper trading only) | Years of history, with full Zerodha cost model |
| Brokerage/tax costs in P&L | Not modelled | Modelled (brokerage, STT, stamp, GST, slippage) |
| Real execution | No | Yes, via Kite Connect (with confirm step) |
| Cost | Free | ~₹500/month data (+ static IP when live) |

**Verdict:** for your goal (an ML model + agent pipeline that trades), **this plan is the right base**. Foursight is still useful in two ways:
1. **Your friend's practice ground during the learning sprint.** They can take manual paper trades on the strategy-pack setups at zero cost while you build the pipeline.
2. **A UI reference.** Its Next.js + Cloudflare Workers + D1 stack is a clean, near-free pattern if you later want a web dashboard for your own pipeline (positions, signals, P&L).

Don't depend on its backend as your data source. It's closed, rate limits are unknown, and scraped NSE data can break without notice.
