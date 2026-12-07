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
1. **One live dry day:** set `NOTIFY_MODE=dry` in `.env` and run `python -m src.ops.daemon run` on a trading day. Messages go only to `data/live/<date>/outbox.jsonl`; watch the dashboard alongside.
2. **One day to your Telegram only** (`NOTIFY_MODE=live`, only your chat ID), then add the trader's chat ID.
3. **Optional pattern pack:** chart and candlestick patterns, RSI divergence and supply/demand zones, run through the same 10-year test.
4. **Deployment** (free server) once the laptop runs are clean.

Until a rule or model passes the gates, buy/sell alerts are marked **PAPER**; the morning kit, levels and market alerts are useful regardless.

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
