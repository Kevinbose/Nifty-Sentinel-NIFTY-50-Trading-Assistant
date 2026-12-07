<div align="center">

# 📈 Nifty Sentinel: NIFTY 50 Trading Assistant

### An end-to-end research & monitoring system for the NIFTY 50 index: it watches the market, alerts, explains, and tells the truth about whether a strategy makes money

*Data pipeline → feature engineering → leak-free ML validation → live tick stream → Telegram alerts → end-of-day "why" reports → dashboard*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-7.2-3F4F75?logo=plotly&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/tests-60%20passing-0aac23)
![Status](https://img.shields.io/badge/signals-PAPER%20only-dc3c3d)
![License](https://img.shields.io/badge/license-MIT-257de0)

<img src="docs/images/today.png" alt="Dashboard - Today page: live Nifty chart with levels, signals, breadth and VIX" width="100%">

</div>

> [!IMPORTANT]
> **Not investment advice. This software never places orders.** Signals are tagged **PAPER** because no strategy has passed the
> profitability gates (see [Results](#-results-the-honest-part)). It is a research and learning tool; a human decides and acts.

---

## 📑 Contents

- [Why this exists](#-why-this-exists)
- [What it does](#-what-it-does)
- [A day with the assistant](#-a-day-with-the-assistant)
- [Architecture](#-architecture)
- [Results (the honest part)](#-results-the-honest-part)
- [How strategies are judged](#-how-strategies-are-judged)
- [Dashboard](#-dashboard)
- [Quick start](#-quick-start)
- [Project structure](#-project-structure)
- [Testing](#-testing)
- [Security & privacy](#-security--privacy)
- [Roadmap](#-roadmap)

---

## 🎯 Why this exists

A part-time trader of the NIFTY 50 index (futures/options, intraday to a few days) used to screenshot charts into a chatbot
to get buy/sell levels, then ask it why trades failed. With a full-time job, he can no longer watch the screen.

This project replaces that loop with a system that:

| Instead of… | The system… |
|---|---|
| Watching the chart all day | Streams every tick 09:15–15:30 and pushes **Telegram alerts** only when something matters |
| Asking a chatbot for levels each morning | Sends a **pre-market kit** at 09:05: global cues, VIX, option OI walls, support/resistance, expected range, day bias |
| "Why did that trade fail?" screenshots | Writes an **end-of-day report** explaining every signal (false breakout, rejected at a level, VIX jump, no follow-through…) |
| Trusting a strategy because it "feels right" | Back-tests it on **10 years of 5-minute data** with realistic costs and statistical gates, and **says so when it doesn't work** |

---

## ✨ What it does

| Module | Highlights |
|---|---|
| **Data pipeline** | Free sources (NSE bhavcopy & F&O archives, Yahoo) + Angel One SmartAPI 5-min history back to 2016. Corporate-action adjustment, session calendar, schema checks, ~4M intraday rows |
| **Feature engineering** | 190+ daily context features, intraday index features ("Track N"): VWAP, opening range, CPR/pivot/Camarilla levels, breadth of the 50 constituents, rupee-turnover proxy volume (the index itself has no volume), VIX & BankNifty moves |
| **Strategies** | 8 rule-based setups: opening-range breakout (15/30 min), VWAP pullback, level breakout & rejection, gap-and-go, gap-fill, opening drive. 6 swing rules (1–10 day holds) |
| **Labelling** | Triple-barrier labels with several payoff profiles (target = ½×, 1×, 1.5×, 2× stop, or hold to close) and MFE/MAE, all in index points |
| **Costs** | Zerodha F&O charges (incl. Budget-2026 STT), slippage, lot size 65; option-buyer approximation from VIX, delta and time decay |
| **ML model** | Regularised logistic meta-model that decides which rule signals to take; walk-forward OOF, purged CV, CPCV |
| **Go/no-go gates** | Deflated Sharpe, PBO, ≥70% CPCV paths positive, profit at 2× slippage, locked holdout, must beat plain rules |
| **Live engine** | SmartAPI WebSocket ticks → 5-min bars → features → signals, verified **bit-identical to the offline pipeline** |
| **Alerts** | Telegram with de-duplication, rate limits, quiet hours, outbox & retry, Took / Skipped / Exited buttons |
| **Reports** | Pre-market kit, signal cards with plain-English reasons, trade tracker, EOD "why" report, weekly scorecard with confidence bands |
| **Ops** | One-command daemon with schedule, retries, heartbeat supervisor, stream auto-restart, idempotent jobs and full-day **replay** |
| **Dashboard** | Beginner-friendly Streamlit site: charts, tables, glossary, system health |

---

## 🕘 A day with the assistant

```mermaid
gantt
    title Trading day (IST)
    dateFormat HH:mm
    axisFormat %H:%M
    section Before open
    Refresh global cues, VIX, F&O      :08:15, 50m
    Morning kit to Telegram            :milestone, 09:05, 0m
    section Market hours
    Live tick stream + signals + alerts :09:05, 386m
    section After close
    Save day, journal                  :15:35, 10m
    End-of-day "why" report            :milestone, 15:45, 0m
    Nightly download, clean, features  :18:45, 60m
```

**Example signal card** (Telegram):

```text
🟢 NIFTY BUY · 15-min range breakout · 09:45            [PAPER]
Entry 25,785–25,795 (don't chase above 25,810)
Stop 25,688 · Target 25,894 · Exit by 15:10
Why:
 • Broke above the first 15 minutes' high
 • 64% of Nifty stocks trading above their VWAP
 • VIX steady (14.9)
History of this setup: wins 47%, needs 57% after costs
[ Took it ]  [ Skipped ]  [ Exited ]
```

Then come follow-ups (`Entry reached` → `🎯 Target` / `🛑 Stop` / `⏰ Time exit`), plus instant heads-ups for sharp moves, VIX
spikes, key levels crossed and feed problems.

---

## 🏗 Architecture

```mermaid
flowchart LR
    subgraph SRC["Data sources"]
        NSE["NSE archives<br/>bhavcopy · F&O OI"]
        YH["Yahoo<br/>global cues · daily"]
        SA["Angel One SmartAPI<br/>5-min history · live ticks"]
    end

    subgraph OFF["Offline pipeline (nightly)"]
        DL["download"] --> CL["clean &<br/>adjust"] --> FE["features<br/>Track A / N"]
        FE --> ST["rules +<br/>labels + costs"] --> ML["model +<br/>gates"]
    end

    subgraph LIVE["Live (market hours)"]
        WS["tick stream"] --> AG["5-min bars"] --> LF["same feature code"] --> SG["signals +<br/>tracker + monitors"]
    end

    subgraph OUT["Outputs"]
        TG["📱 Telegram"]
        DB["📊 Dashboard"]
        RP["📄 Kit · EOD · Weekly"]
    end

    NSE --> DL
    YH --> DL
    SA --> DL
    SA --> WS
    ML -- "gate status<br/>(GO / NO_GO)" --> SG
    FE -- "levels, context" --> LF
    SG --> TG
    SG --> RP
    RP --> TG
    RP --> DB
    SG --> DB

    D(["⚙️ ops daemon<br/>schedule · retries · heartbeat"]) -.-> OFF
    D -.-> LIVE
```

**Design choices**

- **One code path, live and offline.** The live session calls the same feature and labelling functions as the back-test
  (`resolve_path` is shared by the labeller and the live trade tracker). A parity test replays a day tick-by-tick and
  checks that all 123 numeric feature columns and all signals match.
- **Replayable.** `ReplayClock` + `DryRunNotifier` re-run any past day through the real daemon: same messages, same reports, no
  duplicates on re-run.
- **Host-agnostic.** Every time, threshold and path lives in `configs/*.yaml`. One command runs on a laptop today and on a VM later.
- **Fail loud, fail safe.** Heartbeat supervisor restarts a dead stream; if it dies anyway, the close job rebuilds the day
  from saved bars; system alerts go to the admin, not the trader.

---

## 🔬 Results (the honest part)

> [!NOTE]
> The point of the research layer is to **avoid fooling ourselves**. A high win-rate is easy (small target, wide stop);
> what matters is **points per trade after costs**.

**Intraday rules, 2016 → 2024 (dev period, 10,141 trades, target = stop):**

| Strategy | Trades | Won % | Needed % to break even | Before costs (pts) | After costs (pts) |
|---|---:|---:|---:|---:|---:|
| Gap fill | 684 | 53.1 | 61.5 | +3.9 | **−6.5** |
| Opening drive | 46 | 50.0 | 53.4 | +8.8 | **−6.3** |
| 15-min range breakout | 2,186 | 46.9 | 56.5 | +0.9 | **−9.3** |
| 30-min range breakout | 1,944 | 48.7 | 62.3 | +0.2 | **−10.0** |
| Gap and go | 560 | 48.9 | 60.4 | 0.0 | **−10.2** |
| VWAP pullback | 302 | 53.0 | 66.7 | +4.7 | **−10.7** |
| Level rejection | 4,309 | 42.7 | 74.2 | −0.6 | **−10.7** |
| Level breakout | 110 | 38.2 | 78.4 | −4.4 | **−19.7** |

**ML meta-model (walk-forward, out-of-fold):**

| Check | Model | Best plain rule | Required |
|---|---:|---:|---:|
| Trades | 854 | 437 | ≥ 150 |
| Win % / needed % | 50.1 / 57.6 | 46.9 / 59.4 | win > needed |
| Net points per trade | −6.9 | −12.7 | > 0 |
| Net at 2× slippage | −8.4 | −14.2 | > 0 |
| CPCV paths positive | 0% | 17% | ≥ 70% |
| Deflated Sharpe (prob.) | 0.00 | 0.00 | ≥ 0.95 |
| **Verdict** | **NO_GO** | **NO_GO** | |

**Takeaway:** before costs every setup is roughly break-even (≈ 0 points), which is what an efficient index looks like. About 16
points of round-trip costs per lot then make every rule a loser. The swing variant (1–10 day holds, 2008–2023) also failed
its gates. So the system runs in **PAPER mode**. The kit, levels, alerts and reports are still useful context, and the gates
will promote a strategy automatically if a future retrain ever passes.

Full reports: [`index_rules_study.md`](reports/index_rules_study.md) ·
[`index_model_report.md`](reports/index_model_report.md) · [`index_swing_study.md`](reports/index_swing_study.md) ·
[`eda_summary.md`](reports/eda_summary.md)

---

## ⚖️ How strategies are judged

```mermaid
flowchart TD
    A["Rule fires on a 5-min bar"] --> B["Triple-barrier label<br/>target · stop · time exit"]
    B --> C["Subtract real costs<br/>charges + slippage"]
    C --> D["Walk-forward out-of-fold<br/>with purge + embargo"]
    D --> E{"Gates"}
    E -->|"≥150 trades"| F
    E -->|"profit at 2× slippage"| F
    E -->|"≥70% CPCV paths positive"| F
    E -->|"Deflated Sharpe ≥ 0.95"| F
    E -->|"PBO ≤ 0.3"| F
    E -->|"model beats plain rules"| F
    F{"All pass?"} -->|yes| G["Open locked holdout<br/>(once)"]
    F -->|no| N["NO_GO → alerts tagged PAPER"]
    G -->|"≥ 0.5× dev result"| GO["GO → live signals"]
    G -->|worse| N
```

| Safeguard | Protects against |
|---|---|
| Point-in-time features + leakage tests | Using information that wasn't known yet |
| Purged / embargoed CV, CPCV | Overlapping trades leaking across folds; one lucky split |
| Deflated Sharpe over 40 trials | "Best of many tries" luck |
| Probability of back-test overfitting (PBO) | Picking the config that only fits the past |
| Locked holdout (last ~2 years) | Tuning on the test set |
| Null baselines (random entries) | Mistaking target/stop geometry for skill |

---

## 📊 Dashboard

A read-only Streamlit site written for a beginner: every chart has a one-line "how to read this", and there is a glossary page.

| Morning kit | Signals & results |
|---|---|
| <img src="docs/images/kit.png" alt="Morning kit page" width="100%"> | <img src="docs/images/signals.png" alt="Signals and results page" width="100%"> |

| 10-year test |
|---|
| <img src="docs/images/research.png" alt="10-year test page with strategy results" width="100%"> |

Pages: **Today** · **Morning kit** · **Signals & results** · **Reports** · **10-year test** · **System health** · **Learn the words**.
Optional password via `DASHBOARD_PASSWORD`; auto-refreshes every 30 s during market hours.

---

## 🚀 Quick start

**Requirements:** Python 3.12, Windows/Linux/macOS. An Angel One SmartAPI account is needed only for 5-min history and the live
stream; a Telegram bot only for alerts.

```bash
git clone https://github.com/<your-user>/nifty-sentinel.git
cd nifty-sentinel
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # fill in your own keys; .env is git-ignored
```

**1. Build the data and features** (first run downloads years of data; later runs are incremental):

```bash
python -m src.data.download_free                          # free NSE + Yahoo data
python -m src.live.smartapi_feed backfill --since 2016-01-01   # 5-min history (needs SmartAPI keys)
python -m src.run_all --index                             # clean → features → index rows
```

**2. Research:**

```bash
python -m src.model.index_study      # rules × payoff profiles, after costs
python -m src.model.index_train      # meta-model + go/no-go gates → models/index/gate_status.json
```

**3. Run it:**

```bash
python -m src.ops.daemon run                                # everything, on schedule
python -m streamlit run src/dashboard/app.py                # dashboard at http://localhost:8501
python -m src.notify.bot                                    # Telegram buttons & /commands
```

**Try it without a market day.** Replay a past session through the real pipeline, with messages captured instead of sent:

```bash
python -m src.ops.daemon replay --date 2026-12-04 --notify dry
```

| Command | What it does |
|---|---|
| `daemon run` | Long-running scheduler: morning kit, stream, close, EOD, nightly refresh, weekly retrain |
| `daemon job <name> --date D` | Run one job (for cron / Task Scheduler / CI) |
| `daemon status` | Job states and heartbeat for today |
| `run_all --evening --index` | Incremental nightly refresh |
| `reports.weekly --end D` | Weekly scorecard: live vs back-test with confidence bands |

---

## 🗂 Project structure

```text
├── configs/              # every threshold, time and feature list (YAML)
├── src/
│   ├── data/             # downloaders (NSE, Yahoo)
│   ├── clean/            # sessions, corporate actions, schema checks
│   ├── features/         # daily context, levels, F&O, macro, intraday, Track N (index)
│   ├── strategy/         # ORB, VWAP pullback, level break/reject, gap, opening drive
│   ├── labels/           # triple barrier, payoff profiles, shared resolve_path
│   ├── backtest/         # costs (equity + F&O), engine, metrics
│   ├── model/            # dataset, purged CV, CPCV, training, gates, studies, registry
│   ├── validation/       # point-in-time & leakage audits
│   ├── live/             # SmartAPI feed (REST + WebSocket), bar aggregator, live engine
│   ├── ops/              # daemon, jobs, clock, state, calendar, monitors, tracker
│   ├── notify/           # Telegram client, policy, outbox, bot
│   ├── reports/          # pre-market kit, signal cards, EOD, weekly
│   └── dashboard/        # Streamlit app + Plotly charts
├── tests/                # 60 tests: leakage, parity, costs, gates, replay, websocket exit…
├── reports/              # generated study reports + EDA figures
├── data/README.md        # data catalogue (data itself is not committed)
└── Trading_Plan.md       # full design document and research log
```

---

## 🧪 Testing

```bash
pytest -q
```

| Area | Examples |
|---|---|
| No look-ahead | point-in-time features, purged CV, leakage audit |
| Live = offline | tick-level parity of features and signals, inference parity |
| Money maths | Zerodha F&O cost fixtures, triple-barrier edge cases, null baselines |
| Ops | full-day replay is idempotent, WebSocket always exits by close, calendar & expiry |
| Alerts | de-dup, rate limit, quiet hours, outbox resend, token scrubbing |

---

## 🔒 Security & privacy

- **No order placement code path exists.** Broker access is market-data only.
- Secrets live only in `.env` (git-ignored). The Telegram token is scrubbed from errors, and `logs/` is git-ignored because the
  broker SDK writes its own request logs there.
- Telegram bot answers whitelisted chat IDs only; system alerts go to an admin chat.
- Market data is **not** redistributed: `data/` is git-ignored and rebuilt locally from the sources.
- The dashboard binds to `127.0.0.1` by default; remote access is meant to go through a private tunnel, never an open port.

---

## 🛣 Roadmap

- [x] 10-year index data, features, rules study, ML model, gates
- [x] Live tick engine with offline parity, tracker, monitors
- [x] Telegram alerts, pre-market kit, EOD & weekly reports
- [x] Ops daemon with replay; beginner-friendly dashboard
- [ ] Trade log (trader records his own entries/exits for scoring)
- [ ] Chart-pattern study (double tops, flags, …) tested with the same gates
- [ ] Deployment to an always-free VM with systemd + private tunnel

---

## 🧰 Tech stack

| Layer | Tools |
|---|---|
| Data | pandas, polars, pyarrow (Parquet), yfinance, requests |
| Broker data | smartapi-python, websocket-client, pyotp |
| ML & stats | scikit-learn, LightGBM, statsmodels, scipy |
| App | Streamlit, Plotly |
| Messaging | Telegram Bot API |
| Quality | pytest |

---

## 📜 License & disclaimer

Released under the [MIT License](LICENSE).

This project is for **education and research**. It is not a SEBI-registered research or advisory service and does not give
buy/sell recommendations to anyone. Trading derivatives carries substantial risk of loss. Market data belongs to its
respective providers (NSE, Yahoo, Angel One) and is not included in this repository.
