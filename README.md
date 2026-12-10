<div align="center">

# 📈 Nifty Sentinel: NIFTY 50 Trading Assistant

### A research-grade, end-to-end assistant for the NIFTY 50 index: it streams the market, scores every 5-minute bar with a tested model, sends Telegram trade cards, explains every result, and tells the truth about what makes money

*10 years of data → leak-free ML → statistical gates → one-time final exam → live tick stream → Telegram cards with buttons → two trade books → end-of-day "why" reports → dashboard*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-bar%20model-2E7D32)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Telegram](https://img.shields.io/badge/Telegram-cards%20%2B%20buttons-26A5E4?logo=telegram&logoColor=white)
![Tests](https://img.shields.io/badge/tests-104-0aac23)
![Model](https://img.shields.io/badge/live%20model-sell__v3%20GO-0aac23)
![Orders](https://img.shields.io/badge/order%20placement-none-lightgrey)
![License](https://img.shields.io/badge/license-MIT-257de0)

<img src="docs/images/today.png" alt="Dashboard - Today page: live Nifty chart with levels, signals, breadth and VIX" width="100%">

</div>

> [!IMPORTANT]
> **Not investment advice. This software never places orders.** A human reads each card and decides.
> The live model passed every gate, including a one-time final exam on 27 months it never saw, **when the option is SOLD**.
> Selling options needs about ₹2 lakh of margin per lot, and a gap past the stop can lose more than the stop. Most individual
> F&O traders lose money (SEBI study). This is a research and learning project.

---

## 📑 Contents

- [What's new (Dec 2026)](#-whats-new-dec-2026)
- [Why this exists](#-why-this-exists)
- [Options in 60 seconds](#-options-in-60-seconds)
- [What it does](#-what-it-does)
- [A day with the assistant](#-a-day-with-the-assistant)
- [From a 5-minute bar to a Telegram card](#-from-a-5-minute-bar-to-a-telegram-card)
- [Architecture](#-architecture)
- [Results (the honest part)](#-results-the-honest-part)
- [How strategies are judged](#-how-strategies-are-judged)
- [Reliability: lessons from the first live days](#-reliability-lessons-from-the-first-live-days)
- [Dashboard](#-dashboard)
- [Quick start](#-quick-start)
- [Project structure](#-project-structure)
- [Testing](#-testing)
- [Security & privacy](#-security--privacy)
- [Roadmap](#-roadmap)

---

## 🆕 What's new (Dec 2026)

| | Change |
|---|---|
| 🟢 **Option selling is GO** | The same 5-minute model, but a BUY signal **sells the ATM put** and a SELL signal **sells the ATM call**. Dev +₹395 a trade, final exam **+₹450** (+₹550 against real NSE premiums). Model cards no longer carry the PAPER tag |
| 🧮 **Honest option pricing** | VIX-elastic premiums, decay measured by days to expiry, a VIX data bug fixed (171 days stored 0.15 instead of 15), re-priced against real NSE open/last premiums |
| 🎲 **Fair luck test** | Deflated Sharpe now asks "could the best of 288 no-edge trials look this good?", with every trial ever run in a ledger |
| 📒 **Two books** | The **trader's book** follows his taps (Took / Skipped / Exited). The **system's paper book** follows the tested list, one trade at a time, whatever he taps. Both are compared every evening |
| 📨 **More cards, capped by trades taken** | Telegram gets every model pick, labelled honestly by where it sits in the day. The daily limit is **8 trades taken**: skipped or untapped cards don't count |
| 🛠 **Hardened live ops** | Late-start backfill, silent restart replay, Windows file-lock-safe heartbeat, stuck-feed kill switch, race-free job state, fresh global closes each morning, duplicate-candle guard. All came from bugs found in the first live days |

---

## 🎯 Why this exists

A part-time trader of the NIFTY 50 index used to screenshot charts into a chatbot to get buy/sell levels, then ask it why
trades failed. With a full-time job, he can no longer watch the screen.

| Instead of… | The system… |
|---|---|
| Watching the chart all day | Streams every tick 09:15–15:30 and pushes a **Telegram card** only when the model finds a trade |
| Asking a chatbot for levels each morning | Sends a **morning kit** at 09:05: global cues, VIX, option OI walls, support/resistance, expected range |
| "Why did that trade fail?" screenshots | Writes an **end-of-day report** explaining every card: what hit, what didn't, and why |
| Trusting a strategy because it "feels right" | Tests it on **10 years of 5-minute data** with realistic costs, statistical gates and a locked final exam, and **says so when it doesn't work** |

---

## 🧭 Options in 60 seconds

New to options? These five facts explain every number below.

| Term | Meaning |
|---|---|
| **Lot** | NSE sells Nifty options only in packs of **65 units**. A premium of ₹180 means one lot costs 180 × 65 = **₹11,700** |
| **Buying an option** | You pay the premium up front. Your loss can't exceed what you paid |
| **Selling an option** | You *receive* the premium up front and buy it back later. If it got cheaper, you keep the difference. Losses aren't capped, so the broker blocks about **₹2 lakh of margin** per lot |
| **Time decay** | An option loses value every minute just from time passing. **Buyers pay it; sellers earn it.** That single fact is why buying failed every test and selling passed |
| **Target / stop / 15:10** | A trade closes at the target, the stop, or 15:10, whichever comes first. With no target, it still ends in profit or loss at the 15:10 price |

---

## ✨ What it does

| Module | Highlights |
|---|---|
| **Data pipeline** | Free sources (NSE bhavcopy & F&O archives, Yahoo) plus Angel One SmartAPI 5-min history back to 2016. Corporate-action adjustment, session calendar, schema checks, ~4M intraday rows |
| **Feature engineering** | 190+ daily context features, intraday index features ("Track N"): VWAP, opening range, CPR/pivot/Camarilla levels, breadth of the 50 constituents, turnover-proxy volume, VIX & BankNifty moves, 11 candlestick patterns, 5m/15m/1h indicators |
| **Labelling** | Triple-barrier labels (target · stop · time exit) in index points, payoff profiles, and an **option-pricing layer**: VIX-elastic Black–Scholes with measured decay by days to expiry, buy or sell side, charges and slippage |
| **ML model** | Two LightGBM models (BUY / SELL) score **every 5-min bar** on 185 inputs. Isotonic calibration, TreeSHAP reasons on every card, walk-forward out-of-fold, purged CV, CPCV |
| **Studies** | Rule study (8 setups), bar-level model, frequency frontier (108 + 288 setups), decay sensitivity, 09:25 straddle study, real-price check. Every design is written down before it runs |
| **Go/no-go gates** | Deflated Sharpe over all trials, PBO, ≥70% CPCV paths positive, profit at 2× slippage, shuffled-outcome twin, locked final exam opened once |
| **Live engine** | SmartAPI WebSocket ticks → 5-min bars → the **same** feature code → scorer, verified bit-identical to the offline pipeline |
| **Alerts** | Telegram with de-duplication, rate limits, quiet hours, outbox & retry, **Took it / Skipped / Exited** buttons, cards edited after a tap |
| **Books & tracker** | Trader's book (follows taps, 8 taken a day) and system paper book (tested list). Each trade is followed to stop, target or 15:10 |
| **Reports** | Morning kit, signal cards with plain-English reasons, EOD "why" report with both books side by side, weekly scorecard vs back-test with confidence bands |
| **Ops** | One-command daemon: schedule, retries, heartbeat supervisor, stream auto-restart, late-start backfill, idempotent jobs, full-day **replay** |
| **Dashboard** | Beginner-friendly Streamlit site: live chart, kit, signals & results, 10-year test, system health, glossary |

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
    Live ticks, model, cards, tracker  :09:05, 386m
    section After close
    Save day, journal                  :15:35, 10m
    End-of-day "why" report            :milestone, 15:45, 0m
    Nightly download, clean, features  :18:45, 60m
```

**Example card** (dry replay of 6 Nov 2026 with the live model; this one hit its stop on a +494 point trend day, which is
what the losing side looks like):

```text
🔴 NIFTY SELL — model signal · 09:25

Model score: 57% (needs 49% wins to break even)
Reality check: its past SELL signals, on days it never trained on, won 55% (1 lot, after costs)

Entry: 24,485 (don't chase beyond 24,445)
Stop: 24,645 (160 pts)
Target: 24,165 (+320 pts) · stretch 24,005
Exit by: 15:10 if neither is hit
Option idea: SELL 24500 CE ≈ ₹179 premium received; buy it back at ≈ ₹272 if the stop hits, ≈ ₹62 at target (estimate).
Exit on the INDEX levels above. Selling needs margin (about ₹2 lakh a lot — check your broker's calculator); a gap past
the stop costs more than the stop.

Why (what the model looked at — not a promise)
✅ Price 1,580 pts above the 5-day low
✅ Time of day (09:25)
✅ 97 pts above today's low
⚠️ BankNifty is weaker than Nifty today (0.3% worse)
[ Took it ]  [ Skipped ]  [ Exited ]
```

Cards past the model's 4th pick of the day carry a note with that slot's tested numbers. From the 9th pick the note is a
⚠️ warning, because those picks lost money in testing. After a tap the card is edited to show the decision. If he took it,
he gets `Entry reached` → `🎯 Target` / `🛑 Stop` / `⏰ Time exit` updates, and his next card waits until he is out.

---

## 🔁 From a 5-minute bar to a Telegram card

```mermaid
flowchart TD
    B["5-min bar closes"] --> S["Two LightGBM models score it<br/>(BUY / SELL)"]
    S --> P{"Pick?<br/>score ≥ threshold,<br/>30-min gap per side"}
    P -- no --> X["nothing"]
    P -- yes --> SYS{"One of the day's first 4 picks<br/>and system book free?"}
    SYS -- yes --> SB["📒 System paper book<br/>(the tested list)"]
    P -- yes --> TR{"Trader free and<br/>fewer than 8 taken today?"}
    TR -- no --> H["held, logged with the reason"]
    TR -- yes --> C["📱 Card with an honest label:<br/>tested · pick 5–8 · ⚠️ pick 9+"]
    C --> T["Took it / Skipped / Exited"]
    T --> TB["📗 Trader's book"]
    SB --> E["EOD report & weekly card<br/>compare both books"]
    TB --> E
```

**Why two books:** the trader may skip or add cards, so his results can't measure the model. The system's paper book always
follows the tested list, so live performance can be compared like-for-like with the back-test.

---

## 🏗 Architecture

```mermaid
flowchart LR
    subgraph SRC["Data sources"]
        NSE["NSE archives<br/>bhavcopy · F&O OI · option premiums"]
        YH["Yahoo<br/>global cues · daily"]
        SA["Angel One SmartAPI<br/>5-min history · live ticks"]
    end

    subgraph OFF["Offline pipeline (nightly)"]
        DL["download"] --> CL["clean &<br/>adjust"] --> FE["features<br/>Track A / N"]
        FE --> LB["labels +<br/>option pricing"] --> ML["bar model +<br/>gates + final exam"]
    end

    subgraph LIVE["Live (market hours)"]
        WS["tick stream"] --> AG["5-min bars"] --> LF["same feature code"] --> SC["scorer"] --> BK["two books +<br/>tracker + monitors"]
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
    ML -- "gate status<br/>(GO / NO_GO)" --> SC
    FE -- "levels, context" --> LF
    BK --> TG
    BK --> RP
    RP --> TG
    RP --> DB
    BK --> DB

    D(["⚙️ ops daemon<br/>schedule · retries · heartbeat · replay"]) -.-> OFF
    D -.-> LIVE
```

**Design choices**

- **One code path, live and offline.** The live session calls the same feature, labelling and pricing functions as the
  back-test. A parity test replays a day tick-by-tick and checks every numeric feature and every signal.
- **The gate file decides.** `models/index/gate_status.json` says whether model cards go out as live or PAPER. Only the
  study that earned it can write it (the weekly retrain of the older model writes its own file).
- **Replayable.** `ReplayClock` + `DryRunNotifier` re-run any past day through the real daemon: same messages, same
  reports, no duplicates on re-run.
- **Host-agnostic.** Every time, threshold and path lives in `configs/*.yaml`.
- **Fail loud, fail safe.** The supervisor restarts a dead stream. If the day still breaks, the close job rebuilds it from
  saved bars. System alerts go to the admin, not the trader.

---

## 🔬 Results (the honest part)

> [!NOTE]
> The point of the research layer is to **avoid fooling ourselves**. A high win-rate is easy (small target, wide stop).
> What matters is **₹ per trade after costs**, on days the model never saw, against a luck test that counts every trial.

### The live model: selling the option (`sell_v3`, GO)

Dev days are out-of-fold, 2016 → Oct 2024. The final exam ran **once** on Oct 2024 → Dec 2026. 288 setups tried, all
counted in the luck test.

| 1 lot, stop 0.5 × ATR, target 2× stop | Trades/day | Won | Dev ₹/trade (2× slippage) | Luck test | Final exam ₹/trade (real NSE premiums) | Worst drop | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **`sell_v3` model, one trade at a time** | ~1 | 55% | +395 (+325) | 0.956 | **+450** (+550) | −₹60.7k | **GO_MODEL (live)** |
| Straddle at 09:25, no model | 1 | 72% | +623 (+493) | 1.000 | +573 (+580) | −₹35.6k | GO (report only) |

<img src="docs/images/frequency_frontier_sell_v3.png" alt="Frequency frontier for option selling: rupees per trade after costs vs trades a day, by stop size and target" width="100%">

*Each line is a stop size. Wider stops (0.5 × ATR, green) earn the most per trade. Above zero means profit after costs.*

**Final exam in detail** (27 months, frozen model):

| | `sell_v3` (live) | Straddle |
|---|---:|---:|
| Trades | 538 | 422 |
| Won | 57% | 70% |
| Total | +₹2.42 lakh | +₹2.42 lakh |
| Worst trade / worst day | −₹16.0k / −₹22.0k | −₹12.1k / −₹12.1k |
| Worst month | −₹34.8k | −₹22.9k |
| Months positive | 18 of 27 | 24 of 27 |

**By pick of the day** (why cards after the 4th carry a note):

| Model's pick of the day | Won | ₹ a trade | ₹ at 2× slippage |
|---|---:|---:|---:|
| 1–4 (the tested list) | 58% | +292 | +221 |
| 5–8 | 55% | +107 | +37 |
| 9 and later | 52% | **−79** | −149 |

**What the money really is.** Mostly the time decay a seller collects between the morning and 15:10, not a direction
forecast. The same model trained on shuffled outcomes still made +₹167 a trade, so the model adds roughly ₹230 on top.
Selling loses below VIX ≈ 11, and the straddle lost slightly in the low-VIX years 2017–18.

Reports: [`index_frequency_study_sell_v3.md`](reports/index_frequency_study_sell_v3.md) ·
[`index_open_sell_study.md`](reports/index_open_sell_study.md) ·
[`index_decay_sensitivity.md`](reports/index_decay_sensitivity.md) · plan [Part 2H](Trading_Plan.md)

<details>
<summary><b>What failed first: rules, buying options, bigger moves (all NO_GO)</b></summary>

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

**Bar-level model, BUYING 1 lot ATM option (walk-forward OOF, dev 2016 → Oct 2024):**

| Check | Model | Same model, shuffled outcomes | Required |
|---|---:|---:|---:|
| Signals | 275 (0.17/day) | 46 | ≥ 150 |
| Win % / needed % | 61.1 / 70.5 | 45.7 / 72.0 | win > needed |
| Net ₹ per trade (option) | −79 | −364 | > 0 |
| Net ₹ at 2× slippage | −145 | −432 | > 0 |
| CPCV paths positive | 1 of 5 | – | ≥ 70% |
| Deflated Sharpe (prob.) | 0.00 | – | ≥ 0.95 |
| **Verdict** | **NO_GO** | | |

**Frequency study, buying: 0.5–2 trades a day, bigger moves, 108 setups:**

| Model type, best setup | Trades/day | Won / needed | Net ₹/trade (option) | 2× slippage | Random entries |
|---|---:|---:|---:|---:|---:|
| P(win), stop 0.35 × ATR, 1:1 | 0.56 | 53.9% / 54.8% | −41 | −111 | −368 |
| Expected ₹, stop 0.5 × ATR, 1:1.5 | 0.57 | 41.8% / 42.5% | −42 | −112 | −312 |

All 108 setups beat random entries, but none paid after the buyer's time decay. Selling the same signals collects that
decay, which is what led to the GO above.

**Earlier ML meta-model over rule signals:** −6.9 points a trade after costs, 0% CPCV paths positive: NO_GO.

**Takeaway:** before costs every rule is roughly break-even, as an efficient index should be. The model finds a small real
edge, too small to pay for buying an option, but enough when the decay works for you instead of against you.

Reports: [`index_rules_study.md`](reports/index_rules_study.md) · [`index_bar_model_report.md`](reports/index_bar_model_report.md) ·
[`index_frequency_study.md`](reports/index_frequency_study.md) · [`index_frequency_study_ev.md`](reports/index_frequency_study_ev.md) ·
[`index_model_report.md`](reports/index_model_report.md) · [`index_swing_study.md`](reports/index_swing_study.md)

</details>

---

## ⚖️ How strategies are judged

```mermaid
flowchart TD
    W["Design written down<br/>before it runs"] --> A["Model scores every 5-min bar"]
    A --> B["Triple-barrier label<br/>target · stop · 15:10"]
    B --> C["Price the option trade<br/>VIX-elastic, measured decay,<br/>charges + slippage"]
    C --> D["Walk-forward out-of-fold<br/>purge + embargo"]
    D --> E{"Gates"}
    E -->|"≥150 trades"| F
    E -->|"profit at 2× slippage"| F
    E -->|"≥70% CPCV paths positive"| F
    E -->|"luck test over all trials ≥ 0.95"| F
    E -->|"beats its shuffled twin"| F
    F{"All pass?"} -->|yes| G["Open the final exam<br/>(once)"]
    F -->|no| N["NO_GO → cards tagged PAPER"]
    G -->|"≥ 0.5× dev result<br/>+ real-price check"| GO["GO → live cards"]
    G -->|worse| N
```

| Safeguard | Protects against |
|---|---|
| Point-in-time features + leakage tests | Using information that wasn't known yet |
| Purged / embargoed CV, CPCV | Overlapping trades leaking across folds; one lucky split |
| Trial ledger + deflated Sharpe over every trial | "Best of many tries" luck |
| Pre-registered study plans | Moving the goalposts after seeing results |
| Final exam opened once (last ~2 years) | Tuning on the test set |
| Shuffled-outcome twin, random entries | Mistaking target/stop geometry or decay for skill |
| Real NSE premium check | A pricing model that flatters the strategy |

---

## 🛡 Reliability: lessons from the first live days

The first live day (9 Dec 2026) started late, lost internet for 9 minutes, and ran until close. A check on 10 Dec of
why nearly every card was a BUY then compared each live input with the offline pipeline. Nine problems showed up, and each
now has a fix and a test. (The BUY-heavy days themselves were the model's real view: it picks one side for most days.)

| Problem seen live | Fix |
|---|---|
| System started at 10:17 and missed the morning | The feed starts first and buffers; one backfill pass fetches the day's finished candles; earlier picks go to the paper book only |
| Restart replay could re-send or mis-record cards | Replay is silent; a card counts as sent only if the outbox shows Telegram got it |
| Healthy feed restarted at 13:39 | On Windows the heartbeat file can be locked for an instant; the supervisor now keeps the last good reading |
| Feed hung after 15:31, so the EOD report was hours late | The WebSocket runs in its own thread; the daemon stops a feed still alive 10 minutes after the close |
| Duplicate end-of-day message | Job state re-reads the file before writing, so an old copy can't overwrite newer statuses |
| Weekly retrain could overwrite the GO status | The older model writes its own gate file; only the earning study writes the live one |
| Live global inputs were stale or half-day (Brent −1.7% used for a +0.95% day; Friday's Nikkei on Monday) | The 08:15 job re-downloads final global closes before the kit; bars still trading are never saved; the kit names the close dates it used |
| A late tick re-emitted a closed 5-min candle (8 copies in the day's table) | Ticks for a closed candle are ignored, and the session drops repeated candles |
| Held picks were invisible | Journaled, followed on paper, shown on the dashboard and EOD report, and sent as a "⏸ Held, not a signal" note |

---

## 📊 Dashboard

A read-only Streamlit site written for a beginner: every chart has a one-line "how to read this", and there is a glossary.

| Morning kit | Signals & results |
|---|---|
| <img src="docs/images/kit.png" alt="Morning kit page" width="100%"> | <img src="docs/images/signals.png" alt="Signals and results page" width="100%"> |

| 10-year test |
|---|
| <img src="docs/images/research.png" alt="10-year test page with strategy results" width="100%"> |

Pages: **Today** · **Morning kit** · **Signals & results** (both books) · **Reports** · **10-year test** · **System health** ·
**Learn the words**. Optional password via `DASHBOARD_PASSWORD`; auto-refreshes every 30 s during market hours.

---

## 🚀 Quick start

**Requirements:** Python 3.12, Windows/Linux/macOS. An Angel One SmartAPI account is needed only for 5-min history and the
live stream; a Telegram bot only for alerts.

```bash
git clone https://github.com/Kevinbose/Nifty-Sentinel-NIFTY-50-Trading-Assistant.git
cd Nifty-Sentinel-NIFTY-50-Trading-Assistant
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # fill in your own keys; .env is git-ignored
```

**1. Build the data and features** (the first run downloads years of data; later runs are incremental):

```bash
python -m src.data.download_free                               # free NSE + Yahoo data
python -m src.live.smartapi_feed backfill --since 2016-01-01   # 5-min history (needs SmartAPI keys)
python -m src.run_all --index                                  # clean → features → index rows
```

**2. Research:**

```bash
python -m src.model.index_study                                # rules × payoff profiles, after costs
python -m src.model.bar_model --config index.yaml              # bar-level model + gates
python -m src.model.bar_model --study frequency --variant sell_v3 --option-dir sell --option-time measured
python -m src.model.open_sell                                  # 09:25 straddle study + real-price check
```

**3. Run it:**

```bash
python -m src.ops.daemon run                       # everything, on schedule
python -m streamlit run src/dashboard/app.py       # dashboard at http://localhost:8501
python -m src.notify.bot                           # Telegram buttons & /commands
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

**Key settings** (`configs/index.yaml`, `bar_model` section):

| Setting | Default | Meaning |
|---|---|---|
| `option_dir` | `sell` | Tested instrument: sell the ATM option |
| `max_signals_per_day` | `4` | The tested list that feeds the system's paper book |
| `trader_max_signals_per_day` | `99` | Cards to Telegram (effectively every pick) |
| `trader_max_taken_per_day` | `8` | Daily limit on trades the trader **took** |

---

## 🗂 Project structure

```text
├── configs/              # every threshold, time and feature list (YAML)
├── src/
│   ├── data/             # downloaders (NSE, Yahoo)
│   ├── clean/            # sessions, corporate actions, schema checks
│   ├── features/         # daily context, levels, F&O, macro, Track N, bar features, candlestick patterns
│   ├── strategy/         # ORB, VWAP pullback, level break/reject, gap, opening drive (model inputs)
│   ├── labels/           # triple barrier, bar labels, option pricing (VIX-elastic, measured decay)
│   ├── backtest/         # costs (equity + F&O), engine, metrics (deflated Sharpe, luck hurdle)
│   ├── model/            # bar model, scorer, frequency & open-sell studies, gates, purged CV, CPCV
│   ├── validation/       # point-in-time & leakage audits
│   ├── live/             # SmartAPI feed (REST + WebSocket, late-start backfill), bar aggregator
│   ├── ops/              # daemon, jobs, live session, two books, tracker, monitors, clock, state
│   ├── notify/           # Telegram client, policy, outbox, bot
│   ├── reports/          # morning kit, signal cards, model reasons, EOD, weekly
│   └── dashboard/        # Streamlit app + Plotly charts
├── tests/                # leakage, parity, costs, option pricing, books, replay, late start…
├── reports/              # study reports, pre-registered plans, EDA
├── docs/images/          # screenshots and study charts
├── data/README.md        # data catalogue (data itself is not committed)
└── Trading_Plan.md       # full design document and research log (PDF alongside)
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
| Money maths | F&O cost fixtures, option pricing (buy/sell, decay by expiry), triple-barrier edge cases, null baselines |
| Books & cards | tested list vs trader feed, 8-taken limit, held cards, pick-of-day labels |
| Ops | full-day replay is idempotent, late-start backfill, stuck feed is stopped, heartbeat lock, state merge, WebSocket exits by close |
| Alerts | de-dup, rate limit, quiet hours, outbox resend, token scrubbing |

---

## 🔒 Security & privacy

- **No order placement code path exists.** Broker access is market data only.
- Secrets live only in `.env` (git-ignored). The Telegram token is scrubbed from errors, and `logs/` is git-ignored because
  the broker SDK writes its own request logs there.
- The Telegram bot answers whitelisted chat IDs only; system alerts go to an admin chat.
- Market data is **not** redistributed: `data/` and `models/` are git-ignored and rebuilt locally.
- The dashboard binds to `127.0.0.1` by default; remote access is meant to go through a private tunnel, never an open port.

---

## 🛣 Roadmap

- [x] 10-year index data, features, rules study, ML model, gates
- [x] Live tick engine with offline parity, tracker, monitors
- [x] Bar-level ML model and two books: trader's taps vs system paper trades
- [x] Frequency study with Black–Scholes option money and a trial ledger
- [x] Option selling: measured decay, VIX-elastic pricing, real-price check, final exam → **GO**
- [x] Trader feed: every pick, honest labels, 8-taken limit
- [x] Live-day hardening: late start, restarts, heartbeat, stuck feed, state races
- [x] Telegram cards, morning kit, EOD & weekly reports; replay; dashboard
- [ ] Two-leg card and tracker for the 09:25 straddle (GO, report only today)
- [ ] Measure intraday option decay from real NSE intraday premiums
- [ ] Position capture (strike, lots, expiry the trader actually traded)
- [ ] Deployment to an always-on VM with systemd + private tunnel

---

## 🧰 Tech stack

| Layer | Tools |
|---|---|
| Data | pandas, polars, pyarrow (Parquet), yfinance, requests |
| Broker data | smartapi-python, websocket-client, pyotp |
| ML & stats | LightGBM, scikit-learn, statsmodels, scipy |
| App | Streamlit, Plotly |
| Messaging | Telegram Bot API |
| Quality | pytest |

---

## 📜 License & disclaimer

Released under the [MIT License](LICENSE).

This project is for **education and research**. It is not a SEBI-registered research or advisory service and does not give
buy/sell recommendations to anyone. Trading derivatives carries substantial risk of loss. Market data belongs to its
respective providers (NSE, Yahoo, Angel One) and is not included in this repository.
