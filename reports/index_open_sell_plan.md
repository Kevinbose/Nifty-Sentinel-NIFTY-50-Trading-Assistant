# Pre-registration: `sell_v3` and `open_sell` (written 8 Dec 2026, before either is run)

## What `sell_v2` showed (dev days only; the holdout was not opened)
**Result:** NO_GO.

**Best finalist:** stop 0.5 × ATR, target 2× stop, about 1 trade a day.
- **5-fold test:** +₹256 a trade; +₹186 at 2× slippage. All 5 CPCV paths were positive.
- **Failed the luck test:** deflated Sharpe 0.56 against the 0.95 needed. The daily Sharpe was 0.072; the luck hurdle for 216 trials is about 0.069.
- **Leakage check:** the same model trained on SHUFFLED outcomes still made +₹183 a trade. Most of the profit therefore does not come from the model's direction calls. The same trades in futures lost ₹457.

**Where the money came from** (3-fold, k50r2, about 1 a day):
- **Timing:** 83% of trades started in the 9 o'clock hour, and 67% were held until 15:10.
  - This is because the study allows one open trade at a time, so the first signal of the day blocks all the others.
  - Any model, even a random one, therefore mostly "sells near the open and holds all day".
  - Random entries in the 9 o'clock hour: +₹207 a trade. Random entries all day: +₹42.
- **Volatility:** profit grows with VIX. Below VIX 11 it loses.

## A data bug found while checking this
- **The bug:** 171 days of the 5-minute India VIX were stored as a fraction (0.15 instead of 15): Jan–Sep 2016 and 1 Mar 2021.
- **Effect:** on those days the option price was about 0, so a stopped-out sold option "lost" only the brokerage. This flattered selling.
- **Scope:** it also affected the model's VIX features and the buying studies (`base`, `ev`, `sell`).
- **Fix:** `features/index_intraday.py::vix_units` scales such days by 100, and the features have been rebuilt. Live uses the same function.
- **Buying:** its conclusion cannot improve. The bug understated buyers' losses too.

## `sell_v3`: the `sell_v2` design re-run on the fixed data
Everything is identical to `sell_v2`:
- 18 setups × 3 rates = 54 trials;
- same gates;
- deflated Sharpe vs the luck hurdle over every trial ever run.

## `open_sell`: the finding made explicit, one trade a day
**Entry:** the first decision bar of each day (the 09:20 bar; enter at 09:25).

**Exit:** at the setup's stop or target, or at 15:10. Same 9 bigger-move setups as before:
- stop 0.25 / 0.35 / 0.5 × daily ATR;
- target 1 / 1.5 / 2 × stop.

**Two ways to choose what to sell** (each setup × each way is one trial, so 18 trials):
1. **`straddle`, no model.** Sell the ATM call AND the ATM put (same strike).
   - Each leg has its own stop and target, i.e. a short straddle with a stop on each leg.
   - It counts as one trade (two legs) a day.
2. **`model_side`.** The model's two scores at that bar pick ONE side:
   - sell the put if the BUY score ≥ the SELL score, otherwise sell the call;
   - always one trade a day.
   - Scores are out-of-fold (walk-forward, the same folds as the study).

**Reference, not a trial:** a random side at the same bar.

**Pricing and costs:** as `sell_v3` (measured decay clock, VIX-elastic implied volatility, Zerodha charges, slippage per leg).

**Gates:** the same thresholds as every study, with two notes and one addition.
- **Enough trades.**
- **Positive at 2× slippage.**
- **≥ 70% of paths positive:**
  - CPCV for `model_side`;
  - for the no-model straddle, 6 consecutive blocks of the test days (no training means CPCV reduces to block totals).
- **Deflated Sharpe ≥ 0.95** vs the luck hurdle for every trial ever run.
- **PBO ≤ 0.3** across the 18.
- **Holdout** (Oct 2024 → Dec 2026), opened once, only for the best configuration that passes everything else. It must reach ≥ 0.5× the dev result.
- **NEW — a real-price check on the holdout.**
  - **Data:** NSE's daily option files give each contract's real opening and last-traded premium.
  - **Trades that ran to 15:10:** real P&L = real open premium − real last premium.
    The open is about 10 minutes before our 09:25 entry, and the last trade is about 20 minutes after our 15:10 exit. Both shifts are recorded.
  - **Stopped or target trades:** the model's exit premium, scaled by real ÷ model premium at the open.
  - **Gate:** the configuration's ₹/trade under real prices must also be > 0 after the same costs.
  - **Why:** the decision rests on real premiums, not only on the pricing model.

## Not advice; the risk is shown to the user whatever the result
- **Margin:** selling needs margin of about ₹1–1.5 lakh per lot per leg (less for a straddle than for two separate legs, but still large).
- **Short gamma:** a big move costs more than the stop when it gaps.
- **SEBI:** SEBI's study found that most individual F&O traders lose money.

## Two details fixed before the run (8 Dec 2026, 23:20)
**1. Real-price formula.**
- **Our entry and exit times** are 09:25 and the exit bar, not NSE's open (09:15) and last trade (about 15:30).
- **Correction factors:**
  - at the open: real premium ÷ model premium for the same contract (09:15 index and VIX);
  - at the last trade: the same ratio, using 15:30 values.
- **Each trade's model premium at entry and exit** is multiplied by the factor interpolated linearly in time between the open and the last trade.
  This applies to every trade, including those that ran to 15:10.
- **Tested on the 48 dev days of Jul–Sep 2024 only** (the only overlap with the NSE option files):
  - the recomputed model premiums match the study's exactly;
  - real premiums were found for 100% of trades;
  - real premiums ran about 9% below the model's (median factor 0.91), so real profits were lower than the model's;
  - the gate is therefore not a formality.

**2. No trade on expiry day.**
- The study never estimates the option on expiry day.
- `open_sell` skips those days: 1,816 of 2,147 dev days remain.

## Order of decisions (written 8 Dec 2026, 23:45, while `open_sell` runs and before its result)
**What happened first:**
- `sell_v3` passed every gate and opened the holdout once (run `20261208-233055`, k50r2, about 1 a day).
- Holdout: 538 trades, 57% won, +₹450 a trade on model prices.
- The same trades re-priced with real NSE premiums, on the 437 that are option trades: +₹550 a trade (model: +₹507), 100% coverage.

**Rule for `open_sell`:**
- `sell_v3` is the live candidate.
- If `open_sell` also reaches the holdout, its result is reported only.
- It does not replace `sell_v3`, because choosing between them by holdout score would be selection on the holdout.
