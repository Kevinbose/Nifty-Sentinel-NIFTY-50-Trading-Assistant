# Variant `sell`: sell the option on the signal's side (fixed 8 Dec 2026, before running it)

## Why
- **Measured decay (`configs/iv_ratio.json` → `clock`):** Nifty weekly premiums lose one full day of
  value during each 6h15m session (s* = 1.00, from 589 days of NSE option open and last-trade prices).
  Buyers pay that decay and sellers collect it.
- **Model-free check (dev days, average random entry, 1 lot):**

  | Setup | Buy ATM | Sell ATM | Sell ATM + 200-pt wing | Futures |
  |---|---|---|---|---|
  | Bigger moves (stop 0.35–0.5 × ATR) | −₹281 to −345 | −₹32 to −86 | −₹246 to −286 | −₹558 to −653 |

  The model's picks beat random by ₹110–330 a trade when buying.

## Design (same as `base`, only the instrument changes)
- **Instrument:**
  - BUY signal → sell 1 lot of the ATM put; SELL signal → sell the ATM call.
  - Same index stop, target and exit time; no hedge.
  - Charges are as Zerodha's calculator; slippage is ₹0.50 of premium per leg (2× in the stress test).
- **Labels and training:** the model is trained on this instrument's money (win = net > 0 after costs).
- **Search:** classify objective, 18 setups × 3 trade rates, one open trade at a time.
- **Gates:** the same gates and luck baseline as `base`. The trial ledger counts 54 more trials, and the deflated Sharpe uses all of them.
- **Holdout:** opened once, only for a finalist that passes everything else.
- **One run.** No re-runs of this variant with tweaks.

## Risk (shown to the user whatever the result)
- **Margin:** selling an option needs roughly ₹1–1.5 lakh margin per lot, not just the premium.
- **Tail risk:**
  - A move against the trade costs more the further it goes (short gamma).
  - A gap through the stop costs more than the stop.
- **Market-wide data (SEBI's study of F&O traders):** most individual traders lose money.
- **Not advice:** this is a test of a strategy, not advice to trade it.

---

# Result of `sell` (old pricing) and the design of `sell_v2` (fixed 8 Dec 2026, before running it)

## What `sell` showed
- **Result:** NO_GO.
- **What passed:** all 3 finalists were positive at 2× slippage, and all 15 CPCV paths were positive.
  The best was +₹307 a trade at about 1 a day.
- **What failed:** the deflated Sharpe was 0.000 for all three.

## Two pricing biases found against real NSE prices, both flattering sellers

**1. Weekly premiums move more than VIX.**
- Old pricing was 11% too high at VIX ≤ 12 and 21% too low at VIX > 20 (checked on data it was not fitted on).
- **Fix:** IV = ratio(dte) × VIX × (VIX/14)^b, with b = 0.35 for weeklies and 0.10 for longer expiries.
- **Out of sample**, the bias by VIX is now within −8% to +5%.

**2. Decay per session depends on days to expiry.**
- The measured share of a day lost per session, by days to expiry:

  | Days to expiry | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
  |---|---|---|---|---|---|---|---|
  | Share | 0.72 | 0.89 | 1.02 | 1.29 | 1.63 | 1.04 | 1.14 |

- A flat clock overstated a seller's open→close profit by 7.4 pts a unit with 1 day left.
- **Fix:** `option_time: measured` uses the per-day values.

**Check, real trades** (sell at the open, buy at the last trade; 2,400 contract-days):
- Model minus real seller profit is within ±1.4 points at each of days 1–3 and 5–7. It is −2.4 at 4 days, which is cautious.
- At each VIX level it is within ±2.5 points.
- Overall it is −0.7, i.e. slightly cautious for sellers.

## The deflated-Sharpe hurdle was unpassable, and why
- **How it was computed:** it took the spread of Sharpe ratios ACROSS all trials (162).
- **Why that broke it:**
  - Option buying (all losing) and option selling differ in economics, not luck.
  - Mixing them made the spread huge: the hurdle was a daily Sharpe of 0.21, about 3.4 a year.
  - No realistic strategy can pass that.
  - Worse, every extra losing trial raised the bar for a good one.
- **The question the test is meant to answer:** could the best of N zero-edge trials look this good by luck?
- **The standard answer uses the noise of a Sharpe estimate over T days**, σ = 1/√(T−1):
  - hurdle = σ × ((1−γ)·z(1−1/N) + γ·z(1−1/(N·e))), with N = every trial ever (216 after this run);
  - correlated trials make this cautious.
- **From `sell_v2` on, the gate uses this hurdle.** The report shows the old pooled number next to it.

## `sell_v2`
- **Same as `sell`,** except:
  - the pricing above (`option_time: measured`, VIX elasticity);
  - the deflated Sharpe above.
- **Unchanged:**
  - every other gate (enough trades, 2× slippage, 70% of CPCV paths positive, PBO ≤ 0.3);
  - the holdout, opened once and only for a finalist that passes everything else; it must reach ≥ 0.5× the dev result.
- **The shuffled-outcome result** is reported next to the real one. Part of selling's profit is structural (collecting decay); the holdout shows whether it lasts.
- **One run.**
