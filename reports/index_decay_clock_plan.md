# Intraday time decay: how it will be settled (fixed 8 Dec 2026, before any sensitivity result)

**Why this matters:** the frequency study prices option trades with one full day of time decay per
6h15m session ("session" clock, cautious). If real Nifty premiums lose less value during market
hours, every option result in the study is too harsh. Published studies point that way, for S&P 500
options and for Nifty options (2017–2020): option buyers lose overnight and do better intraday. This
is indirect evidence; it does not measure Nifty's intraday decay.

**Clock family:** days to expiry at `m` minutes into the session = `dte + s × (1 − m/375)`.
- `s = 1.00`: session clock (cautious, the current gate basis).
- `s = 0.66`: decay follows where Nifty's price variance happens. On dev-period weekdays, 34% of
  daily variance is overnight.
- `s = 0.26`: calendar clock, 6h15m of a 24-hour day (optimistic).

**What runs now (report-only):** the same out-of-fold trades of the base study are repriced under
the three clocks.
- The models stay trained on session labels.
- Nothing is added to the trial ledger.
- No gate changes.
- These numbers cannot pick the clock.

**What would settle it (needs the owner's permission to download):** NSE's daily F&O bhavcopy has
each option's first-trade (open) and last-trade price.
1. Use contracts that meet all of these:
   - Nifty, 1–7 days to expiry, not expiry day;
   - strike within 100 points of the 09:15 index;
   - traded that day.
2. Compute the implied volatility at the open under clock `s`, and at the last trade.
3. Choose `s*` so that the median open→close change of (implied vol / India VIX) is zero. With that
   `s*`, the pricing prices both ends of the day correctly on average.
4. Clip `s*` to [0.26, 1.00].

**Rule, fixed now:**
- Use the measured `s*`, never one picked from results.
- If `s* < 1`, re-run the whole frequency study under `s*` as variant `clock`.
- That run adds 54 more trials to the ledger and uses the same gates.
- The holdout is still opened only once, and only for a finalist that passes everything else.
- If `s* ≥ 1`, the session clock stands and the NO_GO stands.
