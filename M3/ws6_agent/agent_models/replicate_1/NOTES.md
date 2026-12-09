# Forecaster notes (KXHIGH/KXLOW: EWR, TTN, SDF, SAN)

## Approach
- One model per (station, kind). Inputs: the 5 NWP max/min forecasts. Each gets its training-mean
  bias removed, and a missing model is filled with the ensemble mean of the others. Also used:
  ensemble-minus-climatology, last CLI value minus climatology (persistence), and doy harmonics.
  The mean comes from a ridge regression (lambda=20, standardised features).
- **Online bias tracking:** y for past dates is rebuilt from `last_cli_high/low` (it matches the CLI 99.8% of the time).
  The mean is shifted by 0.75 x the EWMA (half-life 10 d) of recent residuals that were known at T
  (lag 1 day for highs, 2 days for lows). The residual history is seeded with time-blocked
  out-of-fold train residuals. The model is frozen, and this step only uses information that was public at T.
  It matters because NWP biases drift by several °F between years (e.g. SAN lows: -3°F in 2024, +2..3°F in late 2025).
- **Predictive distribution:** Student-t. The log-scale is linear in log(1 + model spread) and the annual
  harmonics. nu, scale and coefficients are fit by MLE on out-of-fold residuals after the correction.
  It is discretised to integers (P(Y=k) = F(k+.5) - F(k-.5)) and summed over each inclusive bucket.
  Each event's probabilities are renormalised to sum to 1, then clipped to [0.002, 0.998].
- Fallbacks: unseen station -> pooled per-kind model (1.5x scale); all forecasts missing -> climatology+persistence (2x scale);
  no feature row -> wide t centred on the bucket ladder. predict never raises an exception.
- **Market bid/ask is NOT used.** train/buckets.csv is empty (no bucket or price history for these series), so a blend with the mid could not be validated.

## Validation (`validate.py`)
There are no Kalshi train rows, so the **mid comparison could not be run**. Instead I scored on synthetic
Kalshi-style ladders (6 buckets: 2 tails + 4 two-degree buckets, centred on the raw ensemble with a random
shift of +-2) and on the integer log score.
| fold (fit on dates before the holdout) | bucket log-loss | int log-score | MAE °F | mean bias |
|---|---|---|---|---|
| Mar-Jun 2026 (fit <= 2026-02-28)   | 0.360 | 2.126 | 1.63 | +0.19 |
| Jul-Dec 2025 (fit <= 2025-06-30; test season) | 0.361 | 2.126 | 1.60 | +0.15 |
Without online bias tracking: 0.373 / 0.385 (MAE 1.75 / 1.80). The ALPHA/half-life/ridge grid was flat near the optimum.
Calibration (Jul-Dec 2025): predicted 0.016/0.095/0.225/0.372/0.559/0.750 vs observed
0.016/0.090/0.222/0.382/0.539/0.867 in bins <5%,5-15,15-30,30-50,50-70,>70% (n=2886..30).
The PIT is close to uniform, with a slight excess in the lower deciles (a residual warm bias of about 0.2°F).

## Known weaknesses
- No market data in train. I could not benchmark against the mid or learn when to defer to it, and the
  synthetic ladders may be centred differently from the real ones.
- The online correction needs a contiguous run of recent feature rows. If predict is called on isolated days, it
  uses the train-end EWMA decayed toward 0, i.e. the static model.
- A single global t per group. Regime-specific tails (frontal passages, marine layer at SAN) are only partly captured
  by the spread term. Values above 0.7 are slightly under-confident and sparse.
