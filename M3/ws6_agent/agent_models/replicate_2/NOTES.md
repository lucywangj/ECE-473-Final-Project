# Kalshi temperature forecaster: replicate_2 (EWR/TTN/SDF/SAN highs and lows)
## Approach
- One model per (station, kind), plus pooled-by-kind and global fallbacks for unseen stations (scale x1.3).
- **Mean:** ridge regression of the CLI value on the NWP ensemble mean, each model's deviation from it
  (a missing model gets 0, so it falls back to the ensemble), an NBM-present flag, the last CLI high and low,
  and 2-harmonic day-of-year terms. Training rows are recency-weighted (half-life 365 d).
- **Online bias correction:** `last_cli_*` (public at T) reveals each earlier day's outcome. Residuals
  (train history plus earlier rows in the prediction batch, only dates <= `last_cli_date`) feed an EWMA
  (half-life 10 d, shrunk toward 0 with a pseudo-count of 4) that is added to the mean. This was the largest
  gain. Station biases drift for months, e.g. SAN low ran -3 to -5 F from mid-2025 to early 2026.
- **Spread:** log|resid| is regressed on the inter-model spread and seasonality, giving a heteroscedastic
  scale with an empirical calibration factor x0.9. The predictive distribution is a Student-t (df=6) on a
  latent continuous value, discretized to integer F with P(Y=k)=F(k+.5)-F(k-.5), then integrated over
  [lo-.5, hi+.5]. Bucket probabilities are renormalized within each event.
- Fallbacks: no NWP gives persistence + seasonality; nothing at all gives climatology; any failure gives 1/n per event.
  The market bid/ask is not used. Train has no Kalshi data for these series, so no blend could be fit.
## Validation (fit on dates up to the cutoff, scored on the later period; `python validate.py`)
Train has **no bucket or price data** for these series, so the market mid cannot be compared.
Buckets are synthetic, Kalshi-style: 2 tails plus 4 two-degree interior bins centered on the raw ensemble mean.
Baseline: a uniform 1/6 per bucket scores 0.451.

| Holdout | MAE (raw ens) | int. log-score | 50% / 80% PIT cover | bucket log-loss |
|---|---|---|---|---|
| Mar-Jun 2026 (fit <= Feb 28) | 1.65 (1.87) | 2.162 | 0.53 / 0.83 | **0.379** |
| Jul-Dec 6 2025 (fit <= Jun 30 2025, season-matched) | 1.53 (1.77) | 2.088 | 0.51 / 0.80 | **0.370** |
- Without the online bias correction, bucket log-loss was 0.392 and 0.397.
- Calibration (Jul-Dec 2025, mean predicted vs observed frequency): 0.022/0.023, 0.091/0.094, 0.221/0.212,
  0.384/0.388, 0.534/0.540. Mar-Jun 2026 is similar (0.025/0.022, 0.094/0.089, 0.222/0.209, 0.361/0.383).
- Tuning was a small grid on both folds: t df 4-10, EWMA half-life 7-30, inflation 0.85-1.0. The optimum is flat.
- The final model is refit on all of train (through 2026-06-30). Fit plus prediction takes about 25 s.
## Known weaknesses
- No comparison with the market mid was possible, and the bucket ladder is synthetic. Real Kalshi ladders may
  sit off-center, which leaves more mass in the tails, where the t-tail shape matters most.
- The online bias needs the prediction batch to contain consecutive days. If `predict` is called one day at a
  time, the correction is stuck at its 2026-06-30 value (still shrunk, and only stale bias remains).
- The bias correction can chase noise after abrupt pattern changes, and it ignores the regime cause (station or
  model changes). SAN low and SDF high still had residual bias of -0.5 to -0.9 F in the holdout.
- There are no Kalshi-specific rules quirks (for example, CLI revisions). The seasonal harmonics rest on
  about 2.5 years of data. Early-winter (Nov-Dec) scale is extrapolated from only two prior winters.
