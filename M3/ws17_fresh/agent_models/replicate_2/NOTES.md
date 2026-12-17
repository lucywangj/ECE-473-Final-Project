# Kalshi temperature forecaster: NOTES
## Approach
- One model per kind (high / low), pooled over SDF, TTN, EWR, SAN with station one-hot columns.
- Anchor = NWS NBS MOS (`mos_nbs`; if missing, fall back to the mean of the other MOS/NWP values, then last CLI, then 60).
  Target = y - anchor. Features are expressed relative to the anchor: GFS/NAM MOS, NBS CLI-day max/min,
  the 5 NWP model values plus their mean and spread, `mos_nbs_sd`, obs (temp, dewpoint depression, wind, sky, 3h change),
  last CLI high/low, `obs_max_since_midnight` (highs), and day-of-year sin/cos.
- Mean = 0.3 * ridge (median imputation + missing flags) + 0.7 * HistGradientBoosting; recency weights with a 365-day half-life.
- Spread: a HistGB (absolute-error loss) predicts |residual| from the same features plus |predicted shift|, fit on
  out-of-fold residuals (5 contiguous time blocks). The predictive CDF is the kernel-smoothed empirical distribution of
  out-of-fold standardized residuals (so skew and fat tails come from the data), scaled by the predicted sigma, then
  discretized to integer °F.
- For highs, mass below `obs_max_since_midnight - 1` is cut to almost nothing (in train, y >= obs_max - 1 always holds).
- Bucket probability = sum of the integer pmf over [lo, hi], clipped to [0.005, 0.995]. Each event sums to about 1.
- No Kalshi data in train (buckets.csv is empty), so the market is not an input. Rows are scored independently, so
  `predict` works one date at a time (single-date output matches batch). An event with no feature row gets 1/n per bucket.
- Runtime: build plus predict takes about 50 s on CPU. Threads are capped (OMP_NUM_THREADS=1) to avoid contention.
## Validation (`_val.py`)
I could not compare against the market mid: train has no Kalshi quotes for these series. Instead I scored on synthetic
6-bucket events shaped like the samples (2 °F inner buckets plus tails, centred on floor(mos_nbs)). Metric: per-bucket
log-loss, clipped to [0.01, 0.99]. Baseline: a Gaussian around NBS MOS with a bias and sigma per kind, both fit on train.

| Holdout (fit on dates before it) | model | NBS-Gaussian | high | low | integer log score |
|---|---|---|---|---|---|
| Mar–Jun 2026 (fit ≤ 2026-02-28) | **0.3525** | 0.4207 | 0.350 | 0.355 | 2.09 |
| Jul–Dec 2025 (fit ≤ 2025-06-30) | **0.3619** | 0.4083 | 0.347 | 0.377 | 2.11 |

- Reliability on Mar–Jun 2026, as forecast bin → observed frequency: 0.018 → 0.018, 0.097 → 0.092, 0.22 → 0.22,
  0.38 → 0.39, 0.55 → 0.52, 0.81 → 0.80, 0.98 → 1.00. Calibration is good, including the tails.
- PIT: about 29–31% of outcomes fall below the 25th percentile and about 15–16% above the 75th. So the forecasts run
  slightly warm on holdout (I did not break this down by station or measure its size in °F).
- Tuning was minimal (blend weight 0.3 vs 0.5/0.75, half-life 365 d vs none, sigma x1.0 vs 1.08), checked on both holdouts.
## Known weaknesses
- The market is not used. With no price history to fit a blend, I left it out; mixing in the mid would probably help
  where quotes exist.
- The slight warm bias and residual seasonal drift are uncorrected. Only about 2 Jul–Dec seasons are available for training.
- Stations not in train get no station offset and may be overconfident. If the MOS anchor is missing, the fallback is crude.
- The highs truncation assumes the CLI max is at least the METAR max minus 1 °F, which can fail if the data is in error.
- The lows model uses no target-day observations (decision is at 18:00 the day before), so late-day fronts that set the
  midnight-to-midnight low are only partly captured.
