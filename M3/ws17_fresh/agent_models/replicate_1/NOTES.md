# Kalshi temperature forecaster (KXHIGH/KXLOW: SDF, TTN, EWR, SAN)

## Approach
- Target = CLI value minus NBS MOS (`mos_nbs`; falls back to other guidance if missing).
- Features (all relative to the anchor): NBS CLI-day max/min, GFS/NAM MOS, 5 NWP forecasts
  (missing -> train median), ensemble mean and spread, latest obs temp/dewpoint/wind/sky/3h change,
  last CLI value, highs-only `obs_max_since_midnight` excess, NBS sd, seasonal sin/cos(doy).
- Mean: standardized ridge (alpha=50) per station x kind (pooled-per-kind fallback for unseen
  stations) + 0.5 x a shallow HistGradientBoosting residual correction per kind.
- Spread: Student-t; log-scale linear in log(1+model spread), log(1+NBS sd), season; df fit by
  ML. Fit on **out-of-fold** residuals (5 contiguous time blocks) so the width is honest.
- Integer pmf: P(Y=k) = F(k+.5) - F(k-.5), summed over each bucket's [lo,hi], so an event sums to 1.
- Highs floor: Y >= ceil(obs_max_since_midnight - 1) held in 100% of train; mass below is
  scaled by 0.002 and renormalized. Output clipped to [1e-4, 1-1e-4]. Market bid/ask is not used.
- Robust: per-row, works one target date at a time; missing rows -> uniform over event buckets.

## Validation
No Kalshi train buckets exist for these series, so I could not compare with the market mid.
I scored on synthetic Kalshi-style events (6 buckets: 2 tails + four 2-degree bins
centered on round(mos_nbs)+-1). Baseline = Gaussian around mos_nbs + station bias.
Mean bucket log-loss (clipped to 0.01/0.99):

| holdout (fit on dates before it)  | model  | baseline | MAE model / NBS |
|-----------------------------------|--------|----------|-----------------|
| Jul 1-Dec 6 2025 (season match)   | 0.3631 | 0.4041   | 1.53 / 1.79 F   |
| Mar-Jun 2026 (fit <= Feb 2026)    | 0.3479 | 0.4136   | 1.53 / 2.20 F   |

Central-interval coverage at 50/80/95%: 0.46/0.76/0.93 (2025 fold) and 0.54/0.82/0.95 (2026 fold).
Reliability: p<=0.05 bin had mean 0.015 vs freq 0.028 (2025), 0.017 vs 0.016 (2026);
mid bins are within ~0.02-0.04. Removing the boosting step (HGB_W=0) gave 0.3630/0.3515.
The final model is refit on all train (2024-01 -> 2026-06); build+predict takes about 50 s on CPU.

## Known weaknesses
- No market-price comparison was possible, and the model ignores bid/ask, so it can't use market info.
- With the shorter 2025 training window it was slightly too narrow (tails underpredicted ~2x
  at p<0.05). The final fit uses more data, but winter tails (Nov-Dec cold air, SAN marine
  layer) may still be underdispersed.
- Synthetic buckets are centered on NBS; real Kalshi bucket placement may differ.
- MOS max/min windows differ from the CLI midnight-LST day (lows at midnight, DST shift). This is
  only learned implicitly through cday features.
