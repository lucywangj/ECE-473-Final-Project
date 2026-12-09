# Forecaster for KXHIGHTTTN, KXLOWTBOS/MIN/PHX/CHI/NYC, KXHIGHPHIL, KXHIGHTATL

## Approach (model.py)
- Anchor = NBS CLI-day max/min (`nbs_cday_*`), falling back to MOS/NWP if missing.
- Mean: ridge regression of (y - anchor) on each MOS/NWP forecast's deviation from the anchor
  (NaN -> 0 + missing flag), NBS-vs-cday gap, nbs_sd, doy harmonics, latest obs (temp, dewpoint
  depression, sky, wind, 3h change), last CLI value, and for highs obs_max_since_midnight.
  Separate fits for high and low; prediction = 0.5*pooled model (station dummies) +
  0.5*per-station model. Unseen stations use the pooled model only.
- Spread: ridge on log|out-of-fold residual| (5 time blocks) using forecast spread, nbs_sd,
  season, station, |obs-anchor|, wind; rescaled so standardized residuals have unit sd, x0.95.
- Shape: kernel-smoothed empirical distribution of standardized residuals (heavier tails than a
  Gaussian). Discretized to integer degF; bucket P = mass in [lo, hi], so each event sums to ~1.
- Highs: values below the max observed since midnight LST get only 3% of their mass.
- Market blend: if a two-sided quote with spread <= 0.30 exists, P = 0.4*model + 0.6*mid.
  No quote -> pure model. Any failure -> mid, else 1/n_buckets. Clipped to [0.005, 0.995].
- Works one date at a time (no cross-row features); fit + predict ~20 s.

## Validation (fit on dates <= 2026-02-28, predict Mar-Jun 2026 one date at a time; `final_val.py`)
- Mean MAE (degF): highs 1.60-1.66 vs MOS NBS 1.92; lows 1.62-1.72 vs NBS 2.50.
- All 4530 holdout buckets, model only: log-loss 0.3345.
- 1389 priced buckets (2026-05-15+): model-only 0.3239, **blend 0.3062, mid 0.3094**.
  Model alone beats mid on BOS (0.171 vs 0.198) and MSP (0.309 vs 0.335), loses on CHI/NYC/ATL.
- Calibration (model only, predicted -> observed): 0.008->0.009, 0.033->0.064, 0.073->0.070,
  0.146->0.128, 0.303->0.296, 0.453->0.462, 0.709->0.716, 0.897->0.870. Event sums 1.00-1.02.
- Season check (fit <= 2025-06-30, test Jul-Dec 2025, PHIL buckets only, no prices): 0.353-0.357;
  a slightly narrower scale (x0.9-0.95) was better there, which set the 0.95 factor.
- Blend weight 0.4 was picked on only ~45 priced days (w = 0.3-0.5 all gave 0.306-0.308).

## Known weaknesses
- The 2-5% bin is underpredicted (0.033 vs 0.064 observed), so the near-tails are a bit thin.
- The blend weight and the "model beats mid" result rest on about 6 weeks of May-Jun prices.
  Test is Jul-Dec, and nothing checks how the market behaves then.
- KXHIGHTTTN has no Kalshi train data. Its weather model is fit from TTN features, so it is fine.
- Lows: the decision time is 18:00 the day before, and a late-evening front can set the CLI min
  at the end of the day. The cday-min feature covers this only partly, and NYC/CHI lows are the
  weakest series.
- The spread model is linear in log space. Regime changes such as a station move or a sensor
  bias are not tracked beyond the static ridge fit (no recency weighting; it did not help).
