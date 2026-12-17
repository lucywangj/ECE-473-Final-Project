# Kalshi temperature forecaster (agent_1)

## Approach
- One model per kind (high / low), pooled across stations (station one-hots), so new series work.
- Base = NBS MOS station max/min (`mos_nbs`; fallbacks: median of other MOS/NWP, last CLI, obs).
- Mean: HistGradientBoosting on residual y - base. Features: other MOS/NBS-cday/NWP forecasts
  minus base, NWP spread, NBS sd and age, latest obs (temp, dew-point depression, wind, sky,
  3h change), obs max since midnight (highs), last CLI, sin/cos day-of-year, station.
- Scale: ridge on log|OOF residual| (5 time-block folds) from NBS sd, NWP/MOS spread, season, station.
- Distribution: kernel-smoothed empirical CDF of standardized OOF residuals (85%) + Student-t(5)
  (15%), discretized to integer °F (bucket [lo,hi] = F(hi+.5) - F(lo-.5)). Highs are truncated
  at obs_max_since_midnight (y < max-1 ~ impossible, y = max-1 downweighted).
- Market blend: where a bucket has a quote with spread <= 20c, logit pool of model and mid with
  mid weight 0.9 (highs, the 06:00 market already knows a lot) / 0.7 (lows). Fully quoted events use a
  normalized geometric pool. No quote -> pure model. Missing features -> 1/n_buckets.
- Fit + predict ~45 s on CPU (OMP threads capped at 2; HGB was very slow with default threading).

## Validation (fit on dates <= 2026-02-28, test Mar-Jun 2026; `validate.py`)
- Point: MAE 1.65 (highs) / 1.70 (lows) vs NBS MOS alone 2.20 / 2.49.
- Bucket log-loss, all 4728 holdout buckets: model-only 0.345, final (with mid blend) 0.336.
- Priced buckets (May 15-Jun 30, n=1314): **final 0.3009 vs mid 0.3044**; model-only 0.333.
  - Per series (final vs mid): CHI .2985/.2984, LAX .3065/.3062, BOS .2705/.2694,
    HOU .2393/.2374, AUS .3830/.3901, LV .2439/.2522, NOLA .3581/.3661.
  - The gain comes from the lows. For highs the weather model alone is clearly worse than the mid,
    so the blend there is about equal to the mid.
- Calibration (final, predicted vs observed): .009/.012, .034/.030, .072/.058, .149/.136,
  .274/.243, .405/.462, .561/.693, .721/.729, .852/.864. Tails are well calibrated. There is
  mild under-confidence in the 0.35-0.65 range.
- Model-only event probabilities sum to 1.00. Blended events with partly missing quotes can sum
  to 0.6-1.3 (unquoted buckets keep the model value). I tested renormalizing them and it hurt,
  because the mid carries the market overround.

## Known weaknesses
- The blend weights were tuned on only ~6 weeks of priced data (May-Jun), and the test period
  is Jul-Dec. The weights could be too high or too low for winter regimes.
- The highs model doesn't beat the 06:00 market on its own. Its value is mostly when quotes are missing.
- KXLOWTSDF has no Kalshi train data, so it relies on the pooled low model.
- The lows use only an 18:00 prior-day snapshot. A midnight/late-day frontal low is a tail risk
  that the residual distribution covers only on average.
- Scale and residual shape are pooled within a kind. Station-specific tails are only partly captured.
