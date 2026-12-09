# Forecaster notes (agent_2)

## Approach
- Target: residual `y - mos_nbs` (NBS station guidance is the best single predictor; RMSE 1.5-3 F).
- One ridge regression per (station, kind) (alpha=200 on standardized features), plus a pooled fallback per kind
  for unseen stations. Features: NBS CLI-day max/min, GFS/NAM MOS, 5 NWP model maxima/minima (all as
  differences from NBS, NaN imputed with the train median), last obs temp, dew-point depression, wind, sky, 3-h trend,
  last CLI value, obs max since midnight (highs), and sin/cos day of year.
- Scale: log sigma linear in log(NBS sd), log(NWP inter-model spread) and season, fitted per group by Student-t
  likelihood on 5-fold out-of-fold residuals. Pooled t df was about 6.
- Integer predictive pmf: t CDF differenced at k +/- 0.5, then summed over each inclusive bucket [lo, hi]. For highs,
  mass below round(obs_max_since_midnight) - 1 is cut to 2%, because the day's max can't be below what has already
  been observed.
- Market blend: where both bid and ask exist (and spread <= 25c), final = sigmoid(0.25*logit(model) + 0.75*logit(mid)).
  No renormalization afterwards, because it hurt in validation. Output is clipped to [0.005, 0.995]. Missing feature rows
  get 1/#buckets.
- predict is stateless per row and uses only that row's features, so calling it one date at a time is fine.
  Fit plus predict takes about 20 s.

## Validation (fit on dates <= 2026-02-28, evaluate Mar-Jun 2026; `validate.py`)
- Integer log score 1.975, MAE of mean 1.44 F (NBS raw RMSE is worse at every station, e.g. TTN 4.0 vs 2.6).
- Bucket log-loss over all 4,728 train buckets in the holdout: pure model 0.3275; model+mid blend 0.3185.
- Priced buckets only (2026-05-15..06-30, n=1323): **pure model 0.3471, blended 0.3150, mid 0.3154**.
  The pure model only beats the mid at HOU (0.362 vs 0.366). It is much worse at NYC (0.41 vs 0.27) and PHX.
- Blend weight scan on priced buckets: w=0.5 0.3197, 0.6 0.3172, 0.7 0.3155, 0.8 0.3148. I chose 0.75.
  This is tuned on the same 47 days, so it is slightly optimistic.
- Calibration (pure model, all holdout buckets): predicted/observed 0.016/0.008, 0.094/0.088, 0.225/0.235,
  0.382/0.386, 0.578/0.588, 0.753/0.812 (n=32). Calibration is good, with a slight lean too heavy in the low tail.
  Event sums are 1.00-1.01.
- Second holdout (fit <= 2025-06-30, test Jul-Dec 2025, the same season as the scored test): integer log score 1.874
  at alpha=200 vs 1.934 at alpha=5. Alpha was chosen from this holdout and the Mar-Jun one.

## Known weaknesses
- The market mid beats the stand-alone model. Most of the edge vs the mid probably comes from the blend, and the
  blend weight was fit on only about 47 priced days, so expect roughly mid-level log-loss rather than a clear win.
- After blending, bucket probabilities in an event no longer sum to exactly 1.
- Season terms come from only about 2.5 years of data. Station biases drift (e.g. SFO +1.3 F in the H2-2025 holdout).
- Lows: an evening frontal passage can set the CLI minimum near midnight at the end of the day. Only NBS cday_min
  captures this, and the t tails may be too thin for those cases.
- KXLOWTTTN has no Kalshi data, so its buckets are judged only on weather skill (TTN residual RMSE about 2.6 F).
- Scipy warns about the NumPy version mismatch. This is harmless.
