# agent_4 forecaster: NOTES

## Approach (model.py)
- One model per (station, kind), fitted on rows that have at least 2 NWP forecasts. Unseen stations fall back to a model pooled over all stations of the same kind.
- Mean: ensemble mean of the 5 NWP fc_* columns plus a Ridge correction. The correction uses each model's deviation
  from the ensemble mean (a missing model is imputed as the mean of the others plus its learned offset), seasonal sin/cos,
  (last CLI - ensemble), the ensemble level, and level x season. The raw NWP biases are large (for example GEM at PHX is -14 F,
  and the highs read 2-3 F cold), and the correction removes them. Recency weights have a 1-year half-life.
- Spread: log|residual| is regressed on season and log(1+ensemble std). The standardized residuals use a Student-t with df=5,
  with the scale fitted by maximum likelihood and then inflated x1.1. Both df and the inflation were chosen on held-out data.
- Buckets: integrate the t over [lo-0.5, hi+0.5] (the CLI value is an integer).
- Market: where a two-sided quote exists (spread <= 15c, age <= 3h), pool in logit space as 0.4*model + 0.6*mid, then
  renormalize each event to sum to 1. With no quote, the output is the pure model.

## Validation (fit on dates <= 2026-02-28, holdout Mar 1 - Jun 30 2026)
Bucket log-loss, clipped to [0.01, 0.99]:
| set | n | model only | blend (w=0.6) | mid |
|---|---|---|---|---|
| priced buckets | 1389 | 0.3224 | **0.3056** | 0.3094 |
| all holdout buckets | 4530 | 0.3432 | - | - |
By series, priced (model / blend / mid): PHIL .361/.335/.325, ATL .403/.361/.353, BOS .185/.184/.198,
CHI .397/.343/.346, MIN .322/.322/.335, NYC .404/.380/.374, PHX .268/.273/.283.
On lows (BOS/MIN/PHX) the pure model beats the mid. On highs and on NYC/CHI the mid is better, and the blend roughly ties it.
- Calibration of the pure model on all holdout buckets (predicted / observed): .007/.007, .033/.047, .072/.082, .148/.155,
  .279/.275, .383/.351, .574/.640, .733/.648, .845/.839. Overall it is well calibrated, with the low tail slightly under-forecast.
- Station-day distribution: MAE 1.4-2.0 F, 90% interval coverage 0.83-0.97 (mean ~0.90), integer NLL ~2.23.
- Season-matched check (fit <= 2025-06-30, test Jul 1 - Dec 6 2025, distribution only): integer NLL 2.167, 90% coverage 0.90.
- Taker simulation on the holdout (edge > 5c after fee): pure model 492 trades, +$18.9 (+3.9c/trade); blend 177 trades, +$7.1.
  This is one 4-month sample, so the figures are noisy.

## Known weaknesses
- Prices exist only from 2026-05-15, so the market weight (0.6) rests on ~1.4k buckets, about 230 events.
- Holdout biases remain at some stations (MDW -1.4 F, PHX/NYC -0.8 F). Residuals are autocorrelated at lag 1, but the
  newest CLI is about 2 days old, and a rolling-bias correction did not help, so it was left out.
- The scale model is smooth in season only. Regime days (fronts, convective highs, radiational-cooling lows) are underspread,
  and at some stations the 90% coverage drops to 0.83.
- TTN has no Kalshi history, so it relies purely on the weather model (that model validated well: NLL 2.16, coverage 0.95).
- Unseen stations use the kind-pooled model, which has no station-specific bias correction.
- validate.py in this folder reproduces the numbers above.
