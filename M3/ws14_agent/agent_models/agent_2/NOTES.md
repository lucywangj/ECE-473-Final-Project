# Kalshi temperature forecaster: notes

## Approach (model.py)
1. **Mean model**: for each (station, kind), a ridge regression (alpha=10, standardized inputs,
   1-year half-life recency weights) of `y - ens` on: the 5 NWP forecasts minus their mean
   (missing models imputed with that mean), the ensemble mean `ens`, last CLI minus `ens`,
   sin/cos(doy), and the mean pd1 share. Because the target is `y - ens`, shrinkage pulls the
   prediction toward the raw ensemble mean and not toward a constant.
2. **Spread model**: E|resid| is linear in (1, sin, cos doy, inter-model NWP std), giving sigma.
3. **Shape**: a weighted empirical distribution of standardized residuals, smoothed with a KDE
   (bw 0.35, variance-preserving) and tabulated as a CDF. It keeps skew and fat tails. Bucket
   P = F(hi+0.5) - F(lo-0.5), so the buckets in an event sum to 1.
4. **Market step (only when quotes exist)**: per event, a grid search finds the location shift
   and scale (0.75/1/1.33) whose bucket probabilities best fit the quoted mids under
   cross-entropy. A Gaussian prior on shift/sigma (lam=0.3) and on log-scale keeps the fit
   close to the model. The adjusted distribution then prices every bucket. Quoted buckets are
   finally blended as 0.7*model + 0.3*mid.
5. **Fallbacks**: an unseen station uses a model pooled by kind. A row with no NWP is centred on
   persistence with sigma=7. A row with no features is centred on the bucket ladder with
   sigma=8. If an exception occurs, each bucket gets 1/n_buckets. Output is clipped to
   [0.005, 0.995]. Fitting plus prediction takes about 10 s.

## Validation (fit on dates <= 2026-02-28, score Mar 1 to Jun 30 2026; `validate.py`)
| set | model LL | mid LL |
|---|---|---|
| quoted buckets (n=1323) | **0.3097** | 0.3154 |
| all buckets (n=4728) | 0.3290 | n/a |
| NWP-only model (no market step), quoted | 0.3379 | 0.3154 |

* Per series, model vs mid on quoted buckets: MIA .306/.307, NY .265/.273, DC .366/.368,
  PHX .276/.272, HOU .351/.366, LAX .273/.290, SFO .310/.312.
* Calibration on all holdout buckets (mean p / hit rate): <.02: .008/.007, .02-.05: .033/.026,
  .05-.1: .074/.073, .1-.2: .146/.141, .2-.35: .276/.275, .35-.5: .413/.432,
  .5-.7: .574/.564, .7-.9: .77/.77, >.9 (n=10): .95/.80.
* Taker rule (edge > 5c after fee) on holdout quotes: 80 trades, +$2.08 (small sample).
* Seasonal check without prices: fit <= 2025-06-30, score Jul to Dec 2025 (NY, MIA, LAX
  buckets): all-bucket LL 0.330.
* Hyperparameters were tuned on this one holdout: alpha in {0.3..30}, half-life {365, inf},
  KDE bw {0.2, 0.35, 0.5}, lam {0.1, 0.3, 1}, w {0.2, 0.3, 0.5}, sigma multiplier
  {0.9, 1, 1.15}. The final model is refit on all of train.

## Known weaknesses
* Without quotes the NWP-only model is clearly worse than the market (0.338 vs 0.315). The
  inputs are 1-2 day old runs, while the market sees fresher runs and morning observations.
  Most of the edge comes from the market step.
* The market tuning used only about 3.5 months of prices (spring), and the test period is
  summer to winter. lam and w could be off for that period.
* TTN lows have no Kalshi train data, so their market behaviour is untested. The weather model
  for TTN is fitted the same way as for the other stations.
* A linear spread model with one shared shape per station cannot capture regime-specific tails,
  such as marine layer at LAX/SFO (sigma was underestimated there in spring) or frontal
  timing for lows.
* There is no special handling for stale quotes or wide spreads. A stale mid gets the same
  weight as a fresh one.
