# Agent 6 forecaster: NWP ridge + Student-t + market logit stack

## Approach
1. **Location**: ridge regression per (station, kind) of the CLI value on the 5 NWP forecasts
   (missing models imputed as ensemble mean + that model's mean offset), persistence
   (last CLI value of same kind minus ensemble mean), and 2 seasonal harmonics of doy.
   Fitted on all rows with at least 2 forecasts (2024-02 onward). Unseen (station, kind) falls back to a pooled per-kind model;
   rows with no forecasts get persistence with scale 6 °F.
2. **Spread**: Student-t (df=6). log-scale is linear in log(ensemble spread) and the seasonal
   harmonics. Fitted by maximum likelihood on the *discretised* integer outcome using
   out-of-fold (5 contiguous folds) locations, so the scale is not overconfident.
3. **Buckets**: P = F(hi+0.5) − F(lo−0.5), so a full event sums to 1 by construction.
4. **Market stack**: when a quote exists, logit(p) = c + a·logit(model) + b·logit(mid).
   (c,a,b) are fitted inside `build()` on priced train buckets (2026-05-15 → 06-30). The weather
   model used for that fit is refit on dates before the first priced date only, so the
   stack is out-of-sample. Final fit is (0.25, 0.32, 0.93). Without a quote the
   output is the pure model. Outputs are clipped to [0.005, 0.995]. Fit + predict takes about 25 s.

## Validation (holdout)
* Weather model fit ≤ 2026-02-28, scored Mar–Jun 2026 (3996 buckets): point MAE 1.81 °F
  (best single NWP model, NBM: 2.16). PIT coverage of the 50/80/95% intervals is 0.45/0.79/0.96.
  Bucket log-loss is 0.380 over all buckets.
* Priced buckets (n=1151, May 15–Jun 30): **model alone 0.3735 vs mid 0.3444** (model fit ≤ Feb).
  The market is clearly better than the 1–2-day-old NWP runs on its own. Only SEA ties (0.364 vs 0.364).
* Stack (model fit ≤ 2026-05-14, stack evaluated with leave-one-week-out CV on the priced rows):
  **0.3425 vs mid 0.3444**. A fixed logit blend with w_mid=0.8 gives 0.3430.
* Calibration of the model alone (predicted to observed frequency): 0.011→0.013, 0.033→0.038,
  0.073→0.048, 0.147→0.172, 0.276→0.284, 0.399→0.370, 0.56→0.46 (n=41). Calibration is good
  in the tails, with slight overconfidence above 0.5.
* Variants I tried and rejected: recency weighting (half-life 180 or 365 d) was worse, and
  dropping the 2nd harmonic was slightly worse.

## Known weaknesses
* The stack is fitted on only about 6 weeks of late-spring prices from 6 series. The test runs into winter,
  when forecast errors and market behaviour differ, and SAN/SDF have no Kalshi train data at all.
* The edge over the mid is small (about 0.002 log-loss). The model mostly tracks the market,
  so the taker strategy will rarely trade. Stale or wide quotes get no special treatment.
* No intraday observations or fresh model runs are used. Each series has 2.5 years of training,
  so the seasonal bias terms (e.g. MSY/SDF holdout bias around −1 °F) are only roughly estimated.
* Lows decided at 18:00 the previous day have larger errors, and OKC lows are the weakest series.
