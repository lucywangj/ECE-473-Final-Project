# agent_1 forecaster: notes

## Approach (`model.py`)
1. **Weather model (one per station and kind, EMOS-style).** Each NWP `fc_*` is bias-corrected with a
   recency-weighted mean error (half-life 730 d). The bias-corrected ensemble mean is the base.
   A ridge regression on the residual `y - ens` uses: per-model deviations from ens, ens x sin/cos(doy)
   (seasonal bias slope), sin/cos(doy), and persistence (`last_cli_<kind>` - ens). A missing model is
   imputed with ens.
2. **Scale.** log|out-of-fold residual| is regressed on log(1+model spread), season and number of
   missing models. A multiplier is fit by t-likelihood. Predictive dist = Student-t(df=6) on
   integers (+/-0.5 continuity), integrated over each bucket, so each event's buckets sum to 1.
3. **Market step (only when an event has >=2 two-sided quotes, spread <= 25c).** Fit a t-distribution
   (mu_m, s_m) to the quoted mids by grid search. New mean = a*mu_m + (1-a)*mu_model with
   scale s_m. Then for each quoted bucket, logit-pool with its mid (weight w). Highs: a=0.9, w=0.7
   (the 06:00 day-of market knows more than our 1-2-day-old NWP runs). Lows: a=0.5, w=0.4 (the
   18:00 day-before market is weaker). Unquoted buckets get the shifted distribution, which keeps it coherent.
4. Fallbacks: unknown station -> fc mean (sigma 4). No info -> 1/n_buckets. Output clipped to [0.01, 0.99]. Runtime about 10 s.

## Validation (fit on dates <= 2026-02-28, evaluated Mar-Jun 2026; `validate.py`)
Integer NLL per station is 2.0-2.5 nats. Holdout residual SD is 2.0-2.9 F.
| bucket log-loss (clipped 0.01/0.99)        | n    | ours   | mid    |
|---------------------------------------------|------|--------|--------|
| priced buckets, final model                 | 1314 | 0.3003 | 0.3044 |
|   highs (CHI, LAX, BOS, HOU)                | 665  | 0.2786 | 0.2784 |
|   lows (AUS, LV, NOLA)                      | 649  | 0.3226 | 0.3311 |
| priced buckets, weather-only                | 1314 | 0.3452 | 0.3044 |
| all holdout buckets, weather-only / final   | 4728 | 0.3657 / 0.3507 | - |
Season check (fit <= 2025-06-30, eval Jul-Dec 2025, CHI/LAX): weather-only LL 0.360, so no seasonal breakdown.
Calibration (pred/obs by bin): .009/.018 .034/.030 .074/.062 .150/.146 .269/.259 .403/.428 .585/.627
.797/.727. Good in the middle, slightly overconfident in the extreme tail. Taker sim: 23 trades, about -$0.12.

## Known weaknesses
- The market-blend parameters (a, w) were tuned on only about 6 weeks of quotes (May 15-Jun 30) in the
  same holdout they are reported on, so the edge over the mid is optimistic. The mid-only result is a
  fair lower bound. The tuned params are mild and close to "trust market for highs".
- For highs, weather-only is clearly worse than the mid. The features have no same-morning info.
- No Kalshi history for SDF lows, and no prices before mid-May. The Jul-Dec test period (fall fronts) is
  only covered by the season check above.
- Student-t(df=6) tails may underweight rare busts (front timing across midnight LST).
