# Agent 5 forecaster: KXHIGHTEWR, KXHIGHTSAN, KXLOWTDC, KXLOWTATL, KXLOWTMIA, KXHIGHTOKC, KXHIGHAUS, KXHIGHDEN
## Approach (model.py)
- **Mean**: a ridge regression for each (station, kind), fit on all of train with recency weights (half-life 550 d). Inputs:
  the NWP ensemble mean (the mean of the available `fc_*`), each model's deviation from that mean (so the per-station
  model weights are learned, and a missing model contributes 0), persistence (`last_cli - ens`), 2-harmonic
  day-of-year terms, and a **recent-bias** feature. That feature is a recency-weighted (half-life 4 d, 14-d window)
  mean of (observed CLI − ensemble forecast) over the past days whose CLI was public at T (date ≤ `last_cli_date`).
  It is computed only from the rows passed to `predict`. The feature cut holdout bucket log-loss by about 0.007.
- **Spread**: Student-t (df=6). Its log-scale is a ridge on NWP inter-model spread, season, and has_fc, then rescaled
  by maximum likelihood. Holdout log-loss barely changes across df from 3 to 50.
- **Buckets**: P = F(hi+0.5) − F(lo−0.5) on the integer CLI value, so tails are handled and an event sums to about 1.
- **Market**: where a two-sided quote exists (spread ≤ 0.30), the model probability is blended in logit space with the
  mid at weight 0.65 on the mid. Without a quote, the model probability is used alone.
- **Fallbacks**: a station not seen in train uses the pooled per-kind model. Missing forecasts fall back to
  persistence. Any other failure gives uniform 1/n_buckets. Output is clipped to [0.01, 0.99].
- **Runtime**: about 7 s for build plus predict.
## Validation (fit on dates ≤ 2026-02-28, holdout Mar 1 – Jun 30 2026)
| set | n buckets | model | mid | blend w=0.65 |
|---|---|---|---|---|
| all holdout buckets | 3996 | 0.3639 | – | – |
| priced (≥ 2026-05-15) | 1248 | 0.3702 | 0.3431 | **0.3412** |
- Model alone vs mid on priced buckets by series: AUS 0.344/0.309, DEN 0.343/0.330, OKC 0.440/0.377,
  ATL 0.359/0.357, DC 0.348/0.308, MIA 0.422/0.408. **The model alone loses to the mid in every series.**
- Blend weight vs log-loss: w=0.3 → 0.351, 0.5 → 0.344, 0.7 → 0.341, 0.8 → 0.341. w was picked on this same
  holdout, so the blend's edge over the mid (about 0.002) is optimistic and is within noise.
- Calibration of the model alone on the holdout (mean predicted vs observed frequency): (0, .05] 0.019/0.023;
  (.05, .15] 0.095/0.084; (.15, .3] 0.225/0.230; (.3, .5] 0.376/0.373; (.5, .7] 0.58/0.54 (n=52).
  Event sums are 1.005 ± 0.006.
- Seasonal check in the test-like season (fit ≤ 2025-06-30, test Jul 1 – Dec 6 2025, AUS+DEN buckets, n=1908):
  log-loss 0.361. Calibration was again close: (0, .05] 0.021/0.019, (.15, .3] 0.224/0.227, (.3, .5] 0.379/0.375.
## Known weaknesses
- The model has no intraday or overnight information. For highs at 06:00 local, the market is clearly sharper
  (largest gap: OKC and DC).
- The blend is per bucket and not renormalized, so blended event sums are only roughly 1 (0.75–1.2 on the samples).
  Renormalizing over partially quoted events hurt on the holdout.
- The recent-bias feature needs the preceding days' rows in the `features` frame. If predict is called one date at
  a time, the feature is 0 (has_rb=0) and the model falls back to the bias-free mean, which is about 0.007 worse.
- Under-dispersed for some highs (EWR/DEN holdout RMSE ~3.1 °F vs t-scale ~1.9). Seasonal bias drift (EWR −1.5 °F in spring). The mid-price and spread selection used only
  about 6 weeks of priced data, and 3 of the 8 series have no market data at all in train.
- No special handling of stale quotes (`quote_age_min`) or of very wide spreads, beyond the ≤ 0.30 cut.
