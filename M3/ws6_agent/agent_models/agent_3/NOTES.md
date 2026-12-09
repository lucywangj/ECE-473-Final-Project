# Approach (model.py)
1. **Mean (per station/kind):** ridge (alpha=5) of the CLI value on the 5 NWP forecasts (a
   missing model is filled with the mean of the others), persistence (last CLI − ensemble
   mean) and sin/cos of the day of year.
2. **Recent-error correction:** base-model residuals on days whose CLI was public at T, rebuilt
   from `last_cli_*` (latest residual + EWMAs with 3- and 15-day half-lives). A small ridge
   fit on out-of-fold base predictions (8 time folds) maps them to a mean shift (r≈0.3).
   This cut holdout log-loss from 0.3536 to 0.3481.
3. **Scale:** log|OOF residual| ~ log(1 + inter-model spread) + season, with a per-station
   multiplier fit by Student-t likelihood (df=6).
4. **Buckets:** P = F_t((hi+0.5−μ)/σ) − F_t((lo−0.5−μ)/σ); each event sums to ≈1.
5. **Market blend:** when a quote exists (spread ≤ 25¢, age ≤ 90 min),
   logit p = 0.15·logit(model) + 0.85·logit(mid) (mid clipped to [.005, .995]); else model.
6. **Fallbacks:** unseen station → pooled model, σ×1.2; no forecasts → last CLI, σ=8; never NaN.

# Validation (fit on dates ≤ 2026-02-28, holdout 2026-03-01 → 06-30)
| set | model only | model+mid blend | market mid |
|---|---|---|---|
| all holdout buckets (n=4728) | 0.3481 | 0.3405 | n/a |
| buckets with a quote (n=1312, May 15–Jun 30) | 0.3452 | **0.3178** | 0.3189 |
- I tuned the blend weight on this same priced holdout (0.5: .3229, 0.75: .3181,
  0.85: .3178, 0.9: .3188), so expect roughly no gain over the mid out of sample.
  Ridge alpha (1–100) and t df (4–30) change the result by ≤ 0.001.
- Model-only calibration on all holdout buckets (pred/obs): ≤2% .009/.007, 2–5% .034/.022,
  5–10% .073/.101, 10–20% .149/.138, 20–35% .272/.258, 35–50% .404/.434, 50–70% .576/.592.
- Blended calibration on quoted buckets (pred/obs): <5% .019/.008, 5–20% .115/.093,
  20–50% .320/.314, >50% .642/.686.
- Simulated taker at w=0.85: 9 trades, net ≈ $0. At w=0.75: 29 trades, −$1.2. The model alone
  has no reliable edge against the ask or bid.

# Known weaknesses
- The features (1–2-day-old NWP runs, no same-day observations) know less than the market.
  The model alone is about 0.026 nats worse than the mid, so the result depends on the blend.
- There are only about 6 weeks of quotes, all in late spring. The blend weight and tails are
  untested for Jul–Dec, and blended tails below 5% run high.
- Bias drifts by season (holdout: DEN −0.9 °F, EWR −1.4 °F), and the EWMA only partly corrects
  it. The correction needs contiguous daily rows in the input.
- KXLOWTEWR has no Kalshi train data, so its bucket probabilities are unvalidated.
- A single t shape; no regime-dependent skew (SFO marine layer, DEN cold fronts).
