# Approach
- One model per kind (high / low), pooled over stations (station is a categorical feature, so
  unseen stations still work). Anchor = NBS MOS (`mos_nbs`), falling back to NBS CLI-day max/min, GFS/NAM MOS, NWP mean.
- Mean: HistGradientBoosting on residual `y - anchor` using NWP forecasts minus anchor, NWP spread,
  MOS GFS/NAM minus anchor, NBS CLI-day max/min, NBS sd/age, latest obs (temp, dewpoint depression,
  wind, sky, 3h change), obs max since midnight (highs), last CLI value, sin/cos day of year.
- Scale: second HGB fit to log|out-of-fold residual| (5-fold), giving a heteroscedastic sigma per row.
- Shape: empirical distribution of standardized OOF residuals (kernel-smoothed, per kind), discretized
  onto integer degrees F, so tails come from the data instead of a Gaussian assumption.
- Highs: CLI max >= round(obs_max_since_midnight) - 1 (true on all train rows); mass below that is cut to 2%.
- Bucket probs = sums of integer mass over [lo, hi], renormalised within each event.
- Where a two-sided quote exists: logit pool, 0.3 * model + 0.7 * mid (weight chosen on holdout).
  Without a quote, the model's own probability is used. Fallback: mid, then 1/n. Output is clipped to [0.005, 0.995].
- Each row only uses its own feature row, so calling predict one date at a time gives the same
  output (checked).

# Validation (fit on dates <= 2026-02-28, test on Mar-Jun 2026)
- Integer MAE: highs 1.51 (NBS MOS alone 1.75), lows 1.83 (NBS MOS alone 2.56).
- Bucket log-loss over all 4728 holdout buckets (model only): 0.3495.
- Priced buckets (n=1312, from 2026-05-15): model alone 0.3445, mid 0.3189, linear 50/50 mix 0.3219,
  **final logit pool (w=0.7): 0.3167**, which beats the mid by 0.002.
- The model alone loses to the mid on LV, MSP and PHL, and beats it on DEN and SEA. SAT and SFO are about even.
- Taker rule on raw model probs (edge > 5c + fee): 459 trades, +$3.99 total, so the model's
  disagreements with the market were slightly profitable even though its log-loss was worse.
- Calibration (holdout, model only), predicted vs observed rate: 0-5% 0.016/0.017, 5-15% 0.096/0.089,
  15-30% 0.222/0.212, 30-50% 0.383/0.396, 50-70% 0.561/0.609. Few buckets are above 0.7.
  PIT deciles are roughly flat. Lows show mild under-coverage in the lowest decile.

# Known weaknesses
- The test period (Jul-Dec) includes summer and autumn, which train covers only in 2024-2025.
  The holdout was spring only. There is no per-season recalibration of sigma.
- The market weight 0.7 was tuned on only about 6 weeks of priced data (1312 buckets), which is noisy.
  With w=0.7, the blend rarely clears the taker threshold.
- KXLOWTEWR has no Kalshi train data. It relies on the pooled low model (EWR features exist).
- Lows measured midnight-to-midnight (fropa / late-evening minima) give fat tails, and the 18:00
  day-before decision time adds uncertainty. PHL lows were the worst series.
- A single residual shape is used per kind. Station-specific skew is only partly captured, through the mean and scale models.
- Wall time is about 60 s (OMP_NUM_THREADS=1 is set because multithreaded HGB was very slow on this machine).
