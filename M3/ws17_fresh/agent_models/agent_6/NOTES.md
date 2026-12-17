# Kalshi temperature forecaster: notes

## Approach (`model.py`)
1. **Predictive distribution of the integer CLI value**, one model per kind (high or low), pooled over stations.
   - Anchor = NBS calendar-day max/min (`nbs_cday_*`), falling back to MOS or NWP.
   - Mean = anchor + Ridge (standardised features) + 0.5 x shallow HistGBM on the ridge residual.
     Features are deltas to the anchor (NBS txn, GFS/NAM MOS, 5 NWP models, with NaN flags), model spread,
     `mos_nbs_sd`, pd1 shares, obs (temp vs anchor, dewpoint depression, wind, sky, 3 h change),
     last CLI vs anchor, `obs_max_since_midnight` (highs), station dummies x seasonal harmonics.
   - **Recent-bias feature**: shrunk 21-day mean of (CLI - anchor) for that station, using only CLI dates
     <= the row's `last_cli_date`. It is computed from train `y` plus the `last_cli_*` values in the inputs,
     so it has no leakage and works when `predict` is called for one date at a time. Added because the NBS bias drifts
     (e.g. high bias fell ~1 F in 2026Q2). It improved the holdout LL from 0.3835 to 0.3760 (ridge only).
   - Scale: Ridge on log|out-of-fold residual| (spread, nbs_sd, season x station, obs), times a multiplier
     chosen by OOF integer log-likelihood. Student-t (df=6) tails.
   - Highs: truncated below `obs_max_since_midnight - 1.5`. Bucket P = P(lo-0.5 < Y < hi+0.5), renormalised per event.
2. **Market stack** (where both bid and ask exist): logit p = 1.0*logit(mid) + 0.22*logit(model) + 0.22.
   The coefficients were fit out of sample (weather model fit on data up to 2026-02-28, stack fit on the
   May 15–Jun 30 priced holdout). Date-split 2-fold CV gave 0.3416 vs 0.3444 for the mid. A one-sided quote bounds the model softly. Events with every bucket
   priced are renormalised. Without quotes, the weather model is used alone.

## Validation (fit up to 2026-02-28, test Mar–Jun 2026; 3996 bucket rows, 1151 with quotes)
| | all buckets | priced rows | priced, high | priced, low |
|---|---|---|---|---|
| weather model alone | 0.3733 | 0.3882 | 0.3529 | 0.4366 |
| model + market stack | 0.3599 | **0.3415** | 0.3241 | 0.3654 |
| market mid | n/a | **0.3444** | 0.3258 | 0.3700 |
Calibration of the weather model alone on the holdout (mean p vs hit rate):
.021/.016, .095/.092, .225/.251, .368/.351, .550/.452 (n=31), .835/1.00 (n=8). It is well calibrated overall.
With the stack, the taker rule made 10 trades for +$2.55. The weather model alone made 503 trades for -$7.29, so do not trade on it alone.
Point error of the weather model on the holdout: RMSE 2.2 F (highs) and 2.5 F (lows), against 2.8 / 3.6 F for raw NBS MOS.

## Known weaknesses
- The weather model alone is clearly worse than the market (0.388 vs 0.344). The market is sharper: buckets it
  prices at 0.48 hit 52%, where we give about 0.32. It probably uses newer runs or intraday data that we do not have. Most of the
  edge over the mid is a small model tilt on top of it. The stack weights come from only about 1151 rows (6 weeks, early summer).
- Lows (decision time 18:00 the day before) are the weakest part, especially OKC.
- Tested only on Mar–Jun. The test period (Jul–Dec) has frontal winter days, where t-tails and the
  obs-max truncation matter more. SDF and SAN have no Kalshi train data, but the weather model covers them.
- Unseen stations use the pooled model with no station effect. The recent-bias feature needs recent `last_cli_*` rows in the inputs, and after a long gap it is 0.
