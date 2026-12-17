# Agent 5 forecaster: KXHIGH{TEWR,TSAN,TOKC,AUS,DEN}, KXLOWT{DC,ATL,MIA}

## Approach (model.py)
1. **Baseline**: the NBS 3-hourly CLI-day max/min (`nbs_cday_max`/`nbs_cday_min`), the best single forecaster in train
   (resid sd about 2.0 for lows and 2.4–2.8 for highs, but highs are biased about +2 °F because 3-hourly sampling misses the peak).
2. **Mean**: ridge (alpha=300) on y − baseline, using deviations of MOS (NBS/GFS/NAM) and the 5 NWP maxima/minima from the baseline
   (plus missing flags), the latest ob (temp, dewpoint depression, wind, sky, 3 h change), the last CLI value, `obs_max_since_midnight`
   (highs), and seasonal sin/cos. Final mean = 0.5·(per-station ridge) + 0.5·(pooled-by-kind ridge with station dummies).
   A station not seen in train falls back to the pooled model with a wider scale.
3. **Scale**: Student-t (df=5). log σ = station constant + b·log(NBS sd) + c·log(spread across all forecasts) + seasonal terms.
   It is fit by maximum likelihood of the *integer* outcome on time-blocked out-of-fold residuals.
4. **Integer distribution** P(Y=k) over −60..140 °F. For highs, mass below `obs_max_since_midnight` is multiplied by 0.03,
   because y < that floor happened in only 26 of 4540 train days. Each bucket's probability is the sum of P(Y=k) over k in [lo, hi],
   so each event sums to about 1.
5. **Market pooling**: when a bucket has bid and ask, logit p = (1−w)·logit(model) + w·logit(mid), with w=0.85 for highs and 0.70 for lows.
   Without a quote, the model probability is used alone. Probabilities are clipped to [0.01, 0.99], and `predict` never raises.
   Each date's row is handled on its own, and a one-date call matches a batch call exactly.

## Validation (fit on dates ≤ 2026-02-28, holdout Mar–Jun 2026, 8 stations × ~120 days)
- Integer-outcome NLL 2.147, MAE 1.68 °F, mean σ 1.81. The PIT deciles are roughly flat
  (109 132 87 98 101 94 94 86 93 80), with a slightly heavy lower tail.
- Bucket log-loss over all 3996 holdout buckets, model only: 0.3675.
- On the 1248 **priced** buckets (279 events, 2026-05-15 → 06-30):
  mid **0.3431**, model alone 0.3822, pooled with w=0.3/0.5/0.7: 0.359/0.350/0.344, **final pooled (0.85/0.70): 0.3420**.
  A second check refit on ≤ 05-14 and scored 05-15 → 06-30: model 0.3805, mid 0.3431, pooled 0.342.
  Logistic stacking with date-blocked CV gave 0.3427 (coefficients lp 0.17, lm 0.94), which agrees.
- By series, the model alone vs the mid: lows are close (MIA 0.409 vs 0.408, DCA 0.335 vs 0.308, ATL 0.375 vs 0.357).
  Highs are clearly worse (AUS 0.351 vs 0.309, DEN 0.405 vs 0.330, OKC 0.463 vs 0.377).
- Calibration of the model alone: predicted 0.02→observed 0.015, 0.09→0.11, 0.23→0.23, 0.38→0.37, 0.55→0.44 (n=80).
  The rare confident bins are overconfident.
- Taker strategy (5¢ edge after fees) on the holdout: model alone made 500 trades for −5.9 $ (losing).
  The pooled forecast made 23 trades for −1.1 $. **Do not expect taker profit.**

## Known weaknesses
- In summer the market is clearly better than this model for highs, probably because it has newer runs and local knowledge
  that the 1–2-day-old NWP features lack. The final forecast mostly follows the mid and gains only about 0.001 log-loss over it.
  Where quotes are missing, the forecast is the weaker model-only one.
- The holdout showed station bias drift (DEN about −1.6 °F, EWR about −1 °F in spring). `predict` sees no recent outcomes
  apart from `last_cli_*`, so it cannot correct this online.
- The σ model is fit on 2024–2026 out-of-fold residuals. The z-sd on the holdout was about 1.1, so the tails are slightly too narrow
  for some stations (OKC in late spring was 1.6).
- EWR and SAN have no Kalshi train data, so their pooling weights are borrowed from the other series.
  The market weights were tuned on only about 6 weeks of quotes (1248 buckets).
