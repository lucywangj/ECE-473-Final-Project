# WS2: in-play model vs Kalshi using recovered point timing

Our point data (TennisRace for Paris 2026, Match Charting Project for 2025–26) has **no
per-point timestamps**. Here we recover each point's time by aligning the score sequence
to Kalshi's 1-minute price tape, then compare in-play forecasts with the Kalshi mid at those
times.

**Bottom line:** the alignment is credible to about ±1–2 minutes. At the aligned
times the domain model is **not** better than Kalshi in play (Δ log-loss +0.014
[−0.009, 0.036]). Its in-play disagreements with Kalshi have almost no ability to predict
the market's next moves, and a taker strategy at the real bid/ask earns ≈ 0. The one
"edge" we found (a generic score model at zero lag, +16¢/contract) comes from alignment
timing, and it disappears once the score is lagged by one minute.

## Reproduce

```bash
cd M3/ws2_inplay
../../.venv/bin/python pipeline.py    # match + per-match prep  -> results/prepared.pkl (cache)
../../.venv/bin/python synth.py       # synthetic recovery test -> results/synthetic_*.csv
../../.venv/bin/python run_align.py   # real alignment + checks -> results/alignment.pkl, align_*.csv
../../.venv/bin/python run_eval.py    # scores, lead-lag, taker -> results/*.csv, fig_*.png
```

Code: `data.py` (loading, Kalshi join, minute tape), `align.py` (generic path, Viterbi
aligner), `pipeline.py`, `synth.py`, `run_align.py`, `run_eval.py`. No files outside this
folder were modified, and no model was refit. The forecasts are the existing walk-forward
predictions in `M2/results/{paris,historical}/predictions_*.csv.gz`.

## Matches covered

| source | charted matches | joined to a Kalshi event | used |
|---|---|---|---|
| Paris Masters 2026 (TennisRace) | 45 | 45 | 45 |
| MCP 2025-01 → 2026-03 with M2 predictions | 437 (252 after Kalshi coverage begins on 2025-06-18) | 218 | 217 |
| **total** | | 263 | **262** |

The join requires the same two players (`name_key`) and a settlement date between −1 and +3
days of the charted date. The Kalshi outcome agrees with the charted winner in 263/263
cases. The MCP matches that did not join are mostly Davis Cup and United Cup ties and a few
finals that had no Kalshi market.

**Data bug found (and worked around):** in `data/kalshi/processed/candles.csv.gz` and
`M3/cache/candles_by_ticker.pkl`, **every candle from about 2026-09-29 onward is NaN**. That
period includes all of Paris 2026. Kalshi's newer API responses use `close_dollars` /
`volume_fp` fields, which `M2/scripts/collect_kalshi.py` does not read. `data.raw_candles`
re-parses the raw JSON in `data/kalshi/raw/candles/`. It reproduces the old pickle exactly
for older tickers. The same bug means the pre-match quotes in `M3/cache/preds.pkl` are
missing for Oct–Nov 2026 events. The M3 pre-match benchmark therefore silently has no
quotes for those events (it dropped them through its valid-book filter).
*Fixed 2026-12-06:* the collector now reads both formats, and `M3/cache` plus the M3 and
ws3 results were rebuilt. This workstream's results are unaffected because it re-parsed the raw JSON itself.

## Alignment method (no forecasting model involved)

* **Signal:** a *fixed generic Markov model*. Both players serve at the tour average
  s = 0.65 (the pooled serve-point win rate on the charted data is 0.656), shifted by ±d.
  The shift d is chosen so that the pre-match win probability equals Kalshi's pre-match mid
  at T (T = settlement − TML duration − 15 min, from M3). There are no player ratings and
  no in-play updating. The model gives g_0…g_N, the win probability after each point; at
  the end g_N = 1 or 0. The domain, logistic and point_share models are **never used** for
  alignment.
* **Duration prior:** "work units": each point counts 1, an odd-game changeover +2, a set
  break +3, and other game ends or tiebreak end-switches +0.5. The pace is λ = 1.67
  units/min (the median of total units / official TML minutes over the MCP matches). The
  per-minute cost is a heavy-tailed Gaussian on the units completed in that minute.
* **Viterbi DP** over n(t), the number of points completed by the end of minute t, on the
  window [T − 30 min, settlement]. n(t) never decreases, at most 5 points can complete in a
  minute, n = 0 at the window start and n = N at settlement. The emission is
  `0.3 · Huber((mid − g_n)/σ)` with σ = 0.03 + spread/2. A pre-start or post-end minute
  costs the in-play modal cost + 0.3. The two weights (0.3, 0.3) were chosen **on the
  synthetic test only**. Each match takes about 10 ms.

### Validation

**1. Synthetic recovery** (`synth.py`, 150 real score sequences, known timings). The
synthetic market does *not* follow the aligner's model: its belief is the domain model's
path plus AR(1) logit noise, and it reacts to each point after a random 3–30 s lag. There
are random changeovers, set breaks and 2–8 min interruptions. In the "calibrated"
scenario the residual against the generic path (logit SD 0.28, minute AC1 0.61) matches the
real data (0.23–0.28 and 0.60).

| calibrated scenario | median \|err\| | mean \|err\| | 90th pct | within ±1 min | mean bias | set-end MAE | \|duration err\| |
|---|---|---|---|---|---|---|---|
| aligner, competitive (pre-match 15–85%) | **1 min** | 3.3 | 7.0 | 52% | −1.8 | 3.0 | 5.1 |
| aligner, lopsided | 1 min | 4.4 | 9.2 | 52% | −3.2 | 4.1 | 7.8 |
| naive (start at T, constant pace) | 14 min | 15.1 | 20 | 7% | −14.6 | 14.8 | 10.2 |

Errors have heavy tails. The large failures are lopsided matches (for example a heavy
favourite at 97%), where the price hardly moves, and starts that are placed too early in a
quiet first set. The **mean bias is negative**: the aligned points are on average slightly
*earlier* than the truth. A zero-lag evaluation therefore lets a model "see" a point before
the market does. This is why everything below is also reported with the score lagged by
L = 1 and L = 2 minutes. With noisier tapes (the "hard" scenario) the median error is
3–4 min (`results/synthetic_summary.csv`).

**2. Real data: match duration against an independent source.** The aligned duration
(first to last point) is compared with TennisMyLife's official match minutes, which the
aligner never sees except through the single global pace constant.

| | n | median \|aligned − official\| | mean | corr | prior-only (N-based) median / mean / corr |
|---|---|---|---|---|---|
| all | 262 | **2.0 min** | 4.2 | 0.978 | 6.5 / 8.1 / 0.970 |
| Paris 2026 | 45 | **2.0 min** | 2.7 | 0.994 | 8.0 / 8.8 / 0.954 |

The aligned starts fall a median of 6.9 min after T, and the last point is a median of
9.5 min before settlement, which matches T's 15-min buffer.

**3. Real data: held-out minutes.** Alternate 10-minute blocks of the tape are masked and
the match is re-aligned, so the masked blocks' timing comes only from the surrounding anchors
and the pace prior. On the held-out minutes, the correlation between the Kalshi mid's
1-minute change and the generic price change implied by the aligned score is
**0.29 [0.25, 0.33] at shift 0**. It is 0.26 at +1 min, 0.12 at −1 min and ≈ 0 for
|shift| ≥ 3 (`fig_heldout_shift.png`). Held-out timing is therefore right to within about
1 minute. The asymmetry toward +1 is consistent with the synthetic finding that the
aligned score runs slightly ahead of the market. In-sample, the correlation is 0.77,
because the fit uses those minutes. That gap is what circularity would look like if we
scored on fitted minutes.

`fig_aligned_match.png` shows one Paris 2026 match: the aligned duration is 102 min against
an official 101 min.

## Results (95% CIs, bootstrap clustered by match)

Snapshots: every in-play minute with a valid book (spread ≤ 10¢), 27,907 minutes from 262
matches. A forecast at minute t uses the score after n(t − L) points. Δ = model − Kalshi
mid; Kalshi's log-loss is 0.422 overall and 0.538 for Paris 2026.

| model (L = 1 min) | Δ log-loss, all 262 | Δ log-loss, Paris 2026 (45) | Δ Brier, all |
|---|---|---|---|
| **domain** (ratings + Markov + Bayesian serve updates) | +0.014 [−0.009, 0.036] | +0.039 [−0.008, 0.087] | +0.005 [−0.004, 0.014] |
| logistic | +0.017 [−0.012, 0.046] | +0.019 [−0.049, 0.085] | +0.006 [−0.006, 0.016] |
| point_share | +0.065 [0.020, 0.111] | +0.065 [−0.052, 0.206] | +0.020 [0.005, 0.036] |
| elo (pre-match, held) | +0.154 [0.102, 0.209] | +0.099 [0.012, 0.189] | +0.059 [0.039, 0.080] |
| market pre-match + domain's Bayesian in-play updating | −0.000 [−0.010, 0.009] | +0.013 [−0.010, 0.038] | 0.000 [−0.004, 0.004] |
| generic Markov (the alignment signal; circular) | +0.003 [−0.002, 0.008] | +0.004 [−0.007, 0.015] | +0.001 [−0.000, 0.003] |

* The conclusions do not change with L = 0 or L = 2: the domain model's Δ is +0.009, +0.014
  and +0.018 at L = 0, 1, 2. They also hold at **set-break snapshots**, which are the least
  sensitive to timing (385 snapshots taken the minute after a set ends): domain +0.009
  [−0.015, 0.033], market-anchored hybrid −0.008 [−0.022, 0.007].
* The domain model's in-play gap is roughly its **pre-match gap carried forward**. Once the
  match starts, a Markov model started from Kalshi's pre-match price tracks Kalshi to within
  0.001 log-loss. The in-play machinery (whether a score-driven Markov model, with or
  without serve updating) is about as good as the market's in-play repricing, and no better.
* **Encompassing** (logit y on logit mid and logit domain, every 5th minute):
  mid 0.80 [0.19, 1.48], domain 0.29 [−0.29, 0.84]. The domain model adds no significant
  information beyond the market.

**Lead-lag** (`leadlag.csv`): the regression is Δmid(t → t+h) on (domain − mid) and
(generic − mid) at minute t.

| | h = 1 | h = 3 | h = 10 |
|---|---|---|---|
| domain coef, L = 0 | 0.020 [0.013, 0.031] | 0.036 [0.018, 0.055] | 0.054 [0.003, 0.098] |
| domain coef, L = 1 | 0.006 [0.000, 0.012] | 0.017 [0.002, 0.034] | 0.028 [−0.019, 0.075] |
| domain coef, L = 2 | 0.005 [−0.001, 0.010] | 0.013 [−0.002, 0.030] | 0.019 [−0.023, 0.060] |
| generic coef, L = 0 (alignment artifact) | 0.136 | 0.235 | 0.352 |
| generic coef, L = 1 | 0.030 | 0.093 | 0.164 |

The generic coefficient at L = 0 is large because the alignment places score changes up to
a minute before the market reacts. This coefficient measures alignment timing, not
skill. After controlling for it, the domain model's disagreement predicts at most **1–3%**
of the gap closing over the next 1–3 minutes, and that falls to ≈ 0 (CI includes 0) at
L = 2. There is no evidence that the domain model would see moves before Kalshi, beyond what
timing error can explain.

**Taker backtest** (`taker_inplay.csv`): buy at the real ask, or sell at the real bid,
whenever |model − quote| > θ. Size is 1 contract, the fee is 0.07·P·(1−P), and positions are
held to settlement. Results are in ¢ per contract.

| model | L = −1 (1-min look-ahead placebo) | L = 0 | L = 1 | L = 2 |
|---|---|---|---|---|
| domain, θ = 5¢ | +1.6 [−5.3, 8.3] | 0.0 [−7.0, 7.4] | −0.8 [−8.0, 6.2] | −0.9 [−6.9, 5.2] |
| generic, θ = 10¢ | **+14.8 [9.5, 20.0]** | **+15.9 [4.3, 26.0]** | +4.4 [−1.2, 9.6] | +1.6 [−2.6, 5.6] |
| logistic, θ = 5¢ | +5.3 [−0.3, 10.9] | +4.3 [−1.7, 10.6] | +3.6 [−2.3, 9.2] | +3.3 [−2.3, 8.4] |

The generic model's significant profit at L = 0, and with look-ahead, is exactly the bug we
were told to expect. It comes from trading on a score the market had not yet seen
because of alignment error, and it disappears at L ≥ 1. The domain model shows no edge at
any lag. Logistic is positive but not significant at every lag. It is one of several
models and thresholds tried, so we do not treat it as a finding.

## Conclusions and limits

1. **Score sequences can be timed from the Kalshi tape** using only a fixed generic model.
   Timing is about ±1 min in the median and confirmed by the official match length (median
   error 2 min, versus 6.5–8 min without the tape). This answers the M3 README's main
   blocker for *offline* in-play evaluation.
2. **With that timing, the domain model does not beat Kalshi in play.** Most of its deficit
   is the pre-match deficit carried forward. Kalshi's in-play repricing is
   indistinguishable from a Markov model started from Kalshi's own pre-match price.
3. **We do not measure a latency edge, and none should be inferred.** A real latency edge
   needs a real-time score feed with known latency. Our point timing is derived *from the
   market itself*, so any lead or lag shorter than the alignment error (about 1–2 min,
   with an early bias) cannot be identified. Kalshi's 1-minute candles also cannot resolve
   the 10–40 s windows in which courtsiders operate.
4. Caveats: there are 262 matches (only 45 from Paris 2026), and minute snapshots within a
   match are highly correlated, which the match-clustered CIs account for. Lopsided matches
   are poorly timed, but they also contribute little to the score differences. T depends on
   TML durations. The pace constant λ is fitted on those durations, a single global
   parameter that adds a small dependence to validation 2. The alignment uses Kalshi's own
   pre-match mid, which helps the "generic" and "hybrid" rows by construction (that is
   their purpose as references). The domain, logistic, point_share and elo rows are never
   used in alignment. Real Kalshi minutes where the book is wider than 10¢ are excluded.

## Files

`results/`: `synthetic_summary.csv`, `synthetic_per_match.csv`, `align_validation_matches.csv`,
`align_heldout_shift.csv`, `alignment.pkl` (n(t) and τ_k per match), `scores_inplay.csv`
(all subsets, L = 0/1/2 and set breaks), `leadlag.csv`, `encompassing.csv`,
`taker_inplay.csv`, `fig_aligned_match.png`, `fig_heldout_shift.png`, run logs.
`prepared.pkl` is a regenerable cache.
