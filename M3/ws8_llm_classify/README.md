# WS8: LLM classification of news and Bluesky posts (OpenAI gpt-5.4-mini)

Replaces the keyword signals of ws1/ws4 with an LLM label per player, after checking the LLM against
reference labels. Knowledge cutoff of gpt-5.4-mini: 2025-08-31, so only matches after that date are used
(no outcome leakage). Responses are cached in `data/llm_cache/` (git-ignored); reruns cost nothing.

## Validation (2026-12-08, reasoning effort "none"; total cost ≈ $0.27)

**News** (346 ws1 pilot items, rebuilt exactly as the pilot built them, vs the pilot's Claude labels, same rubric):

| field | agreement | kappa | nonzero (gpt / reference) |
|---|---|---|---|
| injury (0–3) | 0.97 | 0.79 | 24 / 25 |
| current injury (≥ 2) | 0.98 | 0.66 | 14 / 7 |
| withdrawal | 1.00 | 1.00 | 2 / 2 |
| fatigue | 0.97 | 0.60 | 14 / 15 |
| form (−1/0/+1) | 0.84 | 0.65 | 102 / 121 |

**Bluesky** (120 injury-keyword posts after the cutoff, hand-labelled; `bsky_validation_sample.csv`):

* Hand labels: 57 about another player, 28 current problem, 20 recovered/fit, 13 no fitness information,
  2 withdrawals. Only 25% of keyword hits are bad news for the named player.
* 5-class accuracy 0.66, kappa 0.54. Almost all disagreement is "other player" vs "none" (28 posts), which
  are equivalent for the signal (neither is bad news for the named player).
* The signal that matters, **bad news for the named player** (current problem or withdrawal):
  agreement 0.93, **kappa 0.81** (gpt 33, hand 30).

Verdict: good enough for the injury / bad-news signals with no reasoning. Weakest fields: form (0.65) and
fatigue (0.60); gpt is more liberal than the reference on "current injury" (14 vs 7).

## Reproduce

```
.venv/bin/python M3/ws8_llm_classify/validate.py none     # needs OPENAI_API_KEY in .env
```

## Extended fields (v2), 8 items per request

Fields: fitness (5 labels), form, fatigue, is_new, practice, motivation, mental, schedule, offcourt, hype,
conditions, coaching. `validate_v2.py` checks them on 50 hand-labelled post-cutoff items (25 news, 25 Bluesky)
plus the first 80 posts of the earlier Bluesky sample.

| run | fitness κ | bad news κ (50 / 80 items) | dropped items | cost |
|---|---|---|---|---|
| v2 (first prompt) | 0.56 | 0.67 / – | 4 of 50 | $0.020 |
| v2b (withdrawal attribution fixed, dropped items retried) | 0.71 | 0.71 / 0.72 | 0 of 130 | $0.055 |

v2b other fields: is_new κ 0.83, form 0.79, conditions 0.78, mental 0.65, motivation 0.48 (2 examples),
hype ≈ 0 (excluded from analysis). Fatigue, practice, schedule, offcourt and coaching had no examples in the
sample and cannot be validated; they are rare. Packing costs some accuracy (bad-news κ 0.72 vs 0.81 one item
per request) for about 3× lower cost.

## Full run (step 2)

`batch_run.py`: 8,707 units (7,025 news article–player pairs, 1,682 Bluesky injury-keyword posts), 1,090
requests via the Batch API; estimate $1.93 (cap $2.80, user limit $3). Submitted 2026-12-08.

Spend so far (validation, re-checks): ~$0.35.

Batch result: 1,090 of 1,090 requests succeeded, $1.991; 68 dropped items retried one per request, $0.075.
**Step 2 total $2.07; all LLM spend to date ≈ $2.41.** Labels: `data/llm_cache/batch/full_v2/units_labelled.pkl`.

## Analysis plan (fixed 2026-12-08, before any label was joined to an outcome or a price)

**Signals.** For each Kalshi event and horizon H ∈ {T − 24 h, T}, use units about each player published at
least 60 min before H (news: also modified ≤ H; window H − 7 d for news, the collected T − 48 h window for
Bluesky). Event signal = YES player minus NO player. `hype` is excluded (failed validation); practice,
schedule, offcourt and coaching are reported descriptively only (too rare).

**Primary tests** (likelihood-ratio test on y ~ logit(mid_H) + signal; Bonferroni over 3 signals × 2
horizons, α = 0.05 / 6):
1. `d_bad_new`: count of units with fitness ∈ {current_problem, withdrawal} and is_new = 1.
   Hypothesis: negative (bad fitness news the market under-reacts to).
2. `d_recovered`: count of units with fitness = recovered_or_fit. Two-sided (ws1 found "injured" players
   firming, so the market may over-discount returning players).
3. `d_mental_neg`: count of units with mental = −1. Hypothesis: negative.
The same three with logit(p_ensemble) added are reported as secondary.

**Field-family ablations** (time split; events after 2025-08-31 only):
fit Sep 2025 – Mar 2026, compare on Apr – Jul 2026, score the chosen family set once on Aug – Nov 2026.
Model: L2 logistic (C = 1.0, fixed), y ~ logit(mid_H) + logit(p_ensemble) + family features. Families:
fitness (bad_new, recovered), form (+/−), mental (+/−), motivation (+), conditions, attention (unit counts).
Compare: market + model alone, each family alone, all families, all minus each family. Report Δ log-loss vs
market + model with bootstrap CIs; only the Apr – Jul winner is scored on Aug – Nov.

**Market maker.** ws3's early-window filter (T − 24 h → T − 6 h, real tape, same fills, fees and limits)
with the Apr – Jul-chosen family added, scored once on Aug – Nov against the model-only filter, with a
within-month shuffle placebo.

## Results (2026-12-08; no API spend; `features.py`, `evaluate.py`, tables in `results/`)

Universe: ws3's 3,892 early-window events, all settled after the labeller's cutoff (Oct 2025 – Nov 2026).
Splits by settlement: fit Sep 2025 – Mar 2026, val Apr – Jul 2026, test Aug – Nov 2026.

**Coverage** (events with a valid book at H; `results/coverage.csv`):

| horizon | valid book | any labelled unit | new bad-fitness news on either side | recovered | negative mental |
|---|---|---|---|---|---|
| T − 24 h | 1,918 | 1,214 | 148 | 73 | 68 |
| T | 3,892 | 2,274 | 290 | 157 | 147 |

Small n: at T − 24 h only 148 events carry the main signal (52 fit / 40 val / 56 test).

**Primary tests** (y ~ logit(mid_H) + z(signal), LR test; Bonferroni α = 0.05/6 = 0.0083; coefficient per SD
with Wald 95% CI; `results/primary_tests.csv`):

| horizon | signal | n (nonzero) | coef / SD [95% CI] | p | Bonferroni |
|---|---|---|---|---|---|
| T − 24 h | d_bad_new | 1,918 (148) | +0.103 [−0.075, +0.282] | 0.22 | no |
| T − 24 h | d_recovered | 1,918 (73) | +0.002 [−0.131, +0.134] | 0.98 | no |
| T − 24 h | d_mental_neg | 1,918 (68) | +0.000 [−0.110, +0.110] | 0.99 | no |
| T | d_bad_new | 3,892 (287) | +0.132 [+0.002, +0.262] | 0.025 | no |
| T | d_recovered | 3,892 (155) | −0.001 [−0.082, +0.079] | 0.97 | no |
| T | d_mental_neg | 3,892 (143) | +0.047 [−0.031, +0.125] | 0.23 | no |

Nothing survives Bonferroni. The strongest result, d_bad_new at T (p = 0.025), has the **opposite sign** to
the hypothesis: players with more new bad-fitness news do slightly *better* than the Kalshi mid implies, the
same direction as ws1 and ws4 (market over-reacts to injury talk, or "played through it" stories describe
winners). With logit(p_ensemble) added the results are unchanged (d_bad_new at T: +0.126, p = 0.031).

**Ablations** (L2 logistic C = 1, standardised; Δ val log-loss vs market + model, 95% bootstrap CI;
`results/ablations_val.csv`, `ablations_test.csv`):

* T − 24 h (fit 555, val 752): every single family is within ±0.003 of the base; `+conditions` is best
  (−0.0004 [−0.0009, −0.0001]). All families together are worse (+0.0082 [+0.0009, +0.0158]).
* T (fit 1,380, val 1,389): `+fitness` is best (−0.0002 [−0.0006, +0.0002]); all families +0.0037 [+0.0004, +0.0072].
* **Single test-period score** (Aug – Nov 2026):
  * T − 24 h winner `+conditions`, n = 611: Δ vs market + model −0.0000 [−0.0002, +0.0001]; vs market alone +0.0013 [−0.0058, +0.0086].
  * T winner `+fitness`, n = 1,123: Δ vs market + model −0.0002 [−0.0008, +0.0004]; vs market alone +0.0002 [−0.0012, +0.0016].

The chosen families add nothing measurable on the test period, and adding more families hurts (overfitting).

**Market maker** (early window T − 24 h → T − 6 h, ws3/ws6 simulation; the planned variant uses the T − 24 h
winner `+conditions`; `results/mm_test.csv`), test period, n = 611:

* model-only filter: +$0.062 per event [−0.386, +0.517]
* model + conditions: −$0.0007 per event vs model-only [−0.0020, 0.0000]
* 10 within-month shuffle placebos: −$0.009 to +$0.018 vs model-only; 4 of 10 beat the real signal, 4 tie.

The conditions signal barely moves the quotes, so the MM result is a null.

**Rare fields** (descriptive; events with any unit at T): practice 56, schedule 105, offcourt 48, coaching 112.
Too few to test.

**Deviations from the plan / choices the plan did not fix:**
1. Signals are raw YES − NO count differences, as written; coefficients are reported per SD.
2. "Valid book at H" uses the existing mids: m24 (ws6) at T − 24 h, M3's evaluation mid at T. The MM test is
   run on the 1,918 events with a valid T − 24 h book (the ablation sample), not on ws3's full early-window
   set; ws6 found most of ws3's MM gain on events *without* a T − 24 h quote, so the model-only number here
   (+$0.06) is not comparable to ws3's headline.
3. Ablation models are fit on the fit split only (not refit on fit + val) before the single test score.
4. The MM filter strategy is chosen on the val split (the plan named no split for it).
5. Bonferroni applies to the 6 market-base tests; market + model tests are secondary.

**Conclusion.** Cleaner LLM labels (validated κ ≈ 0.7 on bad news) do not change the ws1/ws4 verdict: news
and Bluesky signals add no measurable information to the Kalshi price or to M3's model at T − 24 h or at T,
and do not improve the early-window market maker. The one notable pattern (more bad-fitness news → slightly
better than priced) is not significant after correction and runs against the injury-edge hypothesis.

## Market maker before and after fees (added 2026-12-08)

MM PnL in `results/` is **before** Kalshi's maker fee (ws3's `pnl`). `MM_FEE=net` reruns the same tests with
the maker fee 0.0175·P·(1−P) per contract subtracted from every fill (ws3's `pnl_maker`), writing to
`results_net/`; strategy selection is redone on the after-fee numbers. Fees are not rounded up to the cent per
order as Kalshi does, so real fees are slightly higher. Taker strategies elsewhere already include the 0.07
taker fee.

    MM_FEE=net .venv/bin/python M3/<this folder>/evaluate.py

| test period Aug–Nov 2026 (n = 611), $ per event | before fees | after maker fee |
|---|---|---|
| model-only filter | +0.062 [−0.386, +0.517] | +0.042 [−0.410, +0.489] |
| model + conditions, vs model-only | −0.0007 [−0.0020, 0.0000] | −0.0008 [−0.0024, 0.0000] |
