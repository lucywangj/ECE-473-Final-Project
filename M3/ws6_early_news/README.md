# WS6: Do news and Bluesky signals help at T − 24 h, where the model's only edge is?

**Question.** ws1 (news articles) and ws4 (Bluesky) tested their signals against Kalshi's price at T,
the pre-match decision time, where the market is most complete. Both were null. ws3 found the only
measurable edge **earlier**: at T − 24 h Kalshi's mid drifts about a third of the way toward our model
over the next hours, and a market maker who pulls the exposed quote gains +$0.60 per event on test.
Here we move the news and Bluesky signals to H = T − 24 h and ask whether they predict that drift,
explain the outcome beyond the T − 24 h price, or improve ws3's early-window market maker.

**Short answer: no usable edge.**
* **Drift:** three *attention* signals pass Bonferroni on the primary drift endpoint: more articles, more
  positive-form language and more Bluesky posts about the YES player go with a YES price that rises a little
  over the next 18 h (+0.17¢ to +0.24¢ per SD, against a median absolute move of 1¢). The effect has the same
  sign in train and test and survives a within-month shuffle placebo. The injury, withdrawal, fatigue and
  negative-form signals, which carry the "late news" hypothesis, are null.
* **Outcome:** no signal explains the result beyond the T − 24 h price, with or without the model (every p > 0.29).
* **Market maker:** adding either source to ws3's quote-pulling filter does not help: −$0.025 [−0.164, +0.111]
  (news) and −$0.020 [−0.062, +0.021] (Bluesky) per event on test, both below most within-month shuffle placebos.
* **Side finding about ws3 (exploratory):** ws3's T − 24 h drift slope of 0.36 comes almost entirely from the
  102 test events whose spread at T − 24 h exceeds 10¢ (slope 1.01 there). On books with spread ≤ 10¢ the slope
  is 0.037. ws3's market-maker gain still holds on those tight books (+$0.36 [+0.08, +0.65] per event) and is
  largest on events with no quote yet at T − 24 h (+$0.86 [+0.51, +1.25]).

## Pre-registered tests (written before any result was computed)

**Horizon and leakage rule.** H = T − 24 h. A signal may use only
* news articles with H − 7 days ≤ published ≤ H − 60 min **and** modified ≤ H (ws1's rule, moved from T to H);
* Bluesky posts with T − 48 h ≤ created, indexed ≤ H − 60 min (ws4's collection window starts at T − 48 h,
  so the Bluesky window at H is only 23 hours);
* LLM pilot items (ws1) only if **every** article shown to the extractor for that item satisfies the news rule.

Per-event signals are YES player minus NO player, built exactly as in ws1 / ws4.

**Events and quotes.** ws3's event set (`M3/ws3_mm/cache/events.pkl`: 3,892 events, train = settled before
2026-03-01, test = after). Mid at T − 24 h, T − 6 h and T: last 1-minute candle at or before the time with a
valid book (bid ≥ 1¢, ask ≤ 99¢, ask > bid), spread ≤ 10¢ and quote age ≤ 120 min, as M3's pre-match filter.
`p` = M3's out-of-sample ensemble `p_ensemble`.

**Signals (9 tested; Bonferroni α = 0.05 / 9 per test).**
Regex news (ws1's extractor): `d_n_art`, `d_injury`, `d_withdrawal`, `d_fatigue`, `d_pos_form`, `d_neg_form`,
`d_coaching`. Bluesky (ws4's keyword list, strict-filtered posts): `d_bsky_all` (log post count),
`d_bsky_inj` (log injury-keyword post count). The LLM pilot's fixed composite `d_score`
(= form − injury − fatigue − withdrawal) is reported separately (tiny n, not in the Bonferroni family).
Each signal is standardised over the test sample (zeros included).

**(a) Drift.** Primary endpoint D6 = mid(T − 6 h) − mid(T − 24 h); secondary DT = mid(T) − mid(T − 24 h).
OLS: D = b0 + b1·(p − mid₂₄) + b2·z(signal), one signal at a time, all events with both mids.
Report b2 in cents per SD with a 2,000-resample event bootstrap 95% CI, and a robust (HC1) p-value.
Hypothesis for directional signals: injury, withdrawal, fatigue, neg_form → b2 < 0; pos_form → b2 > 0.
Attention signals have no predicted sign.

**(b) Outcome residual at H.** Likelihood-ratio tests (1 df): y ~ logit(mid₂₄) + z(signal), and
y ~ logit(mid₂₄) + logit(p) + z(signal).

**(c) Market maker, early window (T − 24 h → T − 6 h).** ws3's simulator, real tape, base fill model,
no maker fee, size 10, skew 0.05¢, |inventory| ≤ 100. The model filter compares the disagreement
p − mid with a threshold d and widens or pulls the exposed side. The news-augmented filter replaces p by
p_eff = p + Σₖ βₖ·zₖ / b1, where b1 and βₖ come from the drift regression D6 ~ (p − mid₂₄) + Σₖ zₖ
fit **on training events only** with all of one source's signals jointly. This is the same filter acting on
the drift the signals predict. Two composites: regex news (7 signals) and Bluesky (2 signals).
For each of {model only, model + regex, model + Bluesky}, choose (h, d, action) from ws3's filter grid
(h ∈ {1, 2, 3}, d ∈ {.02, .04, .06, .08}, action ∈ {+1¢, +2¢, pull}) by mean $/event on **train**, and report
test $/event and the paired difference versus the model-only filter (4,000-resample event bootstrap),
Bonferroni α = 0.05 / 2.
**Placebo:** the same procedure (β refit on train, grid selection on train) with each source's signals
shuffled across events within settlement month, 10 shuffles. A real effect should beat the placebo
distribution of test differences.

## Results (tests above, run once)

### Coverage at H = T − 24 h (`results/coverage.csv`)

| period | events | valid mid at T − 24 h | and at T − 6 h | any news before H | news on both sides | any Bluesky post | any injury-keyword post |
|---|---|---|---|---|---|---|---|
| train | 1,071 | 383 | 382 | 680 | 386 | 660 | 118 |
| test | 2,821 | 1,535 | 1,535 | 1,521 | 688 | 1,581 | 258 |
| all | 3,892 | 1,918 | 1,917 | 2,201 | 1,074 | 2,241 | 376 |

Only half the events have a valid book (spread ≤ 10¢, quote ≤ 120 min old) at T − 24 h, and only 383 of them are
in the training period. 154 LLM pilot items (of 346) used only articles that pass the rule at H.

### (a) Drift (`results/drift_tests.csv`); b2 in cents per SD, 95% event-bootstrap CI, HC1 p

| signal | nonzero | D6: T − 24 h → T − 6 h | p | DT: T − 24 h → T | p |
|---|---|---|---|---|---|
| d_n_art (article count) | 1,115 | **+0.24 [+0.08, +0.38]** | **0.002** | +0.41 [+0.11, +0.70] | 0.006 |
| d_injury | 381 | +0.06 [−0.04, +0.15] | 0.25 | +0.07 [−0.17, +0.28] | 0.55 |
| d_withdrawal | 186 | +0.05 [−0.06, +0.15] | 0.37 | −0.02 [−0.27, +0.20] | 0.87 |
| d_fatigue | 203 | −0.14 [−0.32, +0.01] | 0.09 | −0.19 [−0.45, +0.07] | 0.13 |
| d_pos_form | 380 | **+0.17 [+0.08, +0.26]** | **0.0002** | +0.18 [−0.01, +0.35] | 0.047 |
| d_neg_form | 221 | −0.01 [−0.12, +0.10] | 0.93 | +0.06 [−0.16, +0.30] | 0.61 |
| d_coaching | 34 | −0.05 [−0.21, +0.06] | 0.48 | −0.07 [−0.32, +0.14] | 0.56 |
| d_bsky_all (post count) | 1,087 | **+0.24 [+0.11, +0.37]** | **0.0003** | +0.26 [+0.03, +0.49] | 0.029 |
| d_bsky_inj | 226 | +0.05 [−0.04, +0.15] | 0.30 | +0.16 [+0.00, +0.34] | 0.059 |

Bold: significant at α = 0.05 / 9 = 0.0056. n = 1,917 (D6) and 1,918 (DT). No DT coefficient passes.

Exploratory checks on the three D6 hits (`exploratory.py`, not pre-registered): train / test coefficients
+0.58 / +0.16 (articles), +0.26 / +0.16 (positive form), +0.36 / +0.21 (Bluesky posts); within-month shuffle
placebo p = 0.000, 0.033, 0.002. The predicted move is small: 0.2¢ per SD, against a median |D6| of 1.0¢
(SD 3.8¢). After T − 6 h the signals no longer predict the outcome (y − mid(T − 6 h): −0.01, −0.22, −0.10¢ per SD).
Attention moves the price a little toward the player being written about, and the outcome
test below cannot tell whether that move is information or hype.

### (b) Outcome residual at T − 24 h (`results/residual_tests.csv`)

| base | smallest p (signal) | any Bonferroni-significant? |
|---|---|---|
| y ~ logit(mid₂₄) + z | 0.32 (d_injury) | no (0 of 9) |
| y ~ logit(mid₂₄) + logit(p) + z | 0.30 (d_injury) | no (0 of 9) |

n = 1,918. Every coefficient is within ±0.07 per SD. LLM pilot `d_score` (153 events, 35 nonzero): residual
p = 0.49, drift −0.88¢ per SD (p = 0.18).

### (c) Early-window market maker, test period (`results/mm_test.csv`, `mm_placebo.csv`, `betas.csv`)

| variant | selected on train | test $/event [95% CI] | Δ vs model-only filter [95% CI] | Δ CI at α/2 |
|---|---|---|---|---|
| model only (ws3) | d = .04, pull, h = 2 | +0.374 [+0.166, +0.588] | — | — |
| model + regex news | d = .02, pull, h = 1 | +0.349 [+0.094, +0.611] | −0.025 [−0.164, +0.111] | [−0.189, +0.138] |
| model + Bluesky | d = .04, pull, h = 2 | +0.354 [+0.148, +0.564] | −0.020 [−0.062, +0.021] | [−0.067, +0.022] |

The model-only row reproduces ws3's corrected headline (+0.38). The drift coefficients fit on the 382 training
events are small (largest: articles +0.009, fatigue −0.007 per SD, against a model slope of 0.16), so the
news-adjusted probability moves by well under 1¢ for most events. Placebo (10 within-month shuffles per
source): mean Δ +0.023 (news) and +0.020 (Bluesky); 8 of 10 and 10 of 10 placebos beat the real signals.

### Side finding: what drives ws3's T − 24 h drift (exploratory, `results/exploratory_log.txt`)

| test events | n | no-intercept drift slope (as ws3) | ws3 MM gain, filter − baseline, $/event |
|---|---|---|---|
| all books (ws3) | 1,638 | 0.361 | +0.600 [+0.379, +0.821] (all 2,782 events) |
| spread at T − 24 h ≤ 10¢ | 1,536 | **0.037** | +0.356 [+0.084, +0.647] |
| spread at T − 24 h > 10¢ | 102 | 1.010 | +1.413 [−0.006, +3.209] |
| no quote at T − 24 h | 1,144 | — | +0.856 [+0.506, +1.247] |

ws3's headline drift ("the mid closes about a third of the model–mid gap") is a wide-spread effect: where the
book is wide, the mid is a poor price and moves toward the model as the book fills in. On tight books the drift
is about 4% of the gap. ws3's market-maker gain survives on tight books but is half the headline, and most of
the total comes from events whose market had no quote yet at T − 24 h. ws3's README should be amended
(not changed here).

## Caveats

* The T − 24 h sample is half of ws3's events and only 383 training events, which limits the β fit in (c).
* The Bluesky window at H is 23 h (collection started at T − 48 h); posts older than that are missing.
* T is estimated from TML match durations, so H inherits ws3's timing error.
* The regex extractor is noisy (ws1: an injury *mention* is often not an injury *problem*). The attention
  signals that do move the price need no extraction at all.
* The LLM pilot is tiny at H (153 events, 35 with a nonzero score).

## Reproduce (from the repo root)

```
.venv/bin/python M3/ws6_early_news/signals.py       # ~1 min: signals and mids at T-24h
.venv/bin/python M3/ws6_early_news/evaluate.py      # ~2 min: pre-registered tests (a)-(c), 8 processes
.venv/bin/python M3/ws6_early_news/exploratory.py   # ~3 min: robustness checks and the ws3 side finding
```
Needs `data/news/articles.pkl`, `data/news/llm_pilot/key.csv`, `data/bluesky/posts_strict.pkl`,
`M3/ws1_news/results/llm_extractions.csv`, `M3/ws3_mm/cache/events.pkl`, `M3/ws3_mm/results/grid_per_event.csv.gz`
and `M3/cache/candles_by_ticker.pkl`.

## Market maker before and after fees (added 2026-12-08)

MM PnL in `results/` is **before** Kalshi's maker fee (ws3's `pnl`). `MM_FEE=net` reruns the same tests with
the maker fee 0.0175·P·(1−P) per contract subtracted from every fill (ws3's `pnl_maker`), writing to
`results_net/`; strategy selection is redone on the after-fee numbers. Fees are not rounded up to the cent per
order as Kalshi does, so real fees are slightly higher. Taker strategies elsewhere already include the 0.07
taker fee.

    MM_FEE=net .venv/bin/python M3/<this folder>/evaluate.py

| test period (n = 2,821), $ per event | before fees | after maker fee |
|---|---|---|
| model-only filter | +0.374 [+0.166, +0.588] | +0.347 [+0.141, +0.559] |
| model + regex news, vs model-only | −0.025 [−0.164, +0.111] | −0.034 [−0.174, +0.102] |
| model + Bluesky, vs model-only | −0.020 [−0.062, +0.021] | −0.020 [−0.062, +0.021] |
