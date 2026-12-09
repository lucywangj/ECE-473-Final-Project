# ws5: what SWE-PreTrain suggests for our tennis neural net

Source: Wenhao Chai, "SWE-PreTrain: Solving SWE-bench Tasks with a 22.8M Model" (blog, 2026-12-06),
code at `github.com/wenhaochai/swe-pretrain`, agent-swarm log at `github.com/wenhaochai/swe-pretrain-swarm`.
All numbers about that work are the author's; we have not reproduced them.

## 1. What the paper actually does

* **Pretrain from scratch on one domain.** Models of 22.8M–905M non-embedding parameters, random init,
  trained one pass over ~63B tokens of coding-agent sessions. No general web pretraining, no teacher.
* **A metric that scores only the decisions.** *AgenticBPB* = bits per byte on the tool-call arguments
  (the commands and edits the agent writes). Everything else (issue text, file contents, test output,
  the agent's own reasoning) is context the model reads but is not scored on. Plain perplexity over the whole
  session ranked models *backwards* on a downstream benchmark, because tool output dominates the bytes.
* **The proxy is validated against the real goal.** Across 83 checkpoints, AgenticBPB vs SWE-bench solves
  has Spearman −0.85 (baseline ladder) and −0.93 (swarm ladder). Only after that did they trust it to pick
  architectures.
* **Held-out by entity.** Dev = 495 sessions from 66 repositories that never appear in training.
  The leaderboard score is on a hidden set from a *different* model on *unseen* repos: what wins is a recipe
  that transfers, not one tuned to the dev set.
* **Decontamination audit.** Every source checked against the 500 eval tasks; overlapping sessions dropped
  (`data/upstream_overlap_drops.json`).
* **Fixed judge, one change at a time.** A submission is `train.py` + `model.py`; the judge trains it
  from scratch under a fixed budget and scores it. Agents bundled many edits, so the host re-tested each change
  alone and kept only those that individually lowered the metric.
* **Loss weighting by token role.** Down-weighting reasoning/prose in the loss lowered AgenticBPB by 0.012,
  but hurt solves on tasks that need reasoning: the proxy can be gamed by the training recipe itself.
* **Long context and copying.** 63% of scored dev bytes are ≥32-byte strings that appeared earlier in the
  same session, so architectures that look back well (attention residuals, short convolutions) won.
* **The swarm** is not part of the model: 72 Claude agents over 5 days proposed and ran experiments against the
  fixed judge (556 scored runs), taking Dev AgenticBPB from 0.154 to 0.103.

## 2. Mapping each piece to our tennis problem

| SWE-PreTrain | Tennis analogue | Notes |
|---|---|---|
| Session of agent turns | A **match as a sequence of points** (MCP point-by-point: ~1.28M points, `data/tennis_MatchChartingProject/charting-m-points-*.csv`), and/or a **player's career as a sequence of matches** (TML, 108k matches) | Two different models; see §4. |
| Tool-call args = scored bytes | **Point winner** (and match winner). Score state, server, shot sequence, surface, etc. are context, not scored | Point-level log-loss feeds the Markov chain we already have, as the email to Niusha promised. |
| Reasoning/prose = context, down-weighted | **Auxiliary targets**: next shot type, rally length, serve direction | Their lesson: auxiliary text helped the real goal even when it worsened the proxy. Test both with and without. |
| AgenticBPB → SWE-bench solves | Point log-loss → **match log-loss vs Kalshi mid** (and the y − mid residual test) | We must show the proxy tracks the real target across checkpoints before using it to choose models. |
| Repo-disjoint dev; hidden final set | **Time-disjoint**: train ≤ 2023-12, validate 2024, test = Kalshi period 2025-06 → 2026-11 scored once. Optionally also hold out players | Same split as `tune_2024.py`, so results are comparable to M3. |
| Decontamination against eval tasks | Drop every charted match in the Kalshi test window from pretraining; reuse `check_round_order` | Our QF leak in M3 is exactly this failure. |
| Fixed judge, `train.py` + `model.py` | A small `tennis_judge.py`: fixed splits, fixed budget, writes `result.json` with val point-bits and match log-loss | Required before any automated or swarm-style search. |
| One-factor re-tests | Every change re-run alone vs a fixed baseline, several seeds | Guards against the best-of-66 trap we hit in tuning (−0.0034 on val, 0.0000 on test). |
| Long-context copying | **In-match adaptation**: how this player is serving *today* | The plausible edge for a sequence model over our tabular features. |

## 3. Scale: the main risk

| | SWE-PreTrain smallest ablation | Ours |
|---|---|---|
| Training tokens | 2.6B | ~1.28M points; perhaps 10–30M tokens if each point is encoded with its shot sequence |
| Model | 22.8M non-embedding | sensible range: 0.1M–2M |
| Passes | 1 | many epochs, heavy regularization, early stopping on val |

That is two to three orders of magnitude less data. Their architecture rankings were measured at 2.6B tokens
and should not be assumed to carry over; the **protocol** (metric choice, splits, decontamination,
one-factor ablations, fixed judge) does carry over.

M3 already found that logistic, GBM and MLP agree within 0.002 log-loss and trail Kalshi by ~0.013: the
bottleneck is information, not capacity. A pretrained sequence model can help only if it extracts
information our features miss: shot-level tendencies from MCP, or within-match form. That is the
hypothesis to test, not a bigger version of the current MLP.

## 4. Proposed work

0. **Coverage check (cheap, decisive).** For the 4,538 Kalshi events, how many players have charted MCP matches
   before the event, and how many? If coverage is thin, the point-sequence model can only cover a subset.
   **Result (2026-12-08).** 4,552 Kalshi events with a valid book (bid ≥ 1¢, ask ≤ 99¢, spread ≤ 10¢; M3 reports
   4,538 under its full filter). MCP has 7,566 men's charted matches and 1.28M points, the latest dated 2026-05-21.
   295 of 485 Kalshi players have at least one charted match (exact name match after accent folding, so slightly low).
   Charted matches *before* the event, for the less-charted of the two players:

   | window | median | both ≥ 1 | both ≥ 5 | both ≥ 20 | neither has any |
   |---|---|---|---|---|---|
   | all history | 6 | 84% | 53% | 26% | 1.5% |
   | last 2 years | 3 | 74% | 41% | 7.5% | 4.3% |
   | last 1 year | 1 | 60% | 19.5% | 1.4% | 12% |

   By level (both players ≥ 5 charted matches in the last 2 years): Slams 52%, Masters 58%, ATP 500 67%,
   ATP 250 38%, qualifying 4%. Only 315 Kalshi matches are themselves charted. Charting stops in May 2026,
   so recency gets worse through the second half of the test window.

   **Implication.** MCP is too sparse per player to be the *only* source of player information for the
   Kalshi test. Model A should learn general point dynamics from MCP but take player identity/state from
   TML (which covers every player), and the evaluation should report the well-charted subset separately.
   Model B (career sequences over TML) covers every event and is the safer main line.

1. **Build the judge.** Fixed splits (above), `train.py`/`model.py` contract, outputs val point log-loss,
   val match log-loss (through the Markov chain), runtime. CPU first; `torch` is not installed yet.
2. **Baselines inside the judge.** (a) current serve/return ratings → Markov; (b) current M3 ensemble.
3. **Model A: point-sequence model.** Small transformer or GRU over MCP points, with player and surface
   embeddings, predicting p(server wins point | everything earlier in the match + pre-match player state).
   Plug its per-point probabilities into our Markov chain for match and in-play probabilities.
4. **Model B: career-sequence model.** Sequence over each player's TML match history, producing a learned
   player state that replaces hand-built Elo/form features for the pre-match forecast.
5. **Validate the proxy.** Across checkpoints, does val point log-loss track val match log-loss? Only then
   use it to compare architectures.
6. **One-factor ablations** (multiple seeds): context length, auxiliary shot targets on/off, loss weights,
   model size, epochs.
7. **Score once on the Kalshi test period** with the existing M3 harness: Δ log-loss vs mid, stacking /
   encompassing test, ws3 market-maker filter at T−24h.
8. ~~Agent swarm~~ **Deferred (2026-12-08).** Not pursued for now; the fixed judge keeps it possible later.

## 6. Learnings applied to our network (decided 2026-12-08)

| Their practice | Our implementation |
|---|---|
| Render every source into one token format | `build_corpus.py`: charted matches as point sequences (MCP shot notation, one token per character); TML matches as each player's last 10 matches followed by the target match |
| Small custom tokenizer | Hand-built vocabulary; one token per player with ≥ 20 training-period matches, else `P:unk` |
| Score only the decisions | Per-token role: `target` (point winner, match winner), `aux` (shot characters, set scores), `ctx` (everything else). The trainer maps roles to loss weights |
| Down-weight reasoning, but check it doesn't hurt | `aux` weight is an ablation: 0, 0.05, 1 |
| Entity-disjoint dev | Time split: train < 2023-12-25, val = 2024, holdout ≥ 2025-01-01 (Kalshi window), scored once |
| Decontamination | Holdout matches never enter training; history context uses only strictly earlier matches (asserted in the builder) |
| Long context helps (copying from earlier in the session) | Within-match context for MCP; career history in context for TML |
| Proxy validated against the downstream goal | Val point/match bits vs val match log-loss across checkpoints, before comparing architectures |
| One change at a time, fixed budget | Fixed trainer, fixed steps; 3 seeds per change |
| Swap symmetry (ours, from M3) | Every match rendered in both player orders; predictions average the two |

**Corpus built (2026-12-08)**, `python M3/ws5_pretrain/build_corpus.py` (~1 min) → `M3/cache/ws5_corpus/`.
Vocabulary 1,268 tokens (892 player tokens). Sequences / tokens, both player orders counted:

| source | train | val (2024) | holdout (2025+) |
|---|---|---|---|
| tml (career history → match winner) | 151,078 / 26.0M | 20,708 / 3.6M | 44,326 / 7.8M |
| mcp (points; 2.08M scored point winners in train) | 11,988 / 34.7M | 1,536 / 4.1M | 1,526 / 4.2M |

Ordering rule: the scored token comes **before** anything that reveals it. MCP shot strings end in an outcome
code (`*` ace, `#` forced error, `@` unforced error), so `pw:` precedes the shots; set scores follow `w:`.
33% of holdout TML player slots are `P:unk` (players with < 20 training-period matches); they rely on rank
and history tokens.

## 7. Results log

**Run `s_default` (2026-12-08).** Preset `s` (1.18M non-embedding), 4,000 steps, AdamW lr 3e-3, w_ctx 0.02,
w_aux 0.05, half the steps from charted matches; 26 min on an M4 Pro (MPS). That is ~0.85 epochs of TML and
~45.8M tokens in total. Paired vs M3 on 2024 (`python M3/ws5_pretrain/compare.py s_default`):

| comparison (2024) | transformer | baseline | Δ [95% CI] |
|---|---|---|---|
| match, career history, Kalshi-like levels (n = 4,189) | 0.6336 | M3 ensemble 0.5965 | +0.037 [+0.028, +0.046] |
| same | | Elo 0.6198 | +0.014 [+0.006, +0.023] |
| match via Markov, charted (n = 743) | 0.6898 | M3 serve ratings → Markov 0.6068 | +0.083 [+0.030, +0.134] |
| point winner, charted (118k points) | 0.6506 | M3 serve ratings (static) 0.6476 | +0.003 [+0.002, +0.004] |

Worse than M3 everywhere and worse than Elo alone. The header probe gives near-coin-flip serve
probabilities, so the model is not separating players pre-match, and in-match context does not make up for it.
Validation stopped improving after ~2,000 steps while training loss kept falling.

**Run `exp1_tml_noctx` (2026-12-08).** Same model; career sequences only (`--p-mcp 0`), `--w-ctx 0`
(set-score aux stays 0.05), 8,000 steps (~3.4 epochs); 27 min.

| step | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 | 6,000 | 7,000 | 8,000 |
|---|---|---|---|---|---|---|---|---|
| 2024 log-loss, Kalshi-like levels | 0.644 | 0.635 | 0.628 | 0.623 | 0.626 | 0.622 | 0.625 | 0.625 |

Final: 0.6254 vs M3 ensemble 0.5965, Δ = +0.029 [+0.021, +0.037]; vs Elo 0.6198, Δ = +0.006 [−0.003, +0.015]
(not significant). Behind M3 at every level (Slams +0.035, Masters +0.036, 500 +0.028, 250 +0.032,
qualifying +0.021). Better than `s_default` by 0.008. Validation plateaus from ~3,500 steps (~1.5 epochs) while
training loss keeps falling: more passes do not help beyond that.

**Run `exp1b_tml_noctx_h40` (2026-12-08).** As `exp1_tml_noctx` but 40 past matches per player instead of 10
(corpus `M3/cache/ws5_corpus_h40`, built with `--n-hist 40`; TML sequences median 661 tokens vs 181) and
4,000 steps instead of 8,000 (so the cosine LR schedule also differs; exp1 had plateaued by ~3,500 steps).
~1.6 epochs; 98.6 min on an M4 Pro (steps 3,500 → 4,000 took 32 min vs ~9.5 min per 500 before, likely
machine contention or sleep).

| step | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 | 3,500 | 4,000 |
|---|---|---|---|---|---|---|---|---|
| 2024 log-loss, Kalshi-like levels | 0.693 | 0.653 | 0.622 | 0.621 | 0.619 | 0.621 | 0.619 | 0.619 |

Final: 0.6188 vs M3 ensemble 0.5965, Δ = +0.022 [+0.017, +0.028]; vs Elo 0.6198, Δ = −0.001 [−0.008, +0.006]
(level with Elo); vs exp1 (0.6254), Δ = −0.0066 [−0.0128, +0.0000] (paired, borderline). Gap to M3 by level:
Slams +0.038, Masters +0.030, 500 +0.022, 250 +0.018, qualifying +0.017. Longer history helps a little and
the model now matches Elo from raw results alone, but it is still clearly behind M3's hand-built features.

**Blend test (2026-12-08), 2024 only** (`python M3/ws5_pretrain/blend_test.py exp1b_tml_noctx_h40 exp1_tml_noctx`;
output `runs/blend_test.md`). P = σ(a + b·logit(M3) + c·logit(transformer)), two-fold time cross-fit
(Jan–Jun ↔ Jul–Dec), vs the same recalibration of M3 alone; n = 4,189.

| run | correlation with M3 (logits) | cross-fit Δ log-loss vs M3 | transformer coefficient (in-sample) | LR p |
|---|---|---|---|---|
| exp1b (40-match history) | 0.90 | −0.0000 [−0.0005, +0.0004] | −0.07 [−0.23, +0.09] | 0.40 |
| exp1 (10-match history) | 0.85 | +0.0009 [+0.0000, +0.0017] | +0.07 [−0.05, +0.19] | 0.23 |

The transformer adds no information beyond M3. The final retrain and Kalshi scoring are therefore not run;
the track ends with "learning from raw match history reaches Elo, and adds nothing to hand-built features".
