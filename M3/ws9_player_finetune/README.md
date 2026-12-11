# ws9: per-player fine-tuning on top of M3 (ATP)

Extends Josh's Swiatek experiment (`origin/josh-attempts`, `tennis-kalshi/`) from one player to many. His result:
tuned on her earlier matches, the model's Roland Garros gain rested on one belief learned from two matches,
and on all 27 pre-match prices after Roland Garros Kalshi beat every setting. A single player can't say
whether per-player fine-tuning helps; this tests it pooled over every ATP player with enough history.

## Analysis plan (fixed 2026-12-09, before any player adjustment was fitted or scored)

**Pretrained model.** M3's ensemble (logistic + GBM + MLP on `M3/cache/features.pkl`, default settings, as in
`preds.pkl`). Out-of-sample predictions for every TML match 2019-01-01 to 2026-11-30 from walk-forward refits
(`base.py`: yearly blocks 2019–2024, then 2025-01..05, then quarterly; 7-day guard as in M3's `walk_forward`).
For Kalshi events the base is `preds.pkl`'s `p_ensemble` (monthly refits), unchanged.

**Fine-tuning (L2-SP).** For player P, logit P(P wins) = base logit + x·δ_P, where x is from P's side:

| feature | pattern it can capture |
|---|---|
| 1 | overall level the base model misses |
| clay, grass | surface specialists (hard is the reference) |
| indoor | indoor / fast-court players |
| bo5 | best-of-five (Slam) players |
| opp_lefty | trouble with left-handers |
| opp_tall (opponent ≥ 193 cm) | trouble with big servers |
| opp_top20 (opponent ranked ≤ 20) | over- or under-performing against the elite |
| short_rest (own rest ≤ 1 day) | back-to-back matches |

δ_P is fit on P's past matches (OOS base logit as offset), weighted by recency (half-life h), with an L2
penalty λ·|δ|² pulling it to 0 (= the pretrained model). The opponent's own δ is not used while fitting P.
A match's forecast adds both players' adjustments: base + x_A·δ_A − x_B·δ_B. Players need ≥ 30 past matches
(2019 on, OOS base available), otherwise δ = 0.

**Settings chosen on 2024 only.** Grid: λ ∈ {1, 3, 10, 30, 100}, h ∈ {1, 2, 4 years, none},
features ∈ {level only, all nine}. δ fit on matches before 2024-01-01 minus 7 days; scored on 2024 TML matches
at Kalshi-like levels (G, M, 500, 250, F, Q). Choice = lowest pooled 2024 log-loss. If no setting beats the base
on 2024, the plan still scores the best one on Kalshi once (to report the null), with no further tuning.

**Kalshi scoring (once).** Monthly refits of δ over 2025-06..2026-11 (fit on matches before the month minus
7 days), applied to every Kalshi ATP match (`preds.pkl`, n = 4,853). Two primary tests (Bonferroni α = 0.025):
1. **Fine-tuned vs M3:** Δ log-loss (fine-tuned − M3), 95% CI from resampling events; also resampling players.
2. **Adds to the market?** Likelihood-ratio test of the adjustment (fine-tuned logit − M3 logit) in
   y ~ logit(Kalshi mid at T) + logit(M3) + adjustment; plus the time-split blend (weights fit on events
   settling before 2026-03-01, scored after) against market + M3.
Market making (ws3's early-window filter with fees) only if test 2 passes.

**Pre-registered notable players** (descriptive, exploratory per player; no claims from per-player p-values):
Djokovic (Slams/best-of-five), Alcaraz, Sinner (indoor/hard), Medvedev (hard/indoor, weak clay), Ruud, Tsitsipas,
Báez, Etcheverry, F. Cerundolo, Darderi (clay), Zverev, Shelton and Draper (lefties), Hurkacz and Opelka (big
servers), Fritz (grass), Mannarino (indoor/fast), de Minaur and Rublev (records against the top 20), Musetti,
Bublik, Monfils. Report each one's δ (with SE) as of 2026-06, Kalshi n, and Δ log-loss vs M3 and vs Kalshi.

**Diagnostic:** are the patterns stable? δ per feature fit on 2019–2022 vs 2023–2026, correlated across players
with ≥ 100 matches in each half (as ws7 did for heat).

WTA is not covered: only ATP Kalshi and TML data are in this repo. Josh's `pull_kalshi.py` downloads WTA markets;
the same test on WTA needs those plus WTA TML features.

## Results (2026-12-09)

    python M3/ws9_player_finetune/base.py       # OOS M3 ensemble for 71,947 TML matches since 2019 (~1 min)
    python M3/ws9_player_finetune/finetune.py   # 2024 grid, Kalshi scoring, tests (~5 min); results/log.txt

**2024 validation** (4,189 matches, 532 players with ≥ 30 past matches; `results/val_grid.csv`). Every setting
with a real amount of fine-tuning is *worse* than M3; the more freedom, the worse:

| setting | Δ log-loss vs M3 on 2024 |
|---|---|
| all nine patterns, λ = 1 (weak pull to M3) | +0.020 to +0.024, CI above 0 |
| all nine patterns, λ = 10 | +0.003 to +0.004, CI above 0 |
| level only, λ = 1 | +0.003 to +0.005, CI above 0 |
| level only, λ = 100, no decay (**chosen**) | −0.00007 [−0.0005, +0.0004] |

The best setting is the one that barely moves M3: median adjustment 0.024 logit (about 0.6 percentage points).

**Kalshi, scored once** (4,853 events, monthly refits, 634–758 players fine-tuned):
1. Fine-tuned vs M3: +0.0001 [−0.0004, +0.0006] (resampling events); [−0.0005, +0.0007] (resampling players). No gain.
2. Adds to market + M3: coefficient +0.005, LR = 0.00, p = 0.98; time-split blend +0.00000. No gain.
   (Kalshi 0.5861, M3 0.6059, fine-tuned 0.6059 on the 4,816 events with a mid.)
Market making not run (gate: test 2 had to pass).

**Notable players** (`results/notable.csv`, exploratory): only Sinner (+0.137 ± 0.061) and Alcaraz (+0.134 ± 0.061)
have level shifts beyond two standard errors (M3 slightly underrates the top two; with 22 players, one or two
such results are expected by chance); the rest are within two, and the change vs M3 on their own Kalshi matches is between −0.009 and +0.007.
Kalshi beats both M3 and the fine-tuned model for most of them; the exceptions (Djokovic, Draper, Hurkacz, Fritz,
Shelton) are the same with or without fine-tuning.

**Why: the patterns aren't stable** (`results/stability.csv`). For 161 players with ≥ 100 matches in each half,
the correlation between a player's pattern in 2019–22 and in 2023–26 is 0.19 (level), 0.22 (clay), 0.21 (top-20
opponents), 0.11 (grass), 0.13 (best-of-five), 0.08 (indoor, tall opponents, short rest) and −0.02 (left-handed
opponents). Most of what looks like a "clay specialist" or "big-match player" beyond M3's surface Elo and serve
ratings is noise, which is what Josh's Swiatek clay belief showed for one player.

**Conclusion.** Josh's single-player result generalises: per-player fine-tuning, tested across every ATP player
with enough history and chosen without looking at Kalshi, adds nothing to M3 and nothing to the market.
M3 already contains the stable part of each player's patterns (surface-specific Elo, serve/return ratings).
