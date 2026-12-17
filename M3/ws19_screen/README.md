# WS19: a screen of 9 "why would a player play better or worse than priced" ideas (stage 1)

**Question.** Brainstormed reasons a player might play better or worse than the market expects:
ranking milestones, chasing an entry cutoff, layoff rust, qualifiers and lucky losers, style
matchups, compatriots, a letdown after a peak, altitude and air quality. Does the bookmaker price
miss any of them? Tests were fixed in [PROTOCOL.md](PROTOCOL.md) before any feature was computed.
This is **stage 1** (discovery on bookmaker history). Stage 2 re-tests the survivors on Kalshi and
Polymarket, and only stage 2 can support a trading claim.

**Short answer: three ideas pass the screen, but none beats the bookmaker after its margin, and stage 2 (below) finds none of them on Kalshi or Polymarket.**
Qualifiers beat their price, players coming off a big upset or a title under-perform it, and
players who had already played at an altitude venue beat it. All 12 together: joint p < 0.0001.
Unlike ws16, something here is real. But out of sample the features add ≈ 0 log-loss, and every
betting rule's ROI CI includes zero at the bookmaker's ~5 % margin. An exploratory check suggests
two of the three survivors share one mechanism: **a player who has already played a match at the
event beats their price against one playing their first.**

## Data

| item | |
|---|---|
| odds | Kaggle "ATP Tennis 2000–2025 Daily Pull" (from tennis-data.co.uk, ~Bet365), ATP tour main draw 2003–2026, per-match dates. Price = proportional de-vig. |
| players | TennisMyLife tour + Challenger 2003–2026, qualifying 2007–2026: id, entry (Q/LL), hand, country, aces and service points. |
| join | Surname pair (all runs of surname tokens, so "Bautista R." = "Roberto Bautista Agut"), date within the tournament window, same winner: **99.2 %** of 2003+ odds rows; 296 rows that claimed the same TML match were dropped. Sample: **59,663 matches, 1,523 editions**. |
| venues | ~2,400 tournament names geocoded (Open-Meteo); every venue ≥ 700 m and every tour venue checked by hand (about 30 fixes, e.g. Los Cabos had been placed at 1,750 m). ATP altitude venues ≥ 1,000 m: Gstaad, Bogotá, Quito, Johannesburg (895 matches). |
| air quality | Open-Meteo PM2.5, outdoor events, 2022-08+ (9,174 matches). |

Spot checks: Nadal's 2013 and Federer's 2017 comebacks are flagged as layoff returns, Sinner's
first top-10 week (Nov 2021) as a milestone, and Cecchinato's 2018 French Open run as a letdown sequence.

The tenth brainstormed idea (doubles load) was dropped before testing: no doubles results are available.

## Results: stage 1 (Benjamini–Hochberg, q = 0.10, 12 tests)

Model `y ~ b·logit(p) + c·x`; CIs from a cluster bootstrap over editions. "Win vs price" is the
flagged player's raw win rate against their de-vigged price when only one side is flagged.

| # | idea | c [95% CI] | p | win vs price | passes |
|---|---|---|---|---|---|
| 4a | **qualifier** | +0.097 [+0.050, +0.141] | < 0.0001 | 37.2 % vs 36.4 % (n = 10,799) | **yes** |
| 7 | **letdown after a big upset win (price ≤ 0.30) or a title** | −0.123 [−0.199, −0.054] | 0.0007 | 38.5 % vs 41.4 % (n = 4,941) | **yes** |
| 8b | **already played at an altitude venue** | +0.390 [+0.048, +0.707] | 0.021 | 44.2 % vs 36.8 % (n = 224) | **yes** |
| 3 | layoff rust (first two events back, ranked ≤ 150) | −0.124 [−0.254, +0.002] | 0.060 | 53.2 % vs 55.3 % (n = 1,176) | no |
| 8a | altitude venue (more random?) | −0.130 [−0.268, +0.038] | 0.097 | | no |
| 6 | compatriots (more random?) | +0.072 [−0.011, +0.164] | 0.10 (opposite sign) | | no |
| 4b | lucky loser | +0.079 [−0.039, +0.181] | 0.16 | | no |
| 2 | chasing a Slam entry cutoff | +0.037 [−0.032, +0.097] | 0.24 | | no |
| 1 | rank milestone just reached | −0.025 [−0.117, +0.068] | 0.61 | | no |
| 5a | matchup residual vs lefties | −0.06 [−0.86, +0.84] | 0.88 | | no |
| 9 | air quality (PM2.5) | +0.002 [−0.047, +0.053] | 0.93 | | no |
| 5b | matchup residual vs big servers | −0.01 [−0.59, +0.59] | 0.98 | | no |

The qualifier's raw gap (+0.8 pts) looks smaller than c suggests because the bookmaker price has a
favourite–longshot bias (slope 1.11): qualifiers are mostly underdogs, and underdogs as a group
under-perform their price, but qualifiers don't.

**Out of sample** (rolling by year, 2010+, 41,207 matches): log-loss gain vs the recalibrated price.
All 12: −0.0001 [−0.0005, +0.0003]. Qualifier: −0.0001. Letdown: +0.0001 [−0.0001, +0.0003]. Altitude: 0.0000.

**Betting at the quoted odds** (1-unit stakes): no CI excludes zero. Qualifier θ = 0: +0.7 % [−3.4, +4.5]
(1,325 bets). Letdown θ = 0: −3.9 % [−7.6, +0.2]. Altitude: +8–9 % [about −15, +30] on 155–211 bets.
All 12 at θ = 0.05: +15 % [−2, +35] on 310 bets.

**Robustness.** With per-tier price slopes (Slam, Masters, 500, 250): qualifier p < 0.0001, letdown
p = 0.0003, layoff p = 0.049. Layoff restricted to 2007+ (qualifying data present): p = 0.10.

## Exploratory: one mechanism behind two survivors? (`explore.py`, not pre-registered)

Test 8b's "acclimatised" player had already played at the event, mostly an unseeded first-round winner
against a seed coming off a bye. The same feature at venues **below** 1,000 m:

| sample | c [95% CI] | p | n active |
|---|---|---|---|
| altitude venues (8b) | +0.41 [+0.09, +0.72] | 0.012 | 218 |
| venues < 1,000 m | **+0.095 [+0.060, +0.131]** | < 0.0001 | 13,831 |

Fitted together at sea level, "already played" (c = 0.073) absorbs most of the qualifier effect
(c = 0.041). So qualifiers and altitude may both reflect one thing: **match rhythm and court
familiarity are under-priced against a player making their first appearance**, possibly more so
at altitude, where conditions differ most. This fits tennis lore that top seeds are vulnerable in
their first match after a bye. It was found after looking at the data, so it needs its own
pre-registered test.

## What this means

* The bookmaker price misses a few things, each worth 1–3 percentage points on a few percent of
  matches. That's too small to clear a ~5 % bookmaker margin, which is why the betting tests are null.
* Kalshi's costs are lower (about 1–2¢ spread plus fee), so the same bias could be tradable there,
  if Kalshi has it at all. ws16 found Kalshi better calibrated than this bookmaker (slope 0.99).
* **Stage 2** (separate protocol, Kalshi/Polymarket 2025–26, real book and fees) should test:
  (1) already played at the event vs first appearance (the general form of 4a + 8b), (2) letdown after
  a big upset or title, (3) altitude on Challenger events, where Polymarket has many more of them
  (Bogotá, Quito, Mexico City, Cuenca and others).

## Reproduce

```bash
python M3/ws19_screen/venues.py     # geocoding, ~20 min first time, cached
python M3/ws19_screen/build.py      # join + features + PM2.5, ~5 min -> cache/sample.pkl
python M3/ws19_screen/analyze.py    # ~20 min -> results/
python M3/ws19_screen/explore.py    # exploratory check -> results/explore_log.txt
```

## Extension: adding 2001–2002 with estimated match dates (not pre-registered)

Before 2003 the odds data carries only each tournament's start date (2000 has no odds at all). For
2001–02, each match's date is estimated as TennisMyLife's tournament start plus the median offset for
its draw size and round, learned on 2003–2010. Validated on 2003–04 (from a 2005+ fit): **53 % exact,
94 % within 1 day, mean error 0.55 days**, well inside ws19's 8–28-day feature windows. Join rate 99.2 %;
sample **64,731 matches** (+5,068). Run with `build.py 2001` and `analyze.py 2001` → `results/ext2001/`.

| test | 2003–2026 (pre-registered) | 2001–2026 (extension) |
|---|---|---|
| 4a qualifier | +0.097, p < 0.0001 ✓ | +0.102, p < 0.0001 ✓ |
| 7 letdown | −0.123, p = 0.0007 ✓ | −0.125, p = 0.0002 ✓ |
| 8b acclimatised at altitude | +0.39, p = 0.021 ✓ | +0.40, p = 0.016 ✓ |
| 3 layoff rust | −0.124, p = 0.060 | −0.128, p = 0.037 (misses BH's 0.033) |
| 4b lucky loser | +0.079, p = 0.16 | +0.094, p = 0.086 |

✓ = passes Benjamini–Hochberg. Same survivors, slightly sharper; everything else unchanged. Out of
sample is still ≈ 0. One betting cell now excludes zero (all 12 at θ = 0.05: +16.6 % [+1.1, +35.0], 316 bets).
It is one of 15 uncorrected betting comparisons, so it is likely chance. None of this changes stage 2.

---

# Stage 2: the leads on Kalshi and Polymarket

Pre-registered in [PROTOCOL_STAGE2.md](PROTOCOL_STAGE2.md), with one amendment made before any test
was run (TennisMyLife has no Challenger entry codes or qualifying, so H1 uses Kalshi only).
Samples: Kalshi ATP (4,499 events) and Kalshi WTA (3,763) at T with the real book, and Polymarket
Challenger (5,524) at D. Coefficients for the trading test were fixed from stage 1.

**Short answer: nothing replicates, and the fixed-coefficient trading rule loses money.**

| hypothesis | c [95% CI] | p | n active | stage-1 c |
|---|---|---|---|---|
| H1 already played at the event (Kalshi ATP + WTA) | +0.062 [−0.036, +0.162] | 0.21 | 1,747 | +0.095 |
| H2 letdown (all three samples) | **+0.059** [−0.040, +0.161] | 0.25 | 1,895 | −0.123 |
| H3 acclimatised at altitude (Challenger ≥ 1,000 m) | −0.26 [−1.18, +0.64] | 0.70 | 40 | +0.39 |

No test passes Holm.
* **H1** points the same way in both Kalshi samples (ATP +0.057, WTA +0.068) and its CI contains both
  zero and the stage-1 value, so it is **inconclusive**. Power was only about 30–40 %. The stage-1 estimate
  doesn't depend on the overlapping 2025–26 matches: on bookmaker data before 2025-06 it is +0.097
  [+0.060, +0.136], p < 0.0001.
* **H2 fails.** The estimate has the wrong sign in every sample, and the CI excludes the stage-1 effect
  size (−0.123). The prediction markets don't over-price players after a big upset or a title, even
  though this bookmaker did. Caveat: stage 2's previous-match prices include Elo-model prices for
  qualifying and Challenger matches, so letdown is flagged more often (19 % of ATP events vs 8 % in stage 1).
* **H3** has only 40 active matches, so it is uninformative.
* Day-before horizon (secondary): H1 +0.047 [−0.14, +0.21], H2 −0.005 [−0.17, +0.16].

**Trading** (stage-1 coefficients, no refitting):

| venue | θ | bets | profit per contract [95% CI] |
|---|---|---|---|
| Kalshi taker, ATP + WTA (ask/bid + fee) | 0 | 1,468 | **−1.5¢** [−3.7, +0.5] |
| Kalshi | 0.01 / 0.02 | 28 / 19 | +9.8¢ / +18.0¢, CIs include 0 (too few bets) |
| Polymarket Challenger (1¢ half-spread) | 0 | 795 | **−3.1¢** [−5.8, −0.3] |

The Polymarket loss comes mostly from the letdown term, which points the wrong way there.

## What this means

* The bookmaker biases from stage 1 are **not present, or not detectable, on Kalshi and Polymarket**.
  Letdown looks like a bookmaker-specific bias. Bookmakers may shade prices toward players coming
  off a big upset, perhaps because those are the players the public bets on.
* "Already played vs first appearance" remains the one open lead. Its direction agrees in three
  independent datasets (bookmaker 2003–25, Kalshi ATP, Kalshi WTA). But even at its stage-2 point estimate
  (+0.06 log-odds, about 1.5 points on ~20 % of matches) it is smaller than a Kalshi taker's round-trip cost
  (half-spread + fee ≈ 2–3¢). It could only be traded as a maker, by not quoting against it (as in ws3).
* To settle H1 would take roughly 3× the active Kalshi events, about 2–3 more years of data at the
  current pace, or a forward paper-trading test that accumulates events from now on.

## Reproduce stage 2

```bash
python M3/ws19_screen/stage2.py     # ~10 min -> results/stage2_*.csv, stage2_log.txt
```
