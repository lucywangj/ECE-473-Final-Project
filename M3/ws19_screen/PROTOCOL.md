# WS19 protocol: a screen of 9 "why would a player play better or worse than priced" ideas
(fixed 2026-12-09, before any feature was computed)

**Design: two stages.**
* **Stage 1 (this protocol): discovery on bookmaker history.** Every idea below is tested against the
  bookmaker price on ATP tour main-draw matches, 2003–2026. Ideas that pass go to stage 2.
* **Stage 2 (a later, separate protocol):** survivors only, re-tested pre-registered on Kalshi /
  Polymarket 2025–26 with the real book and fees. Only stage 2 can support a trading claim.

The tenth idea from the brainstorm (doubles load at the same event) is dropped before testing: no
doubles results are available (TennisMyLife has none; Sackmann's repository no longer resolves).

## Data

* **Odds:** Kaggle "ATP Tennis 2000–2025 Daily Pull" (compiled from tennis-data.co.uk), ATP main
  draw, per-match dates from 2003, one pair of decimal odds (margin ≈ 5–7 %, consistent with Bet365).
  Price `p` = proportional de-vig for Player_1. Rows with both odds > 1 only.
* **Players and history:** TennisMyLife (TML) tour main draw + Challenger 2003–2026 + tour qualifying
  2007–2026: player id, entry (Q/LL/WC/PR), hand, country (IOC), aces and service points.
* **Join:** each odds row is matched to a TML tour main-draw row by the pair of surnames (with first
  initial checked) and date within [TML tourney start − 3 d, start + 16 d]; the TML winner must agree.
  Unmatched rows are dropped and the match rate is reported.
* **Venues:** each TML tournament name is geocoded (Open-Meteo geocoding, hand-checked overrides) for
  coordinates and elevation.
* **Air quality:** Open-Meteo air-quality API, PM2.5, hourly; global data exist only from **2022-08**.

**No look-ahead.** Every feature uses only matches from earlier tournaments (TML) or earlier dates
(odds data), rankings shown on the match row, and venue facts.

## Model and tests

Logistic, no intercept (symmetric in the two players): `y ~ b·logit(p) + c·x`.
* **Oriented** features: `x = f(Player_1) − f(Player_2)`; c > 0 means the market under-weights f.
* **Shrink** features: `x = z·logit(p)` for a match-level variable z; c < 0 means outcomes are more
  random than priced when z is high.

p-values: Wald with cluster-bootstrap SE over tournament editions (tournament × year), B = 1000, two-sided.
**Correction: Benjamini–Hochberg at q = 0.10 over the 12 tests below.** Survivors go to stage 2.
Also reported: a joint likelihood-ratio test of all 12 features together (12 df).

| # | idea | feature | type | sample | expected sign |
|---|---|---|---|---|---|
| 1 | goal just reached (letdown) | first time (since 2000) ranked ≤ 100, ≤ 50 or ≤ 10, within the last 28 days | oriented | 2005+ | − |
| 2 | chasing a cutoff | rank 90–130 and the match falls 6–12 weeks before a Slam's start (its entry-list deadline is ~6 weeks before) | oriented | all | + |
| 3 | layoff rust | first or second tournament (within 21 days) after ≥ 60 days with no TML match (≥ 100 days if the return is in January); only players ranked ≤ 150 | oriented | all | − |
| 4a | qualifier | entry = Q | oriented | all | + |
| 4b | lucky loser | entry = LL | oriented | all | + |
| 5a | matchup: lefties | player's past residual vs left-handed opponents (Σ(y − p) / (n + 20), earlier matches only), applied when the opponent is left-handed | oriented | all | + |
| 5b | matchup: big servers | player's past residual vs big servers (opponent ace rate ≥ 0.10 per service point over the previous 365 days, ≥ 200 points), applied when the opponent is one | oriented | all | + |
| 6 | compatriots | both players from the same country | shrink | all | − |
| 7 | letdown after a peak | previous match (≤ 10 days ago) was a win at a price ≤ 0.30, or a title won ≤ 8 days ago | oriented | all | − |
| 8a | altitude: randomness | venue elevation ≥ 1,000 m | shrink | all | none (two-sided) |
| 8b | altitude: acclimatised | played a match at ≥ 1,000 m in the previous 10 days (earlier rounds count), at venues ≥ 1,000 m | oriented | altitude venues | + |
| 9 | air quality | day mean PM2.5 at the venue, 10:00–20:00 local, outdoor events | shrink | 2022-08+ | − |

## Out-of-sample and betting check

Rolling by year from 2010: fit `logit(p)` + all 12 features (and separately each BH survivor) on earlier
years, predict the next year. Report the log-loss gain vs the price recalibrated the same way (bootstrap
CI over editions), and a betting backtest at the quoted odds: back the side with `q × odds − 1 > θ`,
θ ∈ {0, 0.02, 0.05}, 1-unit stakes, ROI with an edition-cluster bootstrap CI.

## Robustness (reported, not used for selection)

* Idea 3 restricted to 2007+ (qualifying data present).
* Each oriented feature with a single price slope replaced by per-Series slopes (Grand Slam, Masters,
  500, 250).

## Known limits, fixed in advance

* ITF results are missing, so a player who played only ITF events can look "laid off"; the ≤ 150 rank
  restriction limits this.
* Altitude venues on the ATP tour are few (Bogotá, Quito, Gstaad, Johannesburg), so 8a/8b have low
  power; their real test is Challenger altitude events in stage 2.
* Air quality has ~4 years and mostly low PM2.5 at tour venues.
* Bookmaker odds, probably near closing; a stage-1 result says the bookmaker missed something, not
  that Kalshi does.
