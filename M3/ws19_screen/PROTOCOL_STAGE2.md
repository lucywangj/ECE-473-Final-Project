# WS19 stage 2 protocol: do the stage-1 leads hold on Kalshi and Polymarket?
(fixed 2026-12-09, after stage 1 and before any stage-2 feature was computed)

**Question.** Stage 1 found three biases in bookmaker odds (ATP 2003–2026). Do the prediction markets
we could actually trade have them, and can they be traded after real costs?

## Hypotheses (Holm correction, α = 0.05 over 3)

| # | hypothesis | from stage 1 | expected sign |
|---|---|---|---|
| H1 | **already played at the event** (an earlier round, qualifying, or entry = Q) vs a player making a first appearance | exploratory finding that unifies 4a + 8b (c = +0.095 at < 1,000 m) | + |
| H2 | **letdown**: previous match ≤ 10 days ago was a win at a price ≤ 0.30, or a title won ≤ 8 days ago | test 7 (c = −0.123) | − |
| H3 | **acclimatised at altitude**: H1's feature, or a tournament at ≥ 1,000 m in the previous 14 days, at venues ≥ 1,000 m | test 8b (c = +0.39) | + |

H1 was found after looking at the stage-1 data, so stage 2 is its first real test.

## Samples (all already collected; nothing new is fetched)

| sample | events | price at decision time | used for |
|---|---|---|---|
| **Kalshi ATP** | the M3/ws16 set: 4,538 `KXATPMATCH` events, valid book at T (bid ≥ 1¢, ask ≤ 99¢, spread ≤ 10¢, quote ≤ 120 min old) | mid at T = start − 15 min; bid/ask for trading | H1, H2 |
| **Kalshi WTA** | the ws16 WTA set: `KXWTAMATCH` events with a Polymarket start, same book filter | mid at T = start − 15 min; bid/ask | H1, H2 |
| **Polymarket Challenger** | the ws13 set: 5,524 Challenger matches | last trade at D = start − 15 min | H1, H2, H3 |

**Features.**
* ATP and Challenger: from TennisMyLife (2018–2026; tour qualifying shares the main draw's
  tournament id). "Already played" = the player has an earlier-round row at the same tournament id,
  or entry = Q. Previous match (H2) = the player's latest earlier TML match at any level. Its price is
  the Kalshi mid if that match is in our Kalshi data, else the Polymarket price if it is in ws13's data,
  else our Elo model's probability. A title = previous match was a final the player won.
* WTA: no TML data, so from Kalshi's own WTA markets. "Already played" = the player had an earlier
  Kalshi WTA market at the same venue within 16 days. Qualifying isn't on Kalshi, so qualifiers count as
  first appearances there (this biases WTA toward zero). Previous match = the player's previous Kalshi
  WTA market (price = its mid); a title = that market was the last one at its venue and edition, and the
  player won it.
* Altitude: venue elevations from ws19 stage 1 (`cache/venues.csv`, hand-checked). 387 Polymarket
  Challenger matches at 14 venues ≥ 1,000 m.

## Tests

Logistic, no intercept, with a separate price slope per sample: `y ~ Σ_s b_s·logit(p) + c·x`,
x = f(player) − f(opponent), oriented as in stage 1. H1 and H2 are pooled over the three samples; H3
uses Polymarket Challenger at altitude venues. p-values: Wald with cluster-bootstrap SE over tournament
editions (B = 2,000), two-sided; **Holm over H1–H3**. Per-sample estimates are reported as secondary.

**Power (stated in advance).** If the stage-1 effects are real and the same size, stage 2 has roughly
60–70 % power for H1, 40–50 % for H2 and 30–40 % for H3. A null here is therefore weak evidence of absence.

## Trading test (pre-registered; no parameter is fitted on stage-2 data)

Forecast `q = sigmoid(logit(mid) + 0.095·x_played − 0.123·x_letdown)`; at altitude venues the
acclimatised term `0.39·x_accl` replaces the played term. The coefficients are fixed from stage 1.
* **Kalshi (ATP + WTA):** buy YES at the ask if `q − ask − fee(ask) > θ`; buy NO at `1 − bid` if
  `(1 − q) − (1 − bid) − fee(1 − bid) > θ`; fee(P) = 0.07·P·(1 − P) per contract; θ ∈ {0, 0.01, 0.02}.
  **Primary trading claim:** pooled Kalshi, θ = 0, mean profit per contract with a CI above 0
  (edition-cluster bootstrap).
* **Polymarket Challenger:** price ± an assumed 1¢ half-spread (as in ws13), no fee. Secondary.

## Secondary (uncorrected, labelled as such)

1. Per-sample estimates for H1 and H2.
2. The day-before horizon: Kalshi ATP mid at T − 24 h (mid − drift24) and Polymarket at D − 24 h.
3. Overlap check: Kalshi ATP 2025–26 outcomes were also in stage 1's bookmaker data (about 7 % of it).
   H1's stage-1 estimate is recomputed on bookmaker data before 2025-06-01 only, to show it doesn't depend on
   the overlap.

## Amendment (2026-12-09, after building features, before running any test)

* **H1 drops the Challenger sample.** TennisMyLife's Challenger files have no entry codes and no
  qualifying rounds, and 32-player Challenger draws have no byes, so "already played vs first
  appearance" can't be measured there (only 33 of 5,524 matches would be active). H1 is pooled over
  Kalshi ATP (946 active) and Kalshi WTA (801 active). Challenger remains in H2 and H3.
* **H3 in practice** rests on players who played an altitude Challenger in the previous 14 days
  (40 active matches at the 14 altitude venues), for the same reason.
* **Power, recomputed from the actual active counts** (stage-1 effect sizes, stage-1 SEs scaled by
  √(active ratio), Holm thresholds): H1 ≈ 30–40 %, H2 ≈ 45–55 %, H3 ≈ 10–15 %. The estimates above were too
  optimistic. A null on H1–H3 is weak evidence.
