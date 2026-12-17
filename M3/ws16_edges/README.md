# WS16: tennis-knowledge and crowd edges vs Kalshi

**Feedback addressed.** "Market makers already use huge datasets; to compete you need a specific
edge from tennis knowledge or data others wouldn't think of." Ratings, rank, serve/return, H2H and
form are already in M3 and in the market. This workstream tests four kinds of information that
are *not* in standard datasets, on the same 4,538 Kalshi events, with every test fixed in advance
in [PROTOCOL.md](PROTOCOL.md).

| family | idea | data that others would not use |
|---|---|---|
| 1 recovery | Rest measured in **hours**, not days: a 1 a.m. finish followed by an 11 a.m. start counts as "1 day" in every dataset | Kalshi's market close times give the real end of each player's previous match |
| 2 crowd | Kalshi is a US retail market: stars, Americans and long shots may be over-bet, and bettors may overreact to the last result or price move | Kalshi's own volume history (attention), previous-match surprise vs Kalshi's price, 24 h price drift |
| 3 schedule | Motivation and logistics: warm-up events before Slams, home events, continent and time-zone changes, points to defend, late season | Hand-built venue table (country, time zone, region) for 70 ATP events + TML schedule |
| 4 conditions | First match on a new surface, start of a surface swing, court speed (and this year's change), venue affinity | Ace-rate court-speed proxy from earlier rounds of the same event; player's history at the venue |

Reproduce (after M3's caches): `python M3/ws16_edges/build.py`, `python M3/ws16_edges/analyze.py`.
Tables are in `results/`; the full console output is `results/analyze_log.txt`.

## Results

**No pre-registered test is significant after Bonferroni (α = 0.05/24 = 0.0021), and no
out-of-sample stack beats the market.**

Residual tests, `y ~ logit(mid) + x` (strongest first; coefficients per SD; full table in
`results/residual_tests.csv`):

| test | coef | p | expected sign? |
|---|---|---|---|
| 1c late finish (prev. match ended 22:00–05:00 local, back within 36 h) | −0.080 | **0.016** | yes |
| 4a first match on this surface in 60 days | −0.066 | 0.047 | yes |
| 2f price drift T−24h → T (overreaction) | −0.072 | 0.049 | yes |
| 4b first week of a surface swing (× logit price) | −0.15 | 0.11 | yes |
| 1a log hours of recovery | −0.009 | 0.78 | no |
| 1e hours beyond TML day-rest | +0.010 | 0.77 | yes |
| 2a favourite–longshot slope (b = 0.992) | — | 0.83 | — |
| 2b top-10 / 2c attention / 2d American | ≈ 0 | 0.90 / 1.00 / 0.30 | — |
| 3a–3g warm-ups, home, travel, points to defend, late season | — | all ≥ 0.28 | — |

* **Recovery in hours.** Kalshi timed the previous match for 65% of player-sides, and the hours do
  differ a lot within a TML "day" (TML's 2 days of rest spans roughly 30 to more than 100 hours). But the
  market already prices ordinary rest: neither log hours (1a), < 24 h (1b) nor hours beyond days (1e)
  explains its errors. Only the extreme case points the expected way: in 134 matches where one player
  finished late at night and was back within 36 h, that player won **37%** of the time at an average
  price of **47%** (gap −9.5 pts [−16.7, −1.9]). It is the strongest result here, but one of
  24 tests and not significant after correction.
* **Kalshi's crowd shows no exploitable bias.** Prices are calibrated (slope 0.992; favourites
  within ±2 pts in every price bin), and stars, Americans, high-attention players and players coming off
  upsets are all priced correctly. The 24 h drift effect is weak and only shows up in the most liquid third.
* **Schedule and motivation:** nothing. Warm-up weeks before Slams, home events, travel across
  continents or time zones, points to defend and late-season matches are all priced in.
* **Conditions:** surface switches point the expected way (a player's first match on a surface in
  60 days: priced 52.8%, won 47.7%, n = 310), but are not significant. Court speed and its
  interaction with serve-heavy players: nothing.

**Out of sample** (rolling monthly stacks, 3,892 events), Δ log-loss vs market [95% CI]: recovery
+0.0024 [0.0007, 0.0040], crowd +0.0019 [0.0002, 0.0037], schedule +0.0028 [0.0008, 0.0048],
conditions +0.0029 [0.0004, 0.0052], all +0.0083 [0.0045, 0.0122]. Every stack is *worse*
than the plain market: the extra features add noise. Taker trading on the stacks loses 3¢ per
contract at low thresholds; the one positive cell (conditions, θ = 10¢: +22¢, n = 34) is the best of 30
cells and is not evidence of an edge.

## What this means

Information known to tennis people but missing from datasets, including exact recovery hours, the
pre-Slam schedule, travel, home events and court speed, is **already in Kalshi's price**. So are the
behavioural biases we expected from a US retail crowd. Together with ws1–ws13, this is strong evidence
that Kalshi's pre-match ATP price is efficient with respect to public information.

Both nominal leads, **late-night finishes** and **first match on a new surface**, were then
re-tested on new WTA and Challenger matches (below). Neither replicates.

## Confirmation test of the late-finish lead (WTA + Challenger, pre-registered)

The ATP lead (1c) was re-tested once, on two samples that played no part in finding it, with its
definition unchanged and the test fixed in advance (PROTOCOL.md addendum).

* **WTA on Kalshi** (`wta.py`): 5,268 `KXWTAMATCH` events collected; 3,787 joined to a Polymarket
  scheduled start (99.98% winner agreement; Kalshi close 30–300 min after the start); 3,763 with a
  valid Kalshi book at start − 15 min. Previous-match end = Kalshi close time. (Kalshi's
  `occurrence_datetime` is a placeholder, not the start: matches close a median 170 min after it,
  some days before it.)
* **Challenger on Polymarket** (ws13 sample, 5,523 matches): previous-match end = last minute the
  Polymarket price was inside (0.03, 0.97). Checked on 4,102 ATP matches listed on both exchanges:
  median 7 min before Kalshi's close, 97% within 1 h. 443 histories cut off at start + 3 h were
  extended (`fetch_pm_ext.py`). Hand-built time zones for 200 Challenger venues (`venues.py`).

| sample | matches | late-finish matches | price | won | gap [95% CI] | one-sided p |
|---|---|---|---|---|---|---|
| ATP, Kalshi (discovery) | 4,538 | 134 | 46.8% | 37.3% | −9.5 [−16.7, −1.8] | 0.008 |
| WTA, Kalshi | 3,763 | 86 | 47.8% | 52.3% | +4.6 [−5.2, +14.5] | 0.82 |
| Challenger, Polymarket | 5,523 | 70 | 49.9% | 48.6% | −1.4 [−12.5, +9.7] | 0.41 |
| **WTA + Challenger (primary)** | 9,286 | 156 | 48.7% | 50.6% | **+1.9 [−5.4, +9.3]** | **0.70** |

Cluster bootstrap over tournament-weeks gives the same picture (pooled +1.9 [−4.7, +8.4], p = 0.72),
and so does the LR test (pooled coefficient +0.09, p = 0.59). Full output: `results/confirm_log.txt`.

**The lead does not replicate.** On new matches, late-finish players won as often as their price
said, and the WTA gap even has the opposite sign. The pooled CI excludes a gap as large as the ATP
one (−9.5 pts), so the ATP result was most likely the chance hit expected from 24 tests. This
shows Kalshi (and Polymarket) price late-night finishes correctly too.

Reproduce: `python M2/scripts/collect_kalshi.py --series KXWTAMATCH --raw data/kalshi_wta/raw
--out data/kalshi_wta/processed` (only `markets.jsonl` is needed; the full candle download can be
stopped once it starts), `python M3/ws16_edges/fetch_pm_ext.py`, `python M3/ws16_edges/wta.py`,
`python M3/ws16_edges/confirm.py`, `python M3/ws16_edges/confirm_surface.py`.

## Confirmation test of the surface-switch lead (WTA + Challenger, pre-registered)

Same design for 4a (a player's first match on a surface in 60 days while active in the last 30),
fixed in PROTOCOL.md addendum 2 before running (`confirm_surface.py`). Challenger histories come from
TennisMyLife, exactly as in `build.py`. WTA histories come from the players' earlier Kalshi WTA markets,
with surfaces from a hand-built venue table, so lower-level WTA matches are not visible (events from 2025-08-17 on).

| sample | matches | surface-switch matches | price | won | gap [95% CI] | one-sided p |
|---|---|---|---|---|---|---|
| ATP, Kalshi (discovery) | 4,538 | 310 | 52.8% | 47.7% | −5.0 [−10.2, +0.1] | 0.027 |
| WTA, Kalshi | 3,729 | 197 | 64.3% | 65.5% | +1.2 [−4.7, +7.1] | 0.65 |
| Challenger, Polymarket | 5,524 | 282 | 49.3% | 52.1% | +2.8 [−2.2, +7.8] | 0.87 |
| **WTA + Challenger (primary)** | 9,253 | 479 | 55.5% | 57.6% | **+2.1 [−1.7, +6.1]** | **0.86** |

Cluster bootstrap: pooled +2.1 [−1.8, +6.1]; LR coefficient +0.10, p = 0.35
(`results/confirm_surface_log.txt`). **The lead does not replicate.** Players coming off a different
surface won at least as often as priced, and the pooled CI excludes the ATP gap of −5 points.

## Caveats

* The match end is Kalshi's close time and the start is M3's T + 15 min (settlement − TML duration).
  Recovery from Kalshi is available only when the previous match was also a Kalshi market
  (qualifying, Challenger and Davis Cup matches fall back to TML days × 24).
* Travel and time-zone shifts need both venues in the hand-built table (ATP events only), so they
  are known for 26% of player-sides.
* Court speed is an ace-rate proxy; ball brand and official court-pace ratings were not collected.
* Each LR test assumes independent events; matches on the same day share conditions, so the p-values
  are, if anything, too small. That strengthens the null result.
