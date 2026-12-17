# WS16 protocol: domain-knowledge and crowd edges vs Kalshi (fixed 2026-12-08, before any test was run)

**Question (TA feedback).** Market makers already use rankings, Elo, serve/return stats, H2H and
form. Can tennis knowledge or data that others would not think to use explain the errors in
Kalshi's pre-match price?

**Sample.** The M3 evaluation set: 4,538 Kalshi `KXATPMATCH` events with a valid pre-match book at
T (bid ≥ 1¢, ask ≤ 99¢, spread ≤ 10¢, quote ≤ 120 min old). Same T, same one-market-per-event
orientation (YES player = alphabetical ticker, so orientation is random with respect to every feature).

**No look-ahead.** Each feature uses only information public before the match starts: earlier
Kalshi markets that had already closed, earlier TML matches (earlier tournaments or earlier
rounds), and the Kalshi book at or before T.

## Main test (one per feature, fixed in advance)

Logistic `y ~ a + b·logit(mid) + c·x` against the base `y ~ a + b·logit(mid)`, likelihood-ratio
test with 1 df. `x` is either

* **oriented**: `x = f(YES player) − f(NO player)`, standardized; c > 0 means the market
  under-weights f; or
* **shrink**: `x = z · logit(mid)` for an event-level flag z; c < 0 means the market is too
  confident when z = 1 (outcomes are more random than priced).

Significance: **Bonferroni over all 24 tests below** (α = 0.05/24 ≈ 0.0021). Expected signs are
written down now; a significant effect with the wrong sign is reported as such.

| # | family | feature | type | expected sign |
|---|---|---|---|---|
| 1a | recovery | log hours between previous match end (Kalshi close time) and this start, capped at 72 h | oriented | + |
| 1b | recovery | under 24 h of recovery | oriented | − |
| 1c | recovery | previous match ended 22:00–05:00 local and this match starts within 36 h | oriented | − |
| 1d | recovery | fatigue index = previous match minutes / hours of recovery | oriented | − |
| 2a | crowd | favourite–longshot: slope b ≠ 1 in `y ~ a + b·logit(mid)` | calibration | b > 1 |
| 2b | crowd | ATP top-10 player | oriented | − |
| 2c | crowd | attention: mean log volume of the player's earlier Kalshi markets | oriented | − |
| 2d | crowd | American player | oriented | − |
| 2e | crowd | previous Kalshi match surprise (result − pre-match price), within 14 days | oriented | − (overreaction) |
| 2f | crowd | price drift T−24h → T, oriented to YES | oriented | − (overreaction) |
| 3a | schedule | warm-up event in the 10 days before a Slam | shrink | − |
| 3b | schedule | warm-up event × top-20 player | oriented | − |
| 3c | schedule | home event (player's country = tournament country) | oriented | + |
| 3d | schedule | changed region (continent) since the previous match, within 14 days | oriented | − |
| 3e | schedule | time-zone shift (hours) since the previous match, within 14 days | oriented | − |
| 3f | schedule | ranking points to defend (same event last year, log) | oriented | + |
| 3g | schedule | late season (Oct–Nov, excluding the Finals events) | shrink | − |
| 4a | conditions | first match on this surface in 60 days while active in the last 30 days | oriented | − |
| 4b | conditions | first week of a surface swing (gap ≥ 28 days since the last tour event on that surface) | shrink | − |
| 4c | conditions | court speed (last year's ace rate at this event, z) × serve bias (srv − ret) | oriented | + |
| 4d | conditions | court speed change (earlier rounds this year vs last year, z) × serve bias | oriented | + |
| 4e | conditions | court speed (z) | shrink | − |
| 4f | conditions | venue affinity: past win rate at this event minus overall rate, shrunk | oriented | + |
| 1e | recovery (robustness) | 1a with TML day-rest already in the base model (hours beyond days) | oriented | + |

## Out-of-sample check

For each family, and all families together: rolling monthly stack `y ~ logit(mid) + family
features` (L2, C = 1, standardized on the training months, ≥ 600 earlier events), scored on
the next month. Report Δ log-loss vs the market with a bootstrap CI, and a taker backtest at the
real bid/ask with Kalshi's fee, thresholds 0–10¢.

**What counts as an edge:** a Bonferroni-significant feature *and* an out-of-sample stack whose
Δ log-loss CI lies below 0. Anything less is reported as no edge.

**Not tested:** ball brand and year-on-year court-pace ratings (no public machine-readable
source; 4c–4e use an ace-rate proxy), weather (see ws15), Match Charting styles (≈5% coverage).

## Addendum (fixed 2026-12-08, after the ATP results above and before any WTA/Challenger data was examined)

The ATP scan's strongest nominal result was 1c (late finish, p = 0.016, not significant after
Bonferroni). It is now tested **once** on two samples that played no part in finding it:

* **WTA on Kalshi** (`KXWTAMATCH`): end of previous match = Kalshi market close time (as for ATP);
  start = `occurrence_datetime` (scheduled start), checked against the in-play volatility pattern;
  price = Kalshi mid at start − 15 min, same book filter as M3.
* **ATP Challenger on Polymarket** (ws13 sample): start = Polymarket scheduled start; end of
  previous match = the last minute its Polymarket price was strictly inside (0.03, 0.97), checked
  against Kalshi close times on ATP matches listed on both; price = ws13's Polymarket price at D.

**Definition (unchanged from 1c):** a player's previous match ended between 22:00 and 05:00 local
time at the current venue, and the current match starts within 36 h of that end. Previous-match
end must be measured (no fallback). Matches where both or neither player qualifies are not affected.

**Test:** on matches where exactly one player had a late finish, the gap = (late-finish player won)
− (their pre-match price). One-sided H0: mean gap ≥ 0, α = 0.05, bootstrap CI. Primary result is
WTA and Challenger pooled; each sample is also reported separately. The ATP sample (n = 134) is
reported alongside but not pooled into the confirmation test. Secondary: the same LR test as 1c
(`y ~ logit(price) + x`) on the pooled sample.

Venue time zones come from a hand-built table, extended for WTA and Challenger venues and checked
against each venue's earliest daily scheduled start; venues that cannot be placed are dropped.

## Addendum 2 (fixed 2026-12-08, after the late-finish confirmation and before any surface-switch result on WTA/Challenger)

Re-test of **4a (first match on this surface in 60 days while active in the last 30 days)**, the
second nominal ATP lead (p = 0.047), on the same two independent samples, same one-sided test as
addendum 1 (H0: gap ≥ 0 for the surface-switching player; primary = WTA + Challenger pooled; plain and
tournament-week cluster bootstrap; secondary LR test).

* **Challenger:** player histories from TennisMyLife (ATP tour, qualifying and Challenger, all
  matches before this one), exactly as in `build.py`.
* **WTA:** no TML data, so histories are the player's earlier Kalshi WTA markets (close time;
  surface from a hand-built WTA venue table). Matches outside Kalshi (ITF, WTA 125) are invisible,
  so some switches are missed or mislabelled; this biases toward no effect. Events start
  2025-08-17 (60 days after Kalshi's first WTA market). August 2025 markets do not name the event
  in their rules; every WTA event that month was on hard courts, so they are set to hard. Team
  events (Billie Jean King Cup) count as activity with unknown surface.
