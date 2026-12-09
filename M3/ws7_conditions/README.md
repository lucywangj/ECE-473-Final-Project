# WS7: Do heat and schedule-based fatigue carry information Kalshi hasn't priced?

**Short answer: no.** Neither venue heat nor schedule-based fatigue explains Kalshi's pre-match errors,
at T or a day earlier. No feature comes close to Bonferroni significance (every p > 0.23), every market +
feature stack is worse than the market alone, and the player heat response does not even improve Elo on
2024 TML matches. A player's "response to heat" is barely a stable trait in the data (split-half
correlation 0.04). Test (d) was not triggered. This is a null result, consistent with M3, ws1 and ws4.

## Pre-registration (written 2026-12-08, before any feature was computed or any test run)

**Universe.** The M3 / ws1 evaluation set: 4,538 Kalshi ATP events with a valid pre-match book at T
(`ws1_news.link_news.load_events`, which refills the Oct–Nov 2026 quotes). T = settle − TML duration −
15 min, as in M3. The T − 24 h mid uses the ws3 rule (last 1-minute candle at or before T − 24 h with
1¢ ≤ bid < ask ≤ 99¢).

**Weather data.** Open-Meteo, no key. Kalshi events: the Historical Forecast API (stitched short-range
forecasts) at the venue, hourly and daily. TML training matches (heat response): the Archive API
(ERA5 reanalysis), daily. Indoor events (TML `indoor`) and team events (Davis Cup, ATP/United Cup) get no
weather; their heat features are 0.

**Fixed definitions.**
* *Hot*: daily maximum apparent temperature ≥ 30 °C at an outdoor venue on the match date (local).
* *Heat response* of a player before match m: over that player's TML matches from 2016 dated at least
  one day before m (outdoor, non-team), with residual r = (1 if the player won) − (player's pre-match
  Elo probability, `p_elo` from `features_tuned.pkl`):
  `resp = Σ_hot r / (n_hot + 20) − Σ_notHot r / (n_notHot + 20)`.
* Schedule: "previous match" = the player's most recent Kalshi event that settled at or before the
  decision time (T, or T − 24 h for the early horizon) and within 96 h of the estimated start (T + 15 min).
  Local times use the venue time zone.

**Features** (YES player minus NO player; 6 in total):

| # | name | definition |
|---|---|---|
| F1 | `heat_daily` | hot (daily) × (resp_YES − resp_NO) |
| F2 | `heat_start` | 1[hourly apparent temperature at T + 15 min ≥ 30 °C] × (resp_YES − resp_NO); night matches are cooler, so this is the night-aware version |
| F3 | `d_turn` | log(1 + hours from previous settlement to estimated start, capped at 96; 96 if none) |
| F4 | `d_late` | 1[previous match settled at or after 22:00 local] |
| F5 | `d_consec` | consecutive calendar days (local) with a Kalshi match, including today, capped at 5 |
| F6 | `d_prevlen` | TML minutes of the previous match / 60 (0 if none) |

**Tests.** Bonferroni across the 6 features within each specification (α = 0.05 / 6).

* (a) Residual tests, likelihood ratio, one feature at a time:
  1. y ~ logit(mid_T) + f;
  2. y ~ logit(mid_T) + logit(p_ensemble) + f;
  3. y ~ logit(mid_T−24h) + f, with features computed from information available at T − 24 h.
* (b) Rolling stacks (monthly, fit only on earlier months, ≥ 600 training events): y ~ logit(mid) +
  family, for the heat family (F1, F2), the schedule family (F3–F6) and all six, at T and at T − 24 h.
  Reported as Δ log-loss vs the mid at the same horizon, with an event bootstrap 95% CI.
* (c) Heat only, no Kalshi data: on TML 2024 (Kalshi-like levels G, M, 500, 250, F, Q), y ~ logit(p_elo)
  + F1 and y ~ logit(p_M3) + F1 (M3 tuned ensemble refit on 2016-01-01 … 2023-12-24), LR test; plus the
  out-of-sample check: coefficient fit on 2019–2023, Δ log-loss on 2024.
* (d) Only if a feature survives Bonferroni in (a) or its family improves the market in (b): a taker
  backtest at the real bid/ask with fee 0.07·P·(1 − P), threshold chosen on events settled before
  2026-03-01, tested once on later events.

## Data

* **Venues** (`venues.py` → `results/venues.csv`): every tournament in a Kalshi event is hand-coded
  (coordinates and IANA time zone; Canada Masters alternates Toronto/Montreal by year). The other TML
  tournaments (used only for heat response) go through the Open-Meteo geocoder (most populous match),
  with hand fixes for names it got wrong (Como → Comoros, Orléans → Canada) or did not find.
  465 geocoded, 110 hand-coded, 729 team-event names excluded, 2 not found (both indoor Next Gen Finals).
* **Weather** (`fetch_weather.py`, cached in the git-ignored `data/weather/raw/`): Open-Meteo, no key,
  one request per tournament instance, one request every 1.1 s, generic User-Agent. 88 Historical Forecast
  requests for the Kalshi events (hourly + daily) and 2,239 Archive requests for TML outdoor tournaments
  since 2016. No rate limiting; one read timeout, resumed from cache. Python's own certificate store is
  missing (python.org build), so the scripts use `/etc/ssl/cert.pem` as `ws4_bluesky/bsky.py` does.
* **Features** (`features.py`): 98,702 TML matches since 2016, 87,789 outdoor with weather, 24,050 hot.

Coverage of the Kalshi universe (`results/coverage.json`):

| | events |
|---|---|
| all | 4,538 |
| outdoor, with forecast weather | 3,826 |
| hot (daily apparent max ≥ 30 °C) | 1,469 |
| hot at the estimated start | 998 |
| night session (local start ≥ 18:00) | 1,174 |
| a previous Kalshi match within 96 h, at T / at T − 24 h | 2,972 / 2,637 |
| late previous finish differs between the players | 411 |
| valid mid at T − 24 h | 2,364 |

## Results

**(a) Residual tests** (`results/residual_tests.csv`; Bonferroni α = 0.0083; coefficient per SD of the feature):

| feature | y ~ mid_T + f | y ~ mid_T + model + f | y ~ mid_T−24h + f (n = 2,364) |
|---|---|---|---|
| F1 heat_daily | +0.013, p = 0.69 | +0.014, p = 0.67 | +0.038, p = 0.41 |
| F2 heat_start | +0.018, p = 0.58 | +0.019, p = 0.56 | +0.048, p = 0.30 |
| F3 d_turn | −0.005, p = 0.89 | −0.008, p = 0.81 | −0.001, p = 0.99 |
| F4 d_late | −0.034, p = 0.31 | −0.034, p = 0.31 | +0.009, p = 0.85 |
| F5 d_consec | −0.026, p = 0.43 | −0.025, p = 0.44 | −0.039, p = 0.37 |
| F6 d_prevlen | +0.036, p = 0.28 | +0.040, p = 0.23 | +0.026, p = 0.59 |

0 of 18 tests pass Bonferroni; none would pass even at an uncorrected 0.05. The fatigue features also
have no consistent sign: a longer previous match goes with slightly *better* results than the mid implies,
as ws1 found for its fatigue signal.

**(b) Rolling stacks** (`results/stacks.csv`; Δ log-loss vs the mid at the same horizon; positive = worse):

| horizon | heat | schedule | all six |
|---|---|---|---|
| T (n = 3,892) | +0.0011 [+0.0001, +0.0021] | +0.0016 [−0.0003, +0.0034] | +0.0018 [−0.0001, +0.0038] |
| T − 24 h (n = 1,638) | +0.0051 [+0.0015, +0.0093] | +0.0042 [+0.0011, +0.0074] | +0.0073 [+0.0030, +0.0117] |

Every stack is worse than the market. Four are significantly worse: the walk-forward fit learns noise,
most of all on the smaller T − 24 h sample.

**(c) Heat on TML 2024, no Kalshi data** (`results/tml2024_heat.csv`; 4,189 matches at Kalshi-like levels,
973 hot): y ~ logit(p_elo) + F1, p = 0.92; y ~ logit(p_M3) + F1, p = 0.97. Out of sample (fit on
2019–2023, scored on 2024, vs recalibrated Elo): Δ = +0.0001 [−0.0002, +0.0003].

**(d) Taker backtest:** not run. Nothing survived (a), and no family improved the market in (b).

**Exploratory, not pre-registered: is heat response a trait?** Each player's heat response computed
separately on 2016–2020 and 2021–2026 (same shrinkage). Split-half correlation 0.04 for players with
≥ 5 hot matches in both halves (342 players), 0.14 for ≥ 20 (168), 0.21 for ≥ 40 (74). Over all
outdoor matches, the Elo residual is 0.000 in hot and in non-hot conditions. Heat may matter for a
handful of heavily sampled players, but as a per-player feature it is mostly noise. That explains (c).

## Caveats

* **Weather timing.** The Historical Forecast API stitches the first hours of successive forecast runs,
  so it is close to what was known on the day. At the T − 24 h horizon a real 24-hour-ahead forecast
  would be slightly less accurate. This can only have helped the features, and they are null anyway.
* **Schedule from Kalshi only.** "Previous match" means the previous Kalshi-listed match, and its end is
  the Kalshi settlement time (settlement can lag the last point by a few minutes). Matches not listed
  on Kalshi (some qualifying and Challenger rounds) are missed.
* **F4, clarified while implementing:** "settled at or after 22:00 local" counts a finish after midnight
  (local hour < 04:00) as late too, which is what the definition intends.
* **Heat response.** Estimated against Elo, from TML estimated match dates (TML has no exact dates) and
  daily venue weather. Geocoded Challenger venues can be wrong in a few cases, which only adds noise.
* **Power.** With ~1,000–1,500 hot events, an effect of a few hundredths of a logit per SD would show.
  We cannot rule out much smaller effects, but they would be too small to trade after fees.

## Conclusion

Heat and schedule fatigue, the "domain knowledge" features the revised plan promised (response to heat,
response to consecutive matches), carry no information beyond Kalshi's price, before or a day ahead of
the match. The market (and our own M3 workload features, which already include rest and recent
minutes) handles schedule effects, and per-player heat response is not a stable enough trait to
estimate from public results.

## Reproduce (from the repo root)

```
.venv/bin/python M3/ws7_conditions/venues.py          # ~10 min the first time (geocoder, cached)
.venv/bin/python M3/ws7_conditions/fetch_weather.py   # ~45 min the first time (cached)
.venv/bin/python M3/ws7_conditions/features.py        # ~30 s
.venv/bin/python M3/ws7_conditions/evaluate.py        # ~10 s
```
