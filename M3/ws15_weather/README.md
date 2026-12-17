# WS15: does the market price Melbourne weather? (2026 Australian Open)

**Question.** Weather is public and forecast a day ahead, but bookmakers and prediction markets don't
obviously model it. Heat should hurt less fit or older players and raise retirement risk. Wind should
blunt big servers and add randomness. If the market under-reacts, weather would be an edge for a
model. We tested this at the 2026 Australian Open, the Slam with the most extreme heat.

**Short answer: no detectable effect.** On 221 Polymarket men's matches (main draw + qualifying) and
195 Kalshi men's matches, no weather variable changes how well the price predicts the winner:
heat, temperature, wind, gusts, humidity or sunshine, either the day-before forecast or the
observed weather. Every interaction confidence interval includes zero. Adding weather never improves
leave-one-day-out log-loss over the price alone (best: +0.0014 per match, about zero). The player ×
weather interactions are null too: serve advantage × wind, age gap × heat, rating gap × heat.

## Data

| item | |
|---|---|
| weather | Open-Meteo hourly for Melbourne Park, `fetch_weather.py` → `data/weather/melbourne_2026.csv`. **Observed** (archive API) and the **forecast issued ~24 h earlier** (previous-runs API, so known before the match). Forecast vs observed at match time: r = 0.98 heat, 0.87–0.89 wind. Range over the event: daily highs 18–43 °C (Jan 24: 38 °C; Jan 27: 43 °C), mean wind 9–28 km/h. |
| Polymarket | Every AO men's singles moneyline (`fetch_prices.py`), joined to TennisMyLife (main draw + qualifying; 100% winner agreement; juniors drop out). **Polymarket's listed start time is a placeholder at the AO** (every match on a day shows 11:00 local, and one date covers all three first-round days). So the match was located from the price path instead: end = the minute the price locks at the winner, start = end − TML match minutes. Price taken at start − 15 min (≤ 60 min old). Check against Kalshi on 95 shared matches: start differs by a median 21 min (Kalshi's settlement lags). That is irrelevant for hourly weather. |
| Kalshi | The M3 AO matches (mid at T), same start convention as M3. |
| weather per match | mean of hourly values over the match window [start, end]. |

Women's matches (251 Polymarket markets) were dropped: without TennisMyLife there is no match length,
so no reliable start time, and the placeholder start would assign the wrong hour's weather.

## Test

Orientation-free logistic regression `y ~ b·logit(p) + d·z·logit(p)`, with z = standardized weather.
d < 0 means prices should be pulled toward 50/50 when z is high, i.e. the market under-prices extra
randomness. For player interactions the second term is z × (oriented feature gap). CIs: cluster
bootstrap over match days. Out-of-sample: leave one day out, compared with a price recalibrated on
the same days (`analyze.py` → `results/interactions.csv`, `terciles.csv`, `analyze_log.txt`).

## Results

| sample | weather (forecast) | d [95% CI] | out-of-sample gain / match |
|---|---|---|---|
| Polymarket | heat (feels-like) | −0.11 [−0.40, +0.16] | −0.0009 |
| Polymarket | wind | −0.06 [−0.47, +0.37] | −0.0051 |
| Polymarket | gusts | −0.07 [−0.54, +0.46] | −0.0071 |
| Kalshi | heat | −0.05 [−0.44, +0.20] | −0.0028 |
| Kalshi | wind | +0.07 [−0.33, +0.63] | −0.0056 |
| Kalshi | wind × serve gap | −1.6 [−7.1, +5.6] | −0.0024 |
| Kalshi | heat × age gap | +0.00 [−0.05, +0.11] | −0.0108 |

By tercile, favorites beat their price by about the same amount in cool (+8 pts), mild (+7) and hot
(+7, feels-like 25–40 °C) conditions on Polymarket. Wind terciles show the same.

**A false lead, kept as a warning.** Before the timing fix, Polymarket favorites (men + women) did
poorly in the hot tercile (−5 pts vs +8 pts in the cool tercile). The weather was assigned at
11:00 for every match, and almost all of the effect came from one day (Jan 24, 75 markets). With
correct match times and the men's sample it disappears.

**A side note that isn't weather.** At this AO both markets under-priced favorites (price slope
b ≈ 1.4, favorites won ~7 pts more than priced). It doesn't generalize: across all 732 Kalshi Slam
main-draw matches the slope is 0.97 [0.87, 1.12], and Roland Garros 2026 went the other way (0.76).
It is one tournament's luck, not a bias.

## Why the null is expected, and what it doesn't rule out

* **Power.** Weather varies by day and session, so the effective sample is ~16 match days, not 221
  matches. Only effects of several log-loss points could have been detected.
* **Roofs.** Rod Laver, Margaret Court and John Cain arenas have roofs, closed under the AO heat
  policy and for rain. We don't know which court each match was on, so the hottest days include
  indoor matches. This dilutes any heat effect.
* **The forecast is public.** It is about as good as the observed weather (r = 0.98). If heat
  mattered a lot, it would be the easiest thing for the market to price.

## Possible extension

All four Slams on Kalshi (2025–2026, ~730 main-draw matches over ~100 match days) would give about
6× the days. The same scripts work with per-venue coordinates. Wimbledon (grass, wind) and the US
Open (heat, humidity) are the natural tests.

## Reproduce

```bash
python M3/ws15_weather/fetch_weather.py   # Open-Meteo, seconds
python M3/ws15_weather/fetch_prices.py    # Polymarket AO price paths, ~5 min
python M3/ws15_weather/analyze.py         # needs M3/cache/features.pkl, preds.pkl
```
