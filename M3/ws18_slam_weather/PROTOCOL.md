# WS18 protocol: do bookmakers price Slam weather? (fixed 2026-12-09, before any test was run)

**Question.** ws15 found no weather effect at the 2026 Australian Open, but it had only ~16 match
days. Does the pre-match price under-react to heat, wind or humidity at the four Slams over
2003–2026?

**Data.**
* Odds: Kaggle "ATP Tennis 2000–2025 Daily Pull" (`data/odds/raw/kaggle_atp_tennis.csv`, compiled
  from tennis-data.co.uk). One pair of decimal odds per match, margin ≈ 5–7 % (consistent with
  Bet365). Per-match dates exist from 2003 (earlier years carry only the tournament start date) and
  were checked against Wimbledon's schedule (no middle-Sunday play except 2004, 2016 and from 2022).
* Sample: ATP men's main draw, `Series == "Grand Slam"`, 2003–2026, both odds > 1. Price
  p = proportional de-vig, `p1 = (1/o1) / (1/o1 + 1/o2)`. Retirements count as played (the data
  does not mark them; heat-related retirements are part of the effect we look for).
* Weather: Open-Meteo archive (observed/reanalysis), hourly at each venue:
  Melbourne Park (−37.8215, 144.9784), Roland Garros (48.8469, 2.2530), Wimbledon (51.4337, −0.2140),
  Flushing Meadows (40.7500, −73.8458). Per match **day**, over the day session 11:00–20:00 local.
  Historical day-ahead forecasts are not available, so this is observed weather. In 2026 at the AO the
  day-ahead forecast and observed heat correlated at r = 0.98 (ws15), wind at about 0.88.
* No match times or courts are in the data, so weather is the day-session value for every match
  that day.

## Primary tests (4, Bonferroni α = 0.05 / 4 = 0.0125)

Logistic, no intercept (symmetric in the two players):
`y ~ Σ_venue b_v·[venue]·logit(p) + d·z·logit(p)`, `z` = the weather variable, standardized over the
whole sample. d < 0 means outcomes are more random than priced when z is high (the price should be
pulled toward 50/50). CIs and p-values: cluster bootstrap over match days (venue × date), B = 2000.

| # | variable (day session) | expected sign |
|---|---|---|
| H | max apparent temperature | d < 0 |
| W | mean wind speed (10 m) | d < 0 |
| G | max wind gust (10 m) | d < 0 |
| R | mean relative humidity | d < 0 |

## Out-of-sample and betting check (reported for every primary variable and for all four jointly)

Leave one edition (venue × year) out: fit on the other editions, predict the held-out one. Compare
log-loss with the price recalibrated the same way (venue slopes only); bootstrap CI over days.
Betting: on each held-out match, back the side with `q_model × odds − 1 > θ`, θ ∈ {0, 0.02, 0.05},
1 unit stakes at the quoted odds. Report bets, ROI and a day-cluster bootstrap CI. A significant
coefficient with a betting ROI that is not above zero is reported as "mispriced but not beatable
after margin".

## Secondary and exploratory (no correction; labelled as such)

1. Each primary variable by venue.
2. Favourite's win rate minus price by tercile of each primary variable (pooled and by venue).
3. Extreme heat: indicator for max apparent temperature ≥ 35 °C, same model.
4. Heat × round: early rounds (R1–R2, mostly outer courts without roofs) vs later rounds.
5. Heat × era: before vs after the main show-court roofs (AO all years; Wimbledon 2009+;
   US Open 2016+; Roland Garros 2020+).
6. Precipitation (day total > 1 mm): rain delays and roof play.
7. Trend: d by 2003–2010, 2011–2018, 2019–2026.

## Known limits, fixed in advance

* Roofs and night sessions dilute any effect: a match under a roof or at night is assigned the
  day-session weather.
* One bookmaker's price, probably opening or early-closing; a sharper closing price could already
  include weather that this one misses, and vice versa.
* A positive result would be about bookmakers 2003–2026; it would then need re-checking on Kalshi and
  Polymarket 2025–2026 before it could be traded there.
