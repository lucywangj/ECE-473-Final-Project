# WS18: do bookmakers price Slam weather? (all four Slams, 2003–2026)

**Question.** ws15 found no weather effect at the 2026 Australian Open, but it had only ~16 match
days. Here the same test runs on every ATP men's main-draw match at the four Slams from 2003 to 2026,
using bookmaker odds: **11,443 matches over 1,201 match days in 95 editions**, about 75× ws15's days.
Tests were fixed in [PROTOCOL.md](PROTOCOL.md) before any were run.

**Short answer: no.** None of the four pre-registered weather variables (heat, wind, gusts,
humidity) changes how well the price predicts the winner after Bonferroni correction. Adding weather
doesn't improve held-out log-loss (best +0.0001 per match, CI includes 0), and no betting rule built
on it has an ROI above zero. The CIs are about 5× narrower than ws15's, so this is a real null:
any effect larger than roughly ±0.08 on the price slope (about 7 % of it) is ruled out.

## Data

| item | |
|---|---|
| odds | Kaggle "ATP Tennis 2000–2025 Daily Pull" (`data/odds/raw/kaggle_atp_tennis.csv`, git-ignored; compiled from tennis-data.co.uk). One pair of decimal odds per match; the margin (median 5–7 %) points to Bet365. Price = proportional de-vig. |
| dates | Per-match dates exist from **2003** (2000–2002 rows carry only the tournament start date). Check: Wimbledon has play on the middle Sunday only in 2004 and 2016 (rain) and from 2022 (scheduled), as in reality. |
| weather | Open-Meteo archive (observed/reanalysis), hourly at each venue, summarised per match day over 11:00–20:00 local (`fetch_weather.py` → `data/weather/slams_daily.csv`). Max apparent temperature ranges 9–43 °C; 53 days reach ≥ 35 °C (35 AO, 17 US Open, 1 Wimbledon). |

No match times or courts are in the data, so every match on a day gets that day's day-session weather.
Historical day-ahead forecasts don't exist, so the weather is observed. ws15 showed the forecast
matches observed heat at r = 0.98, so this matters little for heat and somewhat more for wind.

## Test

`y ~ Σ_venue b_v·logit(p) + d·z·logit(p)`, no intercept, z = standardized weather. d < 0 means
outcomes are more random than priced when z is high. CIs: cluster bootstrap over match days
(B = 2,000). Out of sample: leave one edition out, vs the price recalibrated the same way. Betting:
back the side with `q × odds − 1 > θ` at the quoted odds.

## Results

**Primary (α = 0.05/4 = 0.0125)**

| variable (day session) | d [95% CI] | p | held-out log-loss gain / match |
|---|---|---|---|
| max apparent temperature | −0.049 [−0.106, +0.010] | 0.10 | +0.00004 [−0.0003, +0.0004] |
| mean wind speed | +0.006 [−0.040, +0.054] | 0.81 | −0.00009 [−0.0001, −0.0000] |
| max gust | +0.004 [−0.047, +0.057] | 0.89 | −0.00009 [−0.0001, −0.0001] |
| mean humidity | +0.049 [+0.003, +0.099] | 0.046 (wrong sign) | +0.00009 [−0.0003, +0.0005] |

Heat has the expected sign but isn't significant. Humidity's nominal p = 0.046 has the *opposite*
sign to the one pre-registered (humid days are slightly *less* random than priced) and doesn't survive
correction. All four together: −0.0001 per match [−0.0006, +0.0003].

**Betting** (held-out editions, 1-unit stakes): every weather rule's ROI CI includes zero, e.g.
heat at θ = 0: +0.2 % [−1.8, +2.1] on 2,022 bets; all four at θ = 0.02: +0.7 % [−3.9, +5.3] on 450
bets. At θ = 0.05 there are almost no bets: weather never moves the price by that much.

**Exploratory (uncorrected)**
* **Wimbledon heat** is the one lead: d = −0.126 [−0.204, −0.025], p = 0.005, i.e. hot days at
  Wimbledon are more random than priced. It is one of 16 venue × variable tests (corrected α ≈ 0.003),
  so it doesn't pass, and Wimbledon has just one day ≥ 35 °C. AO, French Open and US Open heat are all
  ≈ 0. It could be re-tested on Kalshi and Polymarket for Wimbledon 2025–2026, but that is only ~25 days.
* Extreme heat (≥ 35 °C, 53 days): d = −0.05 [−0.28, +0.27]. Heat × round, heat × roof era,
  rain and period splits: all CIs include 0, with no trend over time.
* Terciles: favourites beat their price in every weather tercile by about the same amount
  (+2 to +4 pts): cool +3.2, mild +2.6, hot +2.2 pts.

**A side note that isn't weather.** Favourites win 76.4 % against a de-vigged price of 73.7 %
(venue slopes 1.12–1.28). This is the known favourite–longshot bias in bookmaker odds, which
proportional de-vigging doesn't remove. The recalibrated price alone bets at +4.5 % [−3.6, +12.1]
(θ = 0.02, 155 bets), which isn't significant. Kalshi has no such bias (slope 0.99, ws16).

## Why it's null, and what it doesn't rule out

* **Roofs and night sessions** dilute any effect. Hot days at the AO and US Open move the top
  matches under the roof and into the evening, and those are assigned the day's heat anyway.
* **One bookmaker, probably not the closing price.** This tests Bet365-style odds, not Kalshi. But
  if even a single bookmaker doesn't miss weather over 24 years, it is unlikely Kalshi does.
* **Heat is the most public variable there is.** Any trader can see a heat warning, and the
  market seems to price it.

## Reproduce

```bash
python M3/ws18_slam_weather/fetch_weather.py   # Open-Meteo, ~1 min, cached
python M3/ws18_slam_weather/analyze.py         # ~4 min -> results/
```
