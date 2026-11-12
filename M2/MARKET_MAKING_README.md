# Milestone II market-making results

Each forecasting model acts as the market maker (MM) for a binary contract "player 1 wins the
match" ($1 / $0), using its predictions on the cleaned data (`results/historical/`, `results/paris/`).

```bash
cd M2
../.venv/bin/python -m pytest -q tests
# 2025–26 backtest (spreads tuned on 2024)             -> results/mm_historical/
../.venv/bin/python scripts/run_milestone2.py --preds results/historical --out results/mm_historical
# Paris 2026 (spreads tuned on 2025–26)                 -> results/mm_paris/
../.venv/bin/python scripts/run_milestone2.py --preds results/paris --val-preds results/historical --out results/mm_paris
../.venv/bin/python synthetic/run_validation.py        # -> synthetic/results/
```

## What is done

**Test sets.**

| | Paris 2026 | 2025–26 backtest |
|---|---|---|
| Matches / points | 45 / 6,691 | 437 / 68,765 (2025-01-01 → 2026-03-29, tour-level hard court) |
| Spreads tuned on | 2025–26 predictions (437 matches) | 2024 (390 matches), same model code |
| Seeds | 20 order-flow seeds, identical across models | same |

**Models.** constant (0.5); elo (pre-match, held); point_share (Elo + points won so far);
logistic (score, server, Elo); domain = the domain-specific model (Markov model, Bayesian in-play
serve updates); domain-specific model's pre-match price held all match.

**Quotes**, before every point (`pt = 0` = pre-match window):

```
reservation  r   = p − 0.001 · inventory
half-spread  h   = base + jump_mult · E|Δp next point|     (base, jump_mult tuned per model)
bid / ask        = floor(r − h) / ceil(r + h), 1¢ grid, within [1¢, 99¢]
size             = 10 per side, limited so |inventory| ≤ 100
```

`E|Δp|` = EWMA of the model's own recent price moves. Tuning grid: base ∈ {1, 2, 4, 6, 8}¢ ×
jump_mult ∈ {0, 0.5, 1, 2}; the combination with the highest validation mean PnL is kept.

**Order flow** (pre-match window gets 30× the per-point rate):

| trader | arrivals | size | fills |
|---|---|---|---|
| noise | Poisson 2/point, buy/sell 50/50 | geometric, mean 4 | with prob. exp(−h / 0.03), up to quoted size |
| informed | Poisson 0.03/point | 5 | always, on the side that wins at settlement |
| courtsider | 20% of points | 5 | if the post-point reference price is > 1¢ through the stale quote |

Reference price = average of point_share, logistic, domain (same for every MM). Inventory carries
across points and settles at $1/$0.

## Results: Paris 2026 ($ per match, seed-averaged)

| model | spread policy | mean PnL | Sharpe | CVaR 5% | worst match | pre-match PnL | in-play PnL |
|---|---|---|---|---|---|---|---|
| constant | 2¢ + 2·jump | −7.03 | −0.31 | 34.2 | −35.3 | 0.72 | −7.76 |
| elo | 2¢ + 2·jump | −2.04 | −0.10 | 42.1 | −49.3 | 0.69 | −2.72 |
| point_share | 4¢ | 3.72 | 0.16 | 48.0 | −59.0 | 0.79 | 2.93 |
| logistic | 4¢ | 6.21 | 0.36 | 27.2 | −33.9 | 0.78 | 5.42 |
| domain | 4¢ | 5.43 | 0.28 | 34.5 | −42.6 | 0.79 | 4.64 |
| domain, pre-match held | 2¢ + 2·jump | −2.82 | −0.12 | 48.7 | −55.3 | 0.68 | −3.51 |

| model | noise fill rate | mean trade size | volume noise / informed / courtsider | max \|inv\| | \|inv\| at settlement | time at limit |
|---|---|---|---|---|---|---|
| constant | 33.8% | 3.8 | 436 / 20 / 69 | 73.8 | 58.2 | 2.0% |
| elo | 34.3% | 3.8 | 444 / 21 / 65 | 67.9 | 50.1 | 0.9% |
| point_share | 21.1% | 3.9 | 275 / 21 / 50 | 55.6 | 39.9 | 0.8% |
| logistic | 21.5% | 3.8 | 279 / 21 / 44 | 52.9 | 36.8 | 0.6% |
| domain | 22.5% | 3.8 | 291 / 21 / 46 | 55.6 | 37.3 | 0.7% |
| domain, pre-match held | 34.2% | 3.8 | 443 / 21 / 66 | 69.1 | 52.3 | 1.3% |

PnL by counterparty (settlement PnL; one-point markout vs. reference price):

| model | informed | courtsider | noise | informed markout | courtsider markout | noise markout |
|---|---|---|---|---|---|---|
| constant | −9.15 | −13.44 | 15.56 | −1.83 | −14.65 | 14.08 |
| elo | −8.08 | −8.38 | 14.43 | −0.58 | −10.17 | 13.29 |
| point_share | −6.34 | −2.52 | 12.58 | 1.09 | −3.94 | 11.91 |
| logistic | −6.40 | −0.11 | 12.72 | 1.06 | −2.48 | 11.68 |
| domain | −6.50 | −0.69 | 12.63 | 0.93 | −2.87 | 11.46 |
| domain, pre-match held | −8.52 | −9.64 | 15.33 | −1.05 | −11.63 | 13.85 |

Domain − other, paired by match (95% bootstrap CI):

| vs | mean diff | 95% CI | matches domain better | seeds domain better |
|---|---|---|---|---|
| constant | +12.46 | [6.66, 17.77] | 71% | 20/20 |
| elo | +7.47 | [0.41, 14.18] | 67% | 20/20 |
| point_share | +1.72 | [−7.46, 11.14] | 44% | 19/20 |
| logistic | −0.78 | [−7.48, 5.61] | 60% | 3/20 |
| domain, pre-match held | +8.25 | [3.23, 12.87] | 76% | 20/20 |

By subgroup, domain − baseline (mean diff, 95% CI):

| subgroup | n | vs elo | vs logistic |
|---|---|---|---|
| all | 45 | +7.47 [0.41, 14.18] | −0.78 [−7.48, 5.61] |
| QF–F | 7 | −7.49 [−22.97, 5.74] | −10.21 [−29.21, 7.83] |
| earlier rounds | 38 | +10.22 [2.33, 17.81] | +0.96 [−5.80, 7.71] |
| close (< 65%) | 20 | +15.35 [6.32, 24.60] | +4.37 [−2.74, 12.31] |
| 65–80% favourite | 19 | +3.61 [−8.32, 15.08] | −2.41 [−13.54, 8.73] |
| heavy favourite (> 80%) | 6 | −6.59 [−20.35, 3.25] | −12.76 [−36.54, 4.90] |

Sensitivity (mean PnL, 5 seeds):

| scenario | constant | elo | point_share | logistic | domain | domain held |
|---|---|---|---|---|---|---|
| baseline | −6.81 | −2.29 | 3.67 | 5.36 | 4.65 | −3.45 |
| no informed | −1.66 | 2.58 | 7.75 | 9.49 | 8.79 | 1.20 |
| 3× informed | −17.75 | −11.77 | −4.01 | −0.73 | −1.95 | −13.01 |
| no courtsiders | 3.90 | 5.29 | 5.66 | 5.80 | 5.57 | 4.97 |
| 2.5× courtsiders | −14.55 | −9.07 | 1.79 | 5.75 | 5.88 | −9.22 |
| courtsiders use MM's own price | 3.47 | 4.92 | 7.45 | 8.11 | 6.86 | 4.58 |
| reference excludes domain | −6.96 | −1.58 | 3.86 | 5.75 | 5.07 | −3.15 |
| noise elasticity 1.5¢ | −17.90 | −11.97 | −5.40 | −3.80 | −4.01 | −13.45 |
| pre-match 5× | −7.62 | −2.67 | 1.79 | 4.45 | 4.20 | −3.71 |
| pre-match 1× | −8.71 | −3.86 | 3.10 | 5.58 | 4.58 | −5.36 |

Spread tuning for Paris (2025–26 validation, domain, mean PnL):

| base \ jump_mult | 0 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| 1¢ | 3.66 | 6.71 | 7.18 | 5.85 |
| 2¢ | 6.82 | 7.45 | 6.98 | 5.11 |
| 4¢ | **7.94** | 6.80 | 5.57 | 3.31 |
| 6¢ | 6.15 | 4.76 | 3.63 | 1.66 |
| 8¢ | 3.76 | 2.79 | 1.86 | 0.48 |

## Results: 2025–26 backtest ($ per match, seed-averaged)

| model | spread policy | mean PnL | Sharpe | CVaR 5% | worst match | pre-match PnL | in-play PnL |
|---|---|---|---|---|---|---|---|
| constant | 2¢ + 2·jump | −9.77 | −0.43 | 34.8 | −37.3 | 0.70 | −10.47 |
| elo | 2¢ + 2·jump | −2.69 | −0.12 | 53.5 | −70.4 | 0.75 | −3.44 |
| point_share | 2¢ + 0.5·jump | 2.98 | 0.14 | 52.6 | −70.2 | 0.68 | 2.30 |
| logistic | 4¢ | 7.76 | 0.46 | 29.5 | −50.0 | 0.82 | 6.94 |
| domain | 4¢ | 7.99 | 0.46 | 33.1 | −51.4 | 0.82 | 7.18 |
| domain, pre-match held | 2¢ + 2·jump | −3.52 | −0.16 | 53.8 | −68.7 | 0.74 | −4.26 |

| model | noise fill rate | mean trade size | volume noise / informed / courtsider | max \|inv\| | \|inv\| at settlement | time at limit |
|---|---|---|---|---|---|---|
| constant | 34.1% | 3.8 | 461 / 22 / 72 | 77.6 | 62.9 | 2.9% |
| elo | 35.1% | 3.8 | 477 / 22 / 64 | 71.2 | 53.7 | 1.5% |
| point_share | 28.6% | 3.8 | 388 / 22 / 49 | 58.9 | 40.5 | 0.9% |
| logistic | 23.7% | 3.8 | 323 / 22 / 40 | 54.3 | 35.8 | 0.4% |
| domain | 24.6% | 3.8 | 335 / 22 / 42 | 54.6 | 35.6 | 0.6% |
| domain, pre-match held | 35.1% | 3.8 | 477 / 22 / 65 | 71.7 | 54.7 | 1.7% |

PnL by counterparty (settlement PnL; one-point markout vs. reference price):

| model | informed | courtsider | noise | informed markout | courtsider markout | noise markout |
|---|---|---|---|---|---|---|
| constant | −9.69 | −17.27 | 17.20 | −3.01 | −17.19 | 15.99 |
| elo | −7.64 | −10.54 | 15.48 | −0.85 | −9.52 | 14.17 |
| point_share | −5.89 | −4.50 | 13.38 | 0.71 | −3.49 | 12.48 |
| logistic | −5.77 | 1.15 | 12.39 | 1.01 | −2.06 | 12.15 |
| domain | −5.58 | 1.19 | 12.39 | 1.18 | −2.65 | 12.10 |
| domain, pre-match held | −7.75 | −11.63 | 15.86 | −0.99 | −9.81 | 14.36 |

Domain − other, paired by match (95% bootstrap CI):

| vs | mean diff | 95% CI | matches domain better | seeds domain better |
|---|---|---|---|---|
| constant | +17.76 | [15.86, 19.50] | 84% | 20/20 |
| elo | +10.68 | [8.23, 13.15] | 70% | 20/20 |
| point_share | +5.01 | [2.34, 7.65] | 56% | 20/20 |
| logistic | +0.23 | [−1.64, 2.15] | 56% | 16/20 |
| domain, pre-match held | +11.51 | [9.81, 13.26] | 82% | 20/20 |

By subgroup, domain − baseline (mean diff, 95% CI):

| subgroup | n | vs elo | vs logistic |
|---|---|---|---|
| all | 437 | +10.68 [8.23, 13.15] | +0.23 [−1.64, 2.15] |
| Grand Slam | 91 | +12.01 [6.74, 17.46] | +1.80 [−2.38, 5.96] |
| Masters / Finals | 131 | +9.55 [4.64, 14.26] | −0.84 [−3.87, 2.11] |
| ATP 250/500 + team | 215 | +10.81 [7.53, 14.07] | +0.21 [−2.67, 2.98] |
| indoor | 101 | +9.04 [4.28, 13.96] | −1.16 [−4.97, 2.68] |
| outdoor | 336 | +11.18 [8.29, 14.01] | +0.65 [−1.44, 2.73] |
| QF–F | 139 | +10.47 [6.30, 14.65] | +1.32 [−1.63, 4.28] |
| earlier rounds / RR | 298 | +10.78 [7.81, 13.77] | −0.28 [−2.49, 2.06] |
| close (< 65%) | 153 | +11.32 [6.54, 15.91] | +0.08 [−3.12, 3.28] |
| 65–80% favourite | 152 | +13.19 [9.20, 17.08] | −2.19 [−5.59, 1.13] |
| heavy favourite (> 80%) | 132 | +7.06 [3.31, 10.83] | +3.19 [0.46, 5.94] |
| 2025-H1 | 185 | +11.10 [7.54, 14.80] | −0.10 [−2.68, 2.43] |
| 2025-H2 | 123 | +9.92 [5.18, 14.50] | +1.43 [−2.43, 5.39] |
| 2026-H1 | 129 | +10.82 [6.20, 15.52] | −0.45 [−3.82, 2.81] |
| Paris Masters 2025 | 8 | +12.09 [0.80, 25.40] | +2.31 [−3.98, 10.09] |

Sensitivity (mean PnL, 5 seeds):

| scenario | constant | elo | point_share | logistic | domain | domain held |
|---|---|---|---|---|---|---|
| baseline | −9.78 | −2.59 | 2.67 | 7.76 | 7.99 | −3.41 |
| no informed | −3.91 | 1.70 | 6.13 | 11.13 | 11.48 | 0.89 |
| 3× informed | −18.62 | −9.74 | −2.90 | 1.55 | 1.70 | −10.28 |
| no courtsiders | 3.84 | 5.93 | 6.39 | 6.58 | 6.66 | 5.75 |
| 2.5× courtsiders | −16.38 | −7.90 | 1.04 | 8.41 | 10.36 | −8.72 |
| courtsiders use MM's own price | 3.44 | 5.63 | 9.08 | 9.38 | 8.33 | 5.44 |
| reference excludes domain | −9.14 | −2.09 | 3.75 | 9.24 | 8.01 | −2.67 |
| noise elasticity 1.5¢ | −20.14 | −12.12 | −5.85 | −1.23 | −0.81 | −13.01 |
| pre-match 5× | −11.01 | −3.91 | 2.33 | 6.91 | 7.23 | −4.63 |
| pre-match 1× | −11.32 | −4.18 | 2.27 | 6.82 | 7.08 | −4.86 |

Spread tuning for the backtest (2024 validation, domain, mean PnL):

| base \ jump_mult | 0 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| 1¢ | 4.66 | 7.85 | 8.56 | 6.96 |
| 2¢ | 7.77 | 8.75 | 8.37 | 6.07 |
| 4¢ | **8.83** | 8.07 | 6.64 | 4.10 |
| 6¢ | 7.35 | 5.86 | 4.49 | 2.24 |
| 8¢ | 5.01 | 3.60 | 2.54 | 0.86 |

All models: `results/mm_*/mm_policy_tuning.csv`.

## Synthetic validation of the simulator

**What is done.** 2,000 synthetic best-of-3 matches (315,551 points) with true serve probabilities
resampled from the domain-specific model's pre-match estimates; the true price before each point is exact.
Forecasters of known quality: truth, serve probabilities + N(0, σ) noise, truth lagged 1–2
points, truth pre-match held, noisy pre-match held, 0.5. Same simulator and market, flat 4¢
half-spread, 5 seeds. Courtsider reference: truth, consensus (σ = 0.02, σ = 0.05, lag 1), or the MM's own price.

| forecaster | mean \|error\| | live log loss | PnL (truth ref) | PnL (consensus ref) | PnL (own ref) |
|---|---|---|---|---|---|
| truth | 0.000 | 0.453 | 8.00 | 8.66 | 8.00 |
| lag 1 | 0.021 | 0.457 | 6.71 | 7.60 | 8.03 |
| lag 2 | 0.024 | 0.460 | 6.41 | 7.14 | 8.03 |
| σ = 0.01 | 0.030 | 0.458 | 7.56 | 7.96 | 7.97 |
| σ = 0.02 | 0.058 | 0.469 | 6.31 | 7.22 | 7.93 |
| σ = 0.03 | 0.086 | 0.494 | 4.35 | 4.83 | 7.65 |
| σ = 0.05 | 0.135 | 0.559 | 1.34 | 1.63 | 7.40 |
| pre-match held | 0.140 | 0.573 | −1.42 | −0.80 | 4.52 |
| noisy pre-match held | 0.168 | 0.602 | −2.35 | −1.99 | 4.47 |
| constant | 0.268 | 0.693 | −8.85 | −8.65 | 2.25 |

| check | result | value |
|---|---|---|
| C1 truth has the highest PnL | pass | truth 8.00 |
| C2 PnL decreases with serve noise | pass | 8.00, 7.56, 6.31, 4.35, 1.34 |
| C3 PnL decreases with lag | pass | 8.00 > 6.71 > 6.41 |
| C4 held prices below every live forecaster | pass | −1.42 vs 1.34 |
| C5 PnL rank vs error rank, truth ref (Spearman ≥ 0.9) | pass | ρ = 0.964 |
| C6 same, consensus ref | pass | ρ = 0.939 |
| C7 truth beats every σ, 95% CI > 0 | **fail** | σ = 0.01: [−0.05, 0.91]; σ = 0.02: [0.92, 2.42] |
| C8 courtsider markout < 0 for every forecaster | pass | max −0.86 |
| C9 truth MM courtsider settlement PnL with / without informed flow | pass | +2.04 / −0.77 |
| C10 held PnL higher under own-price ref than truth ref | pass | 4.52 vs −1.42 |
