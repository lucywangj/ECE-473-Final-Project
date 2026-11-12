# Paris Masters 2026 — domain-specific forecasting model (Milestone 1, Emma)

Initial version of the tennis-specific model that prices men's singles matches at the
2026 Rolex Paris Masters (31 Oct – 8 Nov 2026, Paris La Défense Arena, indoor hard,
best of 3, 7-point tiebreak at 6-6 in every set). It produces a pre-match price and an
**in-play price before every point** from the same model, which is what the
market-making simulation needs.

## How the model works

1. **Point-level serve/return ratings** (`paris_forecast/ratings.py`).
   `logit P(server wins point) = b0 + surface/indoor terms + serve_i − return_j + experience terms`,
   fitted as a weighted, L2-regularised binomial regression on every charted point
   before the forecast date (~1.28M points). Weights decay with age (half-life tuned)
   and down-weight clay/grass relative to the target surface (indoor hard).
   The *experience* terms (log of how often a player is charted) correct for the
   Match Charting Project's bias toward famous players: a rarely charted player is
   usually weaker than the charted average, so they should not be shrunk to it.
2. **Calibration** — one factor `k_gap` scales the gap between the two players' serve
   probabilities. Point-based Markov models are known to be over-confident; `k ≈ 0.65–0.7`
   on validation fixes most of it.
3. **Exact hierarchical Markov chain** (`paris_forecast/markov.py`) — point → game →
   tiebreak → set → match, with closed forms for deuce / tiebreak / advantage-set loops.
   Gives P(A wins) from *any* score state, for any format (Paris BO3, Slam BO5 with 10-pt
   final-set tiebreak, advantage final set). Verified against a brute-force simulator
   (`tests/test_markov.py`).
4. **In-play Bayesian update** (`paris_forecast/model.py`) — each player's serve
   probability gets a Beta prior worth `n0` serve points centred on the pre-match
   estimate and is updated with the serve points observed so far.

## Layout

```
paris_forecast/
  data.py      compatible entry points -> Josh's validated tables
  mcp_pipeline.py  metadata/point/aggregate cleaning, reconciliation and audit
  score_validation.py  deterministic pre-point score replay
  ratings.py   serve/return rating model
  markov.py    exact score-state -> match win probability
  model.py     ParisForecaster: fit(), prematch(), quote(), inplay_path()
evaluation/    baselines + metrics (official comparison)
  schema.py    data contracts; from_paris_tables() converts load_all() output
  baselines.py ConstantBaseline, EloBaseline, PointShareBaseline, LogisticBaseline
  metrics/     forecast.py (Brier, log loss, calibration, bootstrap), market.py (PnL, risk)
scripts/
  backtest_sanity.py  tuning on 2024 + walk-forward test on 2025-26 (monthly refits)
  predict_paris.py    price Paris match-ups once the draw is out
  fetch_tennisabstract.py  charted matches from tennisabstract.com -> cleaned tables
  evaluate_models.py  official comparison vs Lucy's baselines (walk-forward + Paris 2026)
  simulate_market.py  market-making simulation driven by each model's prices
simulation/market_maker.py  quoting rule + Glosten-Milgrom order flow
tests/test_markov.py
results/              outputs of backtest_sanity.py (tuning tables, metrics, predictions)
../data/              MCP clone (git-ignored)
```

## Quick start

```bash
pip install numpy pandas scipy scikit-learn pytest
git clone --depth 1 https://github.com/JeffSackmann/tennis_MatchChartingProject ../data/tennis_MatchChartingProject
python -m pytest -q tests/
python scripts/backtest_sanity.py --mcp ../data/tennis_MatchChartingProject --out results   # ~10 min
python scripts/predict_paris.py "Jannik Sinner" "Alexander Zverev"
python scripts/predict_paris.py --pairs examples_pairs.csv
```

```python
from paris_forecast.data import load_all
from paris_forecast.model import ParisForecaster

matches, points, serve = load_all("../data/tennis_MatchChartingProject")
f = ParisForecaster().fit(serve, asof="2026-10-31")    # defaults = tuned values
f.prematch("Jannik Sinner", "Carlos Alcaraz")            # P(Sinner wins), Paris format
probs = f.inplay_path("Jannik Sinner", "Carlos Alcaraz", match_points_df)  # one price per point
```

## Interface for Josh's pipeline

**Implemented:** see [DATA_PIPELINE_README.md](DATA_PIPELINE_README.md).
`load_all()` now cleans the raw MCP directory or loads `../data/processed`.
It preserves the three-table return contract. `evaluation_eligible` identifies
complete, fully charted paths; Lucy's adapter and this project's sanity backtest
respect it. `serve` excludes outcome-only and penalty points and may use validated
aggregate fallback, with one source per match.

The results below describe the original thin-loader run. They have not been
recomputed with the stricter cleaner; rerun the backtest before reporting updated
performance.

The model only needs these columns, so any cleaned source can be swapped in:

- `serve`: `date, surface, indoor, server, returner, n, won` (one row per match × server)
- in-play `points` (ordered, player 1 = player A): `sets1, sets2, games1, games2, pts1, pts2,
  p1_serving, in_tiebreak, p1_won` — the score **before** the point, points as 0,1,2,3,4
  (0/15/30/40/AD) or raw tiebreak counts.

## Baselines and evaluation metrics (`evaluation/`, Lucy)

Baselines and metrics for comparing against the domain model in Milestones 2–3.

**Data.** `from_paris_tables(matches, points)` converts `load_all()` output to one row per
point (score before the point, `pt` from 0, so `pt = 0` is pre-match). Every model outputs
`match_id, pt, p1_win`; `check_predictions()` validates this.

```python
pts = from_paris_tables(matches, points)
train, test = pts[pts.date < "2025-01-01"], pts[pts.date >= "2025-01-01"]
preds = {name: cls().fit(train).predict(test) for name, cls in BASELINES.items()}
compare_models(preds, test)
```

**Baselines.** None of them know tennis scoring, so beating them shows the structure helps.

| baseline | model |
|---|---|
| constant | always 0.5 |
| elo | pre-match Elo (surface-blended), fixed for the whole match; updated online, no leakage |
| point_share | Elo + β · point diff / √(points played + 20) |
| logistic | logistic regression on set, game and point diffs, server, Elo log-odds |

**Forecast metrics** (`metrics/forecast.py`), each match weighted equally:
Brier (headline), log loss, accuracy, calibration / ECE, pre-match scores, scores by match
phase, and a paired bootstrap CI that resamples whole matches.

**Market-making metrics** (`metrics/market.py`), from simulator quotes and trades:
settlement PnL, mark-to-market, spread and uptime, markouts (adverse selection), and
per-match risk: Sharpe, hit rate, VaR / CVaR (5%), worst match, max drawdown.

## Official evaluation and market simulation (cleaned data + 2026 backfill)

Data: `data/processed` (GitHub MCP, through 2026-05-21) + `data/web2026` (250 matches
charted on tennisabstract.com, 2026-05-22 → 10-31) + `data/paris2026` (13 Paris 2026
matches); see [DATA_PIPELINE_README.md](DATA_PIPELINE_README.md) for the scraper.

```bash
python M1/scripts/fetch_tennisabstract.py --pattern "^2026(052[2-9]|053|0[6-9]|10)" --out data/web2026
python M1/scripts/fetch_tennisabstract.py                                     # -> data/paris2026
python M1/scripts/backtest_sanity.py --mcp data/processed data/web2026 --out M1/results/cleaned_backtest  # ~75 min
python M1/scripts/evaluate_models.py      # -> M1/results/official   (~20 min)
python M1/scripts/simulate_market.py --set paris2026 --seeds 50          # -> M1/results/market
python M1/scripts/simulate_market.py --set walkforward --seeds 5
```

**Retuning** on the cleaned data (2024 validation, unchanged protocol) chose the same
rating config and `k_gap` = 0.7; the in-play prior moved from `n0` = 200 to 100
(`results/cleaned_backtest/chosen_config.json`).

**Models.** Lucy's four baselines; `domain` (this model); `domain_elo`, the step-5
improvement: the pre-match price is `sigmoid(0.8·logit(domain) + 0.2·logit(Elo))`
(weight 0.8 picked on 2024 only), and both serve probabilities are shifted by the same
amount to hit that price (`model.anchor_serve_probs`), so the in-play dynamics are unchanged.
Baselines are fit on all eligible matches before the test period; domain ratings refit monthly.

**Forecasts** (`results/official/`; Brier of the live price, every match weighted equally)

| test set | matches / points | constant | elo | point_share | logistic | domain | domain_elo |
|---|---|---|---|---|---|---|---|
| walk-forward hard, 2025-01 → 2026-10 | 559 / 88,137 | 0.250 | 0.204 | 0.151 | 0.134 | 0.127 | **0.127** |
| ↳ indoor only | 113 / 16,230 | 0.250 | 0.187 | 0.139 | 0.121 | 0.115 | **0.113** |
| Paris Masters 2026 | 13 / 1,951 | 0.250 | 0.194 | 0.193 | **0.166** | 0.180 | 0.180 |

- Walk-forward: the domain model beats **every** baseline with 95% bootstrap CIs (whole
  matches resampled) excluding zero, including logistic: Brier −0.0063 [−0.0116, −0.0008],
  log loss −0.023 [−0.037, −0.009]. The gap grows through the match (phase 4 Brier 0.057
  vs 0.068). `domain_elo` is better again (pre-match Brier 0.197 vs 0.200; overall
  +0.0009 [0.0000, 0.0018] in its favour).
- Indoor: same ordering; vs logistic the CI now includes zero (−0.0062 [−0.0177, +0.0063]).
- Paris 2026: the domain model has the best **pre-match** Brier (0.169 vs 0.194 Elo), but
  logistic is best in-play. With 13 matches no difference is significant (all CIs span 0).

**Market making** (`results/market/`, `simulation/market_maker.py`). Each model drives a
market maker quoting a "player 1 wins" contract before every point: fair price ± half
spread, skewed against inventory (limit 20). Noise traders (prob. 0.5 per point) buy/sell
at random; informed traders (prob. 2/5/10%) know the winner. All models face the **same**
order flow, so PnL differences are paired. Walk-forward, 5 seeds, total PnL in contract
units (`pnl_minus_domain` ± s.e. in the CSV):

| informed / half-spread | domain_elo | domain | logistic | point_share | elo | constant |
|---|---|---|---|---|---|---|
| 2% / 0.02 | **409** | 407 | 368 | 369 | 235 | 85 |
| 5% / 0.04 | **674** | 669 | 591 | 585 | 271 | −127 |
| 10% / 0.04 | **−143** | −150 | −273 | −279 | −815 | −1540 |

The domain models earn the most in all 9 scenarios, beating logistic by 36–140 units
(≥ 5 paired s.e.). On Paris 2026 (50 seeds) the ranking is mixed and differences are
within ~2 s.e. of zero. The informed traders are a stylised, deliberately harsh adversary;
absolute PnL depends on that assumption, the ranking much less.

## Sanity backtest (Milestone 1, original loader; superseded by the section above)

Protocol: hyper-parameters tuned on 2024 hard-court, tour-level charted matches (n=415);
then a walk-forward test on 2025-01-01 → 2026-03-29 hard-court matches (n=463, of which
104 indoor), refitting the ratings at the start of every month on data strictly before it.
Chosen config is in `results/chosen_config.json` (90-day half-life, outdoor hard weight 1.0,
clay 0.2, grass 0.5, `k_gap`=0.7, `n0`=200; player-specific indoor effects did **not**
help on validation and are switched off).

**Pre-match (test)**

| subset | model | n | Brier | log loss | acc. |
|---|---|---|---|---|---|
| all hard | domain model | 463 | 0.197 | 0.574 | 72.1% |
| all hard | domain model, uncalibrated (k=1) | 463 | 0.204 | 0.607 | 72.1% |
| all hard | Elo on charted outcomes (reference) | 463 | 0.200 | 0.584 | 69.1% |
| all hard | coin flip | 463 | 0.250 | 0.693 | — |
| indoor hard | domain model | 104 | 0.187 | 0.559 | 75.0% |
| indoor hard | Elo on charted outcomes (reference) | 104 | 0.189 | 0.550 | 72.1% |
| Paris Masters 2025 | domain model | 10 | 0.195 | 0.615 | 70% |
| Paris Masters 2025 | Elo on charted outcomes (reference) | 10 | 0.227 | 0.658 | 60% |

Paired bootstrap of the per-match log-loss difference (model − Elo): all hard −0.010
[95% CI −0.039, +0.017]; indoor hard +0.010 [−0.047, +0.062] — **neither is significant.**
Pre-match, v1 is roughly at par with a simple Elo. The Elo row is only a reference point;
Lucy's baselines are the official comparison.

**In-play (test, Brier of the live price, by phase of match)**

| phase | updated (n0=200) | static serve probs | pre-match price held |
|---|---|---|---|
| 0–25% | 0.198 | 0.199 | 0.210 |
| 25–50% | 0.172 | 0.177 | 0.210 |
| 50–75% | 0.131 | 0.139 | 0.210 |
| 75–100% | 0.080 | 0.085 | 0.210 |

The Bayesian serve update improves the live price in every phase after the first quarter.
This is the part an outcome-only model (Elo) cannot provide at all.

Calibration (favourite's perspective) is in `results/test_calibration.csv`; the 70–80% bin
is slightly over-confident (pred 0.75 vs 0.69 realised).

## Known limitations / next steps

- **Data lag (partly fixed).** The GitHub MCP ends 2026-05-21; `data/web2026` adds the
  250 matches charted on tennisabstract.com through October. Matches nobody charted are
  still missing; a match-results source (outcomes + serve totals) would fill the rest.
- **Paris 2026 point-by-point (fixed, small).** 13 of the event's matches are charted
  (`data/paris2026`); the final was not as of 2026-11-12. Rerun `fetch_tennisabstract.py`
  before the deadline. 13 matches cannot separate the models statistically.
- **Selection bias.** Only charted matches are trained on and evaluated; these over-sample
  top players and big matches. The experience term partly corrects for this, but qualifiers
  and lower-ranked players are thinly covered (`predict_paris.py` flags unknown names).
- **Name matching.** Names follow MCP spelling (e.g. "Felix Auger Aliassime", "Alex De
  Minaur"); `predict_paris.py --list-players` shows them.
- **v2 ideas.** The Elo blend is done (`domain_elo`); still open: tune on
  2023+2024 rather than one year (validation differences between configs were small);
  add fatigue/previous-round length and indoor-specific effects once more indoor data
  is in.
