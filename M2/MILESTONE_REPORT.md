# Josh — Milestone 2 implementation and results

Recorded run: 12 November 2026. These results use the supplied historical snapshot
and the newly collected 2026 Paris event. They can be reproduced with the commands
in [README.md](README.md).

## Completed work

- Collected numerical point-source snapshots for all **54 played men's singles
  matches** at the 2026 Rolex Paris Masters, and an official inventory of all
  **55 main-draw slots**. Byes are not included in that denominator.
- Published **45 fully validated matches / 6,691 points**. Each sequence has been
  replayed and reconciled against official results and available point totals.
  Seven other played matches are quarantined; two retirements and one walkover
  are separately excluded. Coverage is 45/52 = **86.5% of normally completed
  matches**, or 45/55 = **81.8% of main-draw match slots**.
- Integrated Emma's existing domain forecaster and all four existing baselines
  into one reproducible runner using the same training and evaluation match IDs.
- Completed the historical comparison on **437 matches / 68,765 points**, with
  monthly refits. The indoor-hard subset has **101 matches / 14,553 points**;
  the strict Paris 2025 subset has **8 matches / 937 points**.
- Completed the Paris comparison with a single pre-event fit on **3,218 eligible
  historical matches**. Exported per-point forecasts, metrics, calibration,
  phase scores, exact splits and paired match-level bootstrap intervals.
- Provided Lucy with separate pre-point features, forecasts, point reveals and
  final settlement labels, plus an event iterator and an executable handoff check.
- Passed **59 tests**, including the original 33, source corruption/replay tests,
  same-day Elo timing, future-outcome invariance and simulator event ordering.

## Forecasting results

These are equal-match-weighted **in-play** scores; lower Brier and log loss are
better. The constant baseline always quotes 0.5. All models in a column use
exactly the same matches and point keys.

| Model | Historical Brier | Historical log loss | Paris 2026 Brier | Paris 2026 log loss |
|---|---:|---:|---:|---:|
| domain | 0.1261 | 0.3882 | 0.1688 | 0.5048 |
| constant | 0.2500 | 0.6931 | 0.2500 | 0.6931 |
| elo | 0.1950 | 0.5708 | 0.2140 | 0.6214 |
| point_share | 0.1479 | 0.4508 | 0.1741 | 0.5433 |
| logistic | 0.1287 | 0.4003 | 0.1630 | 0.4962 |

The domain model has slightly lower historical in-play Brier than logistic,
but the paired 95% bootstrap interval for domain minus logistic is
**[-0.00874, +0.00381]**, containing zero. On Paris, logistic has lower Brier;
the domain-minus-logistic interval is **[-0.01557, +0.02799]**, also containing
zero. These runs do not establish that the domain model outperforms the logistic
baseline. Whole-match bootstrap intervals are descriptive uncertainty estimates;
no multiple-comparison adjustment is applied.

Pre-match results differ from in-play results. Historical pre-match Brier is
**0.1963 for domain** versus **0.1950 for Elo**; on Paris it is **0.2344 for domain**
versus **0.2140 for Elo**. The domain model's live score-state advantage should not
be described as superior pre-match forecasting.

Full ECE, accuracy, pre-match scores, phase results, calibration bins and
comparisons with each baseline are in the two results folders. Phase boundaries
use final match length only for retrospective reporting, never as model features.

## Information boundaries and reproducibility

The historical test covers 2025-01-01 to 2026-03-29. Every month uses an exclusive
first-of-month training cutoff and the previous eight years of strict eligible,
tour-level matches on all surfaces. All five models use the same selected match
IDs. Cross-match state is frozen inside the held-out month; in-play models can
use earlier points in the current match. Elo training updates are batched by
calendar date because exact completion times are not available.

The Paris fit is frozen as of 2026-11-02 and never uses Paris outcomes for later
rounds. The M1 tuned hyperparameters remain unchanged. The historical dates were
already examined in the earlier M1 sanity backtest: this is a finalized,
controlled rerun on cleaned data, **not a newly untouched confirmation dataset**.

Each run records code, input and output hashes, software versions, training IDs,
cutoffs and sample counts. The original historical files and M1 results are
unchanged; use M2/results for the current comparison. The existing metric
implementations are reused.

## Paris source problems, retained for review

These matches are collected but excluded from all five models' Paris evaluation:

| Official match ID | Match | Reason |
|---|---|---|
| 2026-paris-MS035 | Adolfo Daniel Vallejo vs Learner Tien | Game ending contradicts recorded point winners at source point 60, set 2, game 3 |
| 2026-paris-MS038 | Andrey Rublev vs Tomas Martin Etcheverry | Game ending contradicts recorded point winners at source point 117, set 2, game 7 |
| 2026-paris-MS052 | Nuno Borges vs Moise Kouame | Official pointsWonTotal mismatch for Moise Kouame: 99 vs 97 |
| 2026-paris-MS060 | Brandon Nakashima vs Matteo Berrettini | Game ending contradicts recorded point winners at source point 64, set 2, game 2 |
| 2026-paris-MS021 | Mattia Bellucci vs Arthur Rinderknech | Official pointsWonTotal mismatch for Arthur Rinderknech: 92 vs 93 |
| 2026-paris-MS027 | Ignacio Buse vs Daniil Medvedev | Game ending contradicts recorded point winners at source point 84, set 2, game 4 |
| 2026-paris-MS010 | Ben Shelton vs Arthur Rinderknech | Game ending contradicts recorded point winners at source point 28, set 1, game 6 |

The two retirements are Rinderknech–Francisco Cerundolo and
Shapovalov–Khachanov. Berrettini–Alcaraz is a walkover. Their official outcomes
remain in the source inventory, but no ordinary $1 match-win settlement policy
has been assumed for them.

An apparent source gap cannot be fixed by making up a plausible sequence.
Even when official point totals reveal how many points are missing, they do not
usually identify their order. A future source can replace a quarantined match
only after the full path passes the same validation. Alternative public sources
were investigated, but their full downloadable point payloads were not accessible
in this run; their search snippets were not treated as a substitute dataset.

## Limitations Emma and Lucy should report

1. **Stale training data.** The supplied history ends on 2026-05-21, 165 days
   before the Paris training cutoff. No June–October 2026 history was added.
   Five evaluated Paris matches have at least one player absent from the fitted
   domain model's active player set; see player_coverage.csv.
2. **Selected coverage.** Historical MCP matches are volunteer-charted and favor
   prominent players. Paris metrics use the 45 paths that pass all checks, not
   the entire tournament; exclusions can affect comparisons.
3. **Retrospective availability.** Historical chart-publication times and point
   observation timestamps are missing. Match-date filtering prevents outcome
   leakage within the chosen protocol but cannot prove that the historical data
   were publicly available at the simulated time.
4. **Ordinal replay only.** Paris point winners are recovered from recorded
   point-difference increments and scores from deterministic replay. There are
   no shot annotations or point timestamps. Scheduled match starts and download
   times must not be used as observed point times.
5. **Simulation assumptions still needed.** Lucy must implement order flow,
   quote policy, inventory/fees and settlement rules. No PnL, Sharpe, spread or
   adverse-selection performance is claimed before that simulation exists.

## Team handoff

**Emma:** use evaluation_points.csv.gz and predictions_*.csv.gz in each results
folder. Review forecast_metrics.csv, calibration.csv, metrics_by_phase.csv and
bootstrap_domain_minus_baseline.csv. Keep this holdout fixed when comparing
additional model variants; tune on a separate validation period.

**Lucy:** use features.csv.gz and forecast_panel.csv.gz for quote decisions;
reveal point_outcomes.csv.gz afterward and settlements.csv only at match end.
The replay_events adapter enforces this order. Record quotes, maker-side trades
and marks in the formats expected by M1/evaluation/metrics/market.py. Use the
same simulated market and random draws across forecasting models.

**Josh:** the collection, cleaning, model integration and historical rerun are
implemented. Seven Paris paths remain unavailable at the required quality level;
they are explicitly inventoried rather than silently filled. M2/README.md gives
copy/merge instructions for the private group repository and all rerun commands.

## Sources

- [Official Rolex Paris Masters draw](https://www.rolexparismasters.com/en/draws/):
  event inventory, identity, scheduled dates, set results, winners and statistics.
- [TennisRace.ai Paris 2026](https://www.tennisrace.ai/tournament/paris-atp-2026):
  recorded numerical point sequences. Precise match URLs and hashes are retained
  in every raw snapshot and collection_manifest.json.
- [Tennis Abstract Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject):
  unchanged historical snapshot, commit 1813a1309b7ed7ebf1c7e884b32bf675d00e4edf.
  Its metadata was rechecked and contained no Paris 2026 records.
