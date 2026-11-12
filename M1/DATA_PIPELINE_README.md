# Josh: historical men's singles data pipeline

This implements both Josh references in the supplied project: the cleaning source
of truth behind `paris_forecast/data.py` and the table interface described in
`FORECASTING_README.md`. Emma owns the forecasting model; Lucy owns the baselines
and metrics. The new code supplies their existing inputs.

## Use the included build

Run these commands **from the project root**, which contains `requirements.txt`:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python M1/scripts/check_data_integration.py
```

The delivered archive includes `data/processed/`, so a new download is unnecessary
to inspect or use this build. Large generated tables are compressed CSVs readable
directly by pandas. `data/` remains git-ignored: commit the code, tests and docs,
not the downloaded/generated dataset.

For an **existing team checkout based on the uploaded version**, the archive also
contains `JOSH_PIPELINE.patch`. Copy that patch to the existing checkout, then use
`git apply --check JOSH_PIPELINE.patch` and `git apply JOSH_PIPELINE.patch`.
The patch contains code, tests and documentation; it excludes generated data and
results. Do not apply it to the delivered archive, which already has the changes.
If Emma or Lucy have edited the same lines since the uploaded snapshot, review
those conflicts instead of overwriting their newer work.

Emma's existing scripts accept the processed directory through their existing flag:

```bash
python M1/scripts/predict_paris.py "Jannik Sinner" "Carlos Alcaraz" --mcp data/processed --config M1/results/chosen_config.json
```

The original hyperparameters and original `M1/results/` files have not been
retuned or regenerated. For a new tuning/backtest run, use a different output folder:

```bash
python M1/scripts/backtest_sanity.py --mcp data/processed --out M1/results/cleaned_backtest
```

## Rebuild from the source repository

```bash
git clone --depth 1 https://github.com/JeffSackmann/tennis_MatchChartingProject data/tennis_MatchChartingProject
python M1/scripts/prepare_data.py --mcp data/tennis_MatchChartingProject --out data/processed --overwrite
```

`--overwrite` is required only when replacing an existing build. To reproduce the
included snapshot after upstream changes, fetch and check out its recorded commit:

```bash
git -C data/tennis_MatchChartingProject fetch --depth 1 origin 1813a1309b7ed7ebf1c7e884b32bf675d00e4edf
git -C data/tennis_MatchChartingProject checkout 1813a1309b7ed7ebf1c7e884b32bf675d00e4edf
```

Then rerun `prepare_data.py`. All paths also work on Windows in PowerShell from
the project root. No new Python dependencies were added to the original project.

## Matches not yet in the repository (Paris Masters 2026)

The GitHub CSVs lag the website by months. `fetch_tennisabstract.py` reads the
charting pages on tennisabstract.com, writes them in the raw MCP layout
(`data/tennisabstract_raw/`), and cleans them with the same pipeline:

```bash
python M1/scripts/fetch_tennisabstract.py                 # all charted Paris 2026 matches -> data/paris2026
python M1/scripts/fetch_tennisabstract.py --pattern "^2026\d{4}-M-Basel-" --out data/basel2026
```

Differences from the CSVs, handled in `paris_forecast/tennisabstract.py`:
the page scores are all server-first; there is no point-winner column, so each
winner is the only outcome that reaches the next pre-point state (the last point
must end the match; an unresolvable gap leaves it blank and the match is rejected);
there are no shot codes, so `Unknown.` points become outcome-only `S`/`R` and other
points are treated as charted. Best-of and final-set rule are not on the page and
default to Paris (`--best-of 3 --final-tb 1`). The page's serve Total table
becomes `charting-m-stats-ServeBasics.csv`, so the usual point/aggregate
reconciliation still runs. Pages are cached in `data/tennisabstract_cache/`.

Checked against the GitHub build: the 2025 Paris final and a 2026 Buenos Aires
match with six `Unknown.` points rebuild with identical points, outcome-only
flags, serve rows and outcomes. The 2026 run (2026-11-12) gave 13 complete,
evaluation-eligible matches (1,951 points); the final was not yet charted.
When these matches reach the GitHub repository, prefer that build.

Backfill of the GitHub gap (2026-05-22 → 10-31, run 2026-11-12):
`--pattern "^2026(052[2-9]|053|0[6-9]|10)" --out data/web2026` gave 250 matches;
243 replay completely (210 evaluation-eligible, 33 contain `Unknown.` points) and 7
have one point whose winner cannot be inferred (most likely retirements, where the
last point does not end the match). Those 7 still train the ratings through the page's
serve totals (`source = aggregates`). `--best-of auto` (default) uses best of 5 with a
10-point final-set tiebreak for Slams and best of 3 otherwise. Combine directories with
`load_all("data/processed", "data/web2026")` or `--mcp data/processed data/web2026`.

## How the outputs connect

| Output | Key and purpose | Consumer |
|---|---|---|
| `matches.csv` | One row per supported match; names, date, surface, rules, outcome and quality flags | Emma and Lucy |
| `points.csv.gz` | Unique `(match_id, pt)`; original 1-based MCP point index; player-oriented score **before** each point; point outcome and provenance | Emma's in-play model, through eligible match selection |
| `serve.csv` | Unique `(match_id, server)`; `date, surface, indoor, tour_level, server, returner, n, won, source` | Emma's serve/return ratings |
| `match_totals.csv` | Unique `(match_id, player)`; validated match-wide Overview and ServeBasics counts | Analysis, reconciliation, and aggregate fallback for training |
| `evaluation_points.csv.gz` | Lucy's exact schema; zero-based `pt`; complete, fully charted matches only | Lucy's baselines and forecast metrics |
| `audit.csv` | Match-specific cleaning decisions, counts and reasons | Quality review |
| `quality_report.json` | Counts, exclusions, raw file hashes, commit and policy | Reproducibility and reporting |

Python usage, **from `M1/`** (or with `M1` on `PYTHONPATH`):

```python
from paris_forecast.data import load_all
from paris_forecast.model import ParisForecaster
from evaluation.schema import from_paris_tables, check_predictions
from evaluation.baselines import BASELINES
from evaluation.metrics.forecast import compare_models

matches, points, serve = load_all("../data/processed")
# The same function also accepts the raw MCP clone and cleans it in memory.

forecaster = ParisForecaster().fit(serve, asof="2025-01-01")
evaluation = from_paris_tables(matches, points)
train = evaluation[evaluation.date < "2025-01-01"]
test = evaluation[evaluation.date >= "2025-01-01"]
preds = {name: cls().fit(train).predict(test) for name, cls in BASELINES.items()}
for prediction in preds.values():
    check_predictions(prediction, test)
scores = compare_models(preds, test)
```

Use `check_data_integration.py` for a small runnable example connecting **all five**
models, including Emma's domain model, to Lucy's prediction keys and metrics.
It uses the latest 200 eligible hard-court matches before 2025-01-01 for training
and the first 12 eligible matches after that date for testing. This is a
compatibility check, not the official comparison or a new claim of model quality.

## Cleaning decisions

1. Read men's metadata, **all** `charting-m-points*.csv` shards, and the `Total`
   rows of `charting-m-stats-Overview.csv` and `charting-m-stats-ServeBasics.csv`.
   Do not sum match totals together with their set/serve subtotals. Try UTF-8,
   then the Latin-1 encoding used by historical exports. Preserve original files.
2. Normalize whitespace, underscores, Unicode composition and surface spelling.
   Keep original match IDs and MCP player identities; do not guess fuzzy player
   aliases or strip accents. Validate dates against the match-ID date, player
   names, singles format, surface and match rules.
3. Collapse identical modeled records. Quarantine the affected match history
   when the same key has conflicting modeled values. Fractional integers,
   invalid server/winner IDs, missing codes and invalid scores are not imputed.
   An unusable official-statistics source is audited independently of point data.
4. Convert server-first `Pts` into player-1/player-2 scores. Normal points use
   `0,1,2,3,4` for `0,15,30,40,AD`; tiebreaks retain raw counts. Replay the whole
   sequence, checking initial state, contiguous point numbers, deuce, server
   alternation, tiebreak service order, set transitions and match termination.
   A bad point invalidates the path; later points are never renumbered to hide it.
5. Classify MCP `S`/`R` as outcome-only (missed/unobserved shot detail), and `P`/`Q`
   as penalties. Their outcomes may advance the score, but these rows are omitted
   from published serve totals. The cleaner reconciles **charted** serve points
   with those totals, rather than treating that denominator difference as an error.
   The charting instructions allow guessed ordering when points were missed;
   consequently the default in-play evaluation excludes the **whole match** if it
   contains any outcome-only or penalty point. These records remain flagged in
   `points.csv.gz`; replay-consistent final outcomes remain available in metadata.
6. Validate nonnegative integral aggregate counts, first-/second-serve arithmetic,
   player pairing, return/serve identities, and agreement between Overview and
   ServeBasics. Preserve source totals; `serve_pts_won = first_won + second_won`.
   MCP's Overview `second_in` counts second-serve opportunities, including double
   faults; it is not interpreted as successful second serves.
7. Use point-derived charted counts for training where possible. If a point
   history is unusable or missing, a valid official pair can supply the two serve
   rows instead. `source` records the choice. Never concatenate both sources as
   extra observations. A completed path that still disagrees with valid totals
   after accounting for special codes is quarantined rather than resolved by guess.
8. Assign `p1_wins` only when score replay reaches a legitimate match-ending point.
   Incomplete histories/retirements have no outcome label. `evaluation_eligible`
   further requires fully charted ordinary points. Lucy's adapter and Emma's
   sanity-backtest selector respect this flag; the adapter also rejects gaps
   instead of silently compressing point numbers.

The public `load_matches`, `load_points`, `serve_table`, `match_winners` and
`load_all` entry points are retained. `load_all()` still returns exactly
`(matches, points, serve)`. Additional cleaning/reporting functions are in
`mcp_pipeline.py`; deterministic tennis score replay is in `score_validation.py`.

## Time and information boundaries

`serve` and `match_totals` describe completed historical data: never join a
current match's full-match totals into its pre-match or live feature vector.
Emma's existing `fit(..., asof=...)` filters training rows to `date < asof`.
All displayed score features are pre-point, and Emma's in-play update consumes
the current outcome only after quoting that point. Lucy's point-share baseline
also uses only earlier point outcomes. Match winners are targets, not features.
Lucy retains her existing online Elo logic; date-only metadata does not establish
exact within-day timing, so a live deployment still needs timestamped availability.

## Verified snapshot and limits

This build uses upstream commit `1813a1309b7ed7ebf1c7e884b32bf675d00e4edf`.
The source contains 7,566 metadata rows and 1,284,276 raw point rows across three
shards. Output sizes are:

| Quantity | Count |
|---|---:|
| Supported cleaned match metadata | 7,420 |
| Score-validated point records, including flagged special points | 1,245,472 |
| Matches with a replay-validated final outcome | 7,233 |
| Strict in-play evaluation matches | 5,915 |
| Strict in-play evaluation points | 972,260 |
| Serve training rows | 14,804 |
| Validated official match/player totals | 14,782 |
| Matches using aggregate fallback for serve training | 56 |

The surviving metadata covers **1960-05-29 through 2026-05-21**. Cleaning cannot
fill the source's missing June–October 2026 coverage or provide live Paris data.
The archive does not add a second ATP-results or live-feed provider.

Supported match formats are best-of-3/best-of-5 with final-rule codes `1` (7-point
tiebreak), `A` (10-point tiebreak at 6-6), and `0` (advantage final set). Formats
such as NextGen, a match tiebreak instead of a final set, and historical
tiebreaks at 8-8/12-12 are excluded and audited because Emma's current model
does not represent them. Blank or unknown rules are never defaulted to `tb7`.
Hard, Clay and Grass are retained; unsupported surfaces are not relabeled.

Indoor/outdoor and tour-level classification preserve Emma's existing
tournament-name heuristics. They are not newly verified venue metadata;
`indoor_source` makes this explicit. Crowdsourcing/selection bias and possible
unflagged charting errors remain. The strict eligibility policy also selects a
cleaner subset and should be disclosed in the final evaluation.

`audit.csv` can have several decisions for the same match. Its row totals include
informational events (such as ignored subtotals), and must not simply be summed
to claim a number of rejected matches. Use the manifest and match quality flags.

## Validation and changed files

The recorded run passed **33 tests**: the original 10 Markov tests plus 23
pipeline cases, including duplicates, gaps, invalid values, incomplete matches,
aggregate-only data, source disagreements, special point denominators, tiebreak
rules, save/reload types, pre-point timing and both consumer contracts. The real
integration run trained on 200 matches and generated aligned finite probabilities
from all five models for **1,692 points in 12 held-out matches**.

New: `mcp_pipeline.py`, `score_validation.py`, `scripts/prepare_data.py`,
`scripts/check_data_integration.py`, `tests/test_data_pipeline.py`, root `pytest.ini`,
this guide, the progress paragraph, and the data/integration build outputs.
Updated: `data.py` delegates cleaning; `evaluation/schema.py` checks eligibility
and sequence integrity; `scripts/backtest_sanity.py` respects strict eligibility;
the READMEs explain the integration. Forecast equations, ratings, baseline
algorithms, and metrics were preserved.

## Source and attribution

Data: [Tennis Abstract Match Charting Project / Jeff Sackmann and contributors](https://github.com/JeffSackmann/tennis_MatchChartingProject).
Field definitions: [data dictionary](https://github.com/JeffSackmann/tennis_MatchChartingProject/blob/master/data_dictionary.txt).
Special codes/rules: the **Instructions** tab in
[MatchChart 0.3.2.xlsm](https://github.com/JeffSackmann/tennis_MatchChartingProject/blob/master/MatchChart%200.3.2.xlsm).
The source and derived data are subject to
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
See `data/processed/ATTRIBUTION.md` for the bundled derived dataset notice.
