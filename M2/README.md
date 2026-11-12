# Milestone 2: Paris data, integrated forecasts, and historical backtests

This extends the existing M1 code. The archive contains the data and completed
results, so Emma and Lucy can start without collecting data or fitting models.
Run commands from the **repository root**, not from M1.

## What is ready

| Deliverable | Location | Status |
|---|---|---|
| Official 2026 main-draw inventory | data/paris_2026/raw/official_draw.json | All 55 slots, excluding byes |
| Numerical point-source snapshots | data/paris_2026/raw/ | All 54 played matches collected |
| Validated Paris point data | data/paris_2026/processed/ | 45 matches, 6,691 points |
| Match-by-match coverage and reasons | data/paris_2026/processed/coverage.csv | 7 quarantined, 2 retirements, 1 walkover |
| Completed historical comparison | M2/results/historical/ | 437 matches, 68,765 points, all 5 models |
| Completed Paris comparison | M2/results/paris/ | All 5 models on the same 45 matches |
| Written results and limitations | [MILESTONE_REPORT.md](MILESTONE_REPORT.md) | Ready to use in milestone discussion |

The seven quarantined matches are **not** included in any reported forecast
metric. This is a validated subset of the event, not a claim of full point
coverage. Both results folders include manifests, exact match membership,
calibration tables, phase metrics and match-level bootstrap comparisons.

## Install and verify

Python 3.11 or newer is recommended; this delivery was executed with Python
3.12. The exact numerical library versions are recorded in each run manifest.
These commands also work in Windows PowerShell:

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python M2/scripts/check_handoff.py --dataset historical
python M2/scripts/check_handoff.py --dataset paris
```

The handoff checks validate saved file hashes, prediction alignment, probabilities,
and the complete quote → point-result → settlement replay.

To rebuild Paris from the bundled snapshots **without internet access**:

```powershell
python M2/scripts/collect_paris.py
```

To download fresh public source pages and rebuild:

```powershell
python M2/scripts/collect_paris.py --refresh
```

The refresh reads the official draw and linked TennisRace match pages. It saves
only factual numerical extracts and provenance in the deliverable data folder;
HTML responses are cached under .cache and excluded from Git. A source schema
change, a draw for another year, or an inconsistent path is rejected. Refresh
does not manufacture points, repair ambiguous gaps, or convert retirements into
completed matches. Review the new coverage.csv before replacing reported results.

To reproduce the full backtests:

```powershell
python M2/scripts/run_backtests.py --dataset historical
python M2/scripts/run_backtests.py --dataset paris
```

A quick three-match run is available with `--smoke`; its separate output folder
and manifest explicitly identify it as a smoke test. Do not report it as the
full comparison. The results folders contain the full runs already completed here.

## Emma: forecasting evaluation

Use either `M2/results/historical` or `M2/results/paris`. Each folder has:

| File | Contents |
|---|---|
| evaluation_points.csv.gz | Existing Lucy schema; includes evaluation targets |
| predictions_domain.csv.gz | Emma's Markov/serve-return model |
| predictions_constant.csv.gz | Constant 0.5 baseline |
| predictions_elo.csv.gz | Frozen pre-match Elo baseline |
| predictions_point_share.csv.gz | Elo plus earlier in-match points |
| predictions_logistic.csv.gz | Logistic score-feature baseline |
| forecast_metrics.csv | Match-weighted Brier, log loss, ECE, accuracy, pre-match metrics |
| calibration.csv | Reliability bins with weights and observed frequencies |
| metrics_by_phase.csv | Four retrospective match phases |
| bootstrap_domain_minus_baseline.csv | Paired whole-match bootstrap; negative favors domain |
| folds.csv / fold_membership.csv | Exact cutoff, training IDs, test IDs, and dates |
| player_coverage.csv | Players known/unknown to the fitted domain model |
| run_manifest.json | Settings, hashes, versions, protocol and counts |

Existing metric functions remain the authority; the new runner calls them directly.
Example from the repository root:

```python
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, "M1")
from evaluation.metrics.forecast import compare_models
from evaluation.schema import check_predictions

root = Path("M2/results/paris")  # switch to historical for historical results
points = pd.read_csv(root / "evaluation_points.csv.gz")
names = ["domain", "constant", "elo", "point_share", "logistic"]
predictions = {
    name: pd.read_csv(root / f"predictions_{name}.csv.gz")
    for name in names
}
for prediction in predictions.values():
    check_predictions(prediction, points)
print(compare_models(predictions, points))
```

Each prediction is `match_id, pt, p1_win`. Here `pt` is **zero-based** and
`p1_win` is the probability that `player1` eventually wins, quoted **before**
the indexed point. At `pt=0` the first server is already known. The canonical
processed points used by Emma's model retain the M1 **one-based** convention;
the existing adapter performs the conversion.

The combined runner uses Emma's existing equations and M1 chosen_config.json.
It changes the evaluation integration and information boundaries, not the
model's hyperparameters. A future model variant should produce the same keys
and be evaluated on these same frozen match IDs.

## Lucy: market-making simulation handoff

Use these four files from the selected results folder:

| File | Information available | When to reveal it |
|---|---|---|
| features.csv.gz | Match identity, date, players, surface, score, server, rules | Before a point |
| forecast_panel.csv.gz | Five model probabilities, one row per point | Before a point |
| point_outcomes.csv.gz | Current point winner, 1 or 2 | After quote/trade decisions |
| settlements.csv | Final match winner, 1 or 2 | After the last point |

`features.csv.gz` excludes both outcome labels. Do not join the other outcome
tables into the inputs of the quote or order-arrival logic. The replay adapter
enforces event order and exposes outcomes only in their own events:

```python
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, "M1")
from evaluation.pipeline import replay_events

root = Path("M2/results/paris")
features = pd.read_csv(root / "features.csv.gz")
forecasts = pd.read_csv(root / "forecast_panel.csv.gz")
point_outcomes = pd.read_csv(root / "point_outcomes.csv.gz")
settlements = pd.read_csv(root / "settlements.csv")

for event in replay_events(features, forecasts, point_outcomes, settlements):
    if event["type"] == "quote":
        fair_value = event["domain"]  # replace with another model for comparison
        # Compute bid/ask from fair_value and current inventory.
        # Simulate orders and record trades BEFORE advancing to point_result.
    elif event["type"] == "point_result":
        # Reveal the current point and update the simulated state.
        pass
    elif event["type"] == "settlement":
        payoff = float(event["match_winner"] == 1)
        # Settle each outstanding player-1 contract at payoff, then reset.
```

Run the same order-flow assumptions and common random seeds for each forecasting
model. Do not use the evaluated model's own probability as a different
"ground truth" for each simulation: that would change the market being compared.
Keep spread policy, inventory limits, fees, adverse-selection assumptions and
retirement policy explicit in the simulator configuration.

Lucy's existing market metrics expect:

| Table | Columns and convention |
|---|---|
| quotes | `match_id, pt, bid, ask`; prices for a $1 player-1-win contract |
| trades | `match_id, pt, side, price, qty`; `buy` means the **market maker** buys |
| marks | `match_id, pt, mark`; state the reference marking rule |

After running the simulator:

```python
from evaluation.metrics.market import summarize_market_making

# quotes, trades and marks come from Lucy's simulator.
evaluation_points = pd.read_csv(root / "evaluation_points.csv.gz")
metrics = summarize_market_making(trades, quotes, evaluation_points, marks)
```

The existing functions supply settlement PnL, spread/uptime, inventory,
markouts, Sharpe per match, VaR/CVaR, and drawdown. No market-making performance
is reported in this delivery because an order-flow/market simulation has not
yet been specified. Missing point timestamps mean this supports **ordinal
point replay**: it cannot establish millisecond latency, real trading uptime,
or the chronological portfolio exposure of overlapping matches.

## Backtest protocol

- Historical test: all 437 strict-eligible, tour-level Hard matches dated
  2025-01-01 through 2026-03-29 in the supplied snapshot. The configured exclusive
  end is 2026-06-01; no additional eligible Hard matches exist in that interval.
- Refit all five models at the start of each month containing test matches.
  Use identical completed training match IDs, all surfaces, within the
  preceding eight years, with match date strictly before the cutoff.
- Freeze all cross-match model state within a test month. Domain and point-share
  in-play updates use only points already revealed in the current match.
- Elo constructs historical training features by quoting each day's matches from
  one snapshot and applying updates after that date. This prevents arbitrary
  within-day ordering from leaking outcomes.
- Paris test: fit once as of 2026-11-02, excluding the entire event. No Paris
  outcomes enter training, including earlier rounds. This intentionally measures
  generalization with a fixed pre-event fit.
- Preserve the M1 tuned configuration; no tuning or model selection on either
  holdout. Match-weighted metrics and 2,000 paired whole-match bootstrap
  replicates use seed 473.

This is a **retrospective score-state backtest**. The historical files do not
record when each chart became available publicly, so match-date cutoffs alone
cannot establish an as-published live-trading backtest. The supplied history
ends on 2026-05-21, leaving a 165-day gap before the Paris fit. Selection bias,
unknown players and stale ratings must accompany the results.

## Paris collection and validation

1. Enumerate all 55 main-draw matches from the official tournament draw; omit byes.
2. Resolve the linked point-provider match by both full player names. Normalization
   handles case, spacing, accents and hyphens; the explicit Daniel Merida /
   Daniel Merida Aguilar alias is recorded in code. No fuzzy identity matching.
3. Extract the provider's ordered cumulative point-difference series. Its
   successive ±1 increments give each point's recorded winner. A final set score
   alone is never used to synthesize an unknown sequence.
4. Orient player1 as the first server. The provider's winner-first presentation
   is not allowed to become a model feature.
5. Replay every point with M1 tennis rules. Require contiguous points, legal
   game endings, correct server alternation/tiebreak order, complete match
   termination, and agreement with all supplied official set scores, winners
   and selected point/serve totals.
6. Quarantine contradictions, retain raw numerical snapshots and the exact reason,
   and publish only complete validated matches. Retirements and walkovers are
   inventoried separately; no settlement rule is invented for them.

The new `point_kind="recorded"` means an ordinary point from a score sequence;
it does **not** claim shot-level charting. The existing schema and serve-table
adapter now accept this kind as well as MCP `charted` points. MCP outcome-only
and penalty exclusions remain in force.

Source pages and retrieval/hash metadata are in each raw snapshot. Point
timestamps are unavailable; download timestamps must not be used as point times.
The official draw is used for identity, scheduled date, result and statistics,
not as a point-by-point feed.

## Add this to the group's GitHub repository

1. Unzip this delivery outside your working clone. In the clone, pull your
   teammates' latest changes and create a branch, for example
   `git switch -c josh/milestone-2-data`.
2. Copy the new M2 folder, data/paris_2026 folder, and the two new M1 modules
   (`paris_forecast/paris_2026.py` and `evaluation/pipeline.py`).
3. Review the small edits to the existing files against the group's latest
   versions: evaluation/baselines.py, evaluation/schema.py, paris_forecast/data.py,
   M1/FORECASTING_README.md, README.md, requirements.txt, pytest.ini and .gitignore.
   Preserve any teammates' changes made after this archive was downloaded.
4. Run the verification commands above. Review `git diff`, then stage the
   intended paths, commit and push the branch:

```powershell
git add M1 M2 data/paris_2026 README.md requirements.txt pytest.ini .gitignore
git commit -m "Add Paris 2026 point data and reproducible five-model backtests"
git push -u origin josh/milestone-2-data
```

The revised .gitignore permits the two processed-data directories while keeping
other raw datasets and downloaded HTML out. The original historical data and
M1 results are retained. M2/results is the current comparison to cite.
