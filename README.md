# ECE-473 Final Project

Men's tennis forecasting and evaluation, with Josh's historical data pipeline
integrated into Emma's model and Lucy's baselines.

From this directory:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python M1/scripts/check_data_integration.py
python M2/scripts/check_handoff.py --dataset historical
python M2/scripts/check_handoff.py --dataset paris
```

### Optional: TennisMyLife supplement for the domain model

[TennisMyLife](https://stats.tennismylife.org/tennis-match-database) per-match serve
totals (ATP tour, Challenger, qualifying, 2018 onward) fill the months the Match
Charting Project has not charted yet. Its terms allow personal/educational use but
forbid redistributing the raw CSVs, so `data/tennismylife/` is git-ignored; rebuild it:

```bash
python M1/scripts/prepare_tml.py --download
python M2/scripts/run_backtests.py --dataset paris --tml data/tennismylife/processed
```

TML serve totals feed the domain model's serve/return ratings; TML match results feed
the Elo rating inside every Elo-based baseline (elo, point_share, logistic), so all
models get the same extra history (`--tml-domain-only` is the ablation without the
baseline half). Rows are dated at tournament start + a conservative tournament length,
kept strictly before each cutoff, and dropped when the MCP training set already has
the match. `--refit daily` refits every model before each test day on all earlier
results (for Paris, earlier rounds join the history); the default refits monthly.

Results with TML for all models, in `M2/results/tml_monthly/` and `M2/results/tml_daily/`
(`validation_2024` = policy-tuning bundle for `mm_historical`; `historical` tunes
`mm_paris`). Domain minus baseline, market-making PnL per match, 95% bootstrap CI:

| Refit   | vs Elo, holdout      | vs Logistic, holdout | vs Elo, Paris         | vs Logistic, Paris   |
|---------|----------------------|----------------------|-----------------------|----------------------|
| monthly | +11.16 [8.83, 13.57] | +0.79 [-0.74, 2.42]  | +10.23 [3.28, 16.97]  | +0.52 [-4.79, 6.21]  |
| daily   | +11.45 [9.15, 13.86] | +1.22 [-0.26, 2.80]  | +9.82 [2.72, 16.84]   | +0.32 [-5.16, 6.04]  |

In-play Brier, domain vs logistic: holdout 0.1259 vs 0.1304 (monthly), 0.1245 vs
0.1301 (daily, difference -0.0056 [-0.0100, -0.0011]); Paris 0.1695 vs 0.1698 (daily).
Reproduce, e.g. for daily:

```bash
python M2/scripts/run_backtests.py --refit daily --start 2024-01-01 --end 2025-01-01 --tml data/tennismylife/processed --out M2/results/tml_daily/validation_2024
python M2/scripts/run_backtests.py --refit daily --tml data/tennismylife/processed --out M2/results/tml_daily/historical
python M2/scripts/run_backtests.py --dataset paris --refit daily --tml data/tennismylife/processed --out M2/results/tml_daily/paris
cd M2
python scripts/run_milestone2.py --preds results/tml_daily/historical --val-preds results/tml_daily/validation_2024 --out results/tml_daily/mm_historical
python scripts/run_milestone2.py --preds results/tml_daily/paris --val-preds results/tml_daily/historical --out results/tml_daily/mm_paris
```

The monthly bundles were produced before a speed-up of the Elo loop, so their
recorded code hashes differ from the current code; the speed-up leaves
predictions unchanged (checked on the daily Paris bundle). The bundles contain
predictions only, never raw TML rows.

Local results dashboard (one self-contained HTML file, no network needed):

```bash
python M2/site/build.py           # builds M2/site/index.html and opens it
python M2/site/build.py --serve   # or serve it at http://127.0.0.1:8473
```

See [the forecasting guide](M1/FORECASTING_README.md) for the model,
[the historical pipeline guide](M1/DATA_PIPELINE_README.md) for cleaning,
and [Josh's completed milestone report](M2/MILESTONE_REPORT.md) for coverage,
results, and limitations. The new results are in `M2/results/`; the original
M1 results are retained as historical reference.
