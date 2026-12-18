# Swiatek's own model vs Kalshi at Roland Garros 2026

Our forecast of Iga Swiatek's chance of winning a match comes from a serve-point network, pretrained on WTA
matches from 2010 to 2024 and fine-tuned on her, plus our beliefs about her: her serve and return level, clay,
morning matches, momentum and temperament. A Markov chain turns those into a win probability, updated after
every game. This repository compares that forecast with Kalshi's market price after the same game, on her four
Roland Garros 2026 matches and on her charted matches before and after them.

It is the Roland Garros part of a larger project; the rest of that project (the main forecasting pipeline, a
blend with Kalshi's price, market makers) isn't included. "Main pipeline" in the write-up means that project's
model, whose settings are this run's starting point.

In this repository, the ATP port of this code (8 men) is in
[`M3/ws10_player_nets/`](../M3/ws10_player_nets/README.md), and the tour-wide version (293 players, plus a
market-maker test) in [`M3/ws11_tour_finetune/`](../M3/ws11_tour_finetune/README.md).

| What | Where |
|---|---|
| The write-up | [`outputs/exp_rg2026/RESULTS.md`](outputs/exp_rg2026/RESULTS.md) |
| The results as an interactive page | [`outputs/exp_rg2026/page_src/view.html`](outputs/exp_rg2026/page_src/view.html) (see [Viewing the results page](#viewing-the-results-page)) |

## Results in brief

Scores are Brier scores: the squared error of the forecast chance she wins, averaged over each match's
checkpoints (before the first point, then after every game but the last), then over matches. Lower is better.

- Tuned on the four Roland Garros 2026 matches themselves, our model beats Kalshi there (0.048, and 0.001 with
  every belief free, against Kalshi's 0.089). Those settings don't carry over: on the 7 charted matches after
  Roland Garros they score 0.093 and 0.288, against Kalshi's 0.073.
- Tuned instead on her 32 charted matches from June 2025 up to Roland Garros, with every belief free, it beats
  Kalshi on matches it never saw: 0.040 against 0.089 at Roland Garros, and 0.051 against 0.073 after. The Roland
  Garros gain rests on one belief, a clay penalty learned from two matches; with that belief at zero the setting
  scores 0.103, behind Kalshi.
- Before the first point, on all 27 of her Kalshi matches after Roland Garros, Kalshi stays a little ahead of
  every setting (0.171, against 0.178 at best).

## What's here

```
src/tennis_kalshi/    the model and the experiment (code map below)
scripts/              the run's five scripts, and the script that downloads Kalshi's data
tests/                unit tests: scoring and the Markov chain, in-match updating, the pressure null model
outputs/exp_rg2026/   the run's results, the write-up and the results page
data/interim/         the network's training rows, the results stream and the charted points (parquet)
data/processed/       the pretrained networks (four sizes) and the fitted pressure model
```

## Setup

Python 3.11 or later (run here with 3.14). From this folder, on Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
```

`requirements.txt` pins the versions this was run with; `pyproject.toml` lists looser ones. Only PyTorch's CPU
build is needed: on Linux, `python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu`
before the requirements avoids the large GPU download.

With the environment active, run every command below from this folder. In them, `-I` keeps other Python packages
on the machine out of the way (it works because `pip install -e .` installed this project into the environment),
and `-X utf8` makes Python read and write text files as UTF-8 on Windows too, as it did when this was run.

## Running it

Each script rewrites its own files in `outputs/exp_rg2026/`. Steps 4, 6 and 7 run from the files included here.
Steps 3 and 5 also read her raw Kalshi data, which steps 1 and 2 download from Kalshi's public API (no key
needed) into `data/raw/kalshi/`.

| Step | Command | What it does |
|---|---|---|
| 1 | `python -I -X utf8 scripts/pull_kalshi.py markets` | Lists every Kalshi WTA match market. |
| 2 | `python -I -X utf8 scripts/pull_kalshi.py events --players target` | Downloads each of her Kalshi matches: 1-minute candles, every trade in her market, the set markets and the live-data record. |
| 3 | `python -I -X utf8 scripts/exp_rg2026.py` | Measures what her record says about momentum, temperament and time of day, tunes on the four Roland Garros 2026 matches, and scores the settings on her other matches. Her charted matches, already lined up with Kalshi's trades, come from `outputs/exp_rg2026/cases.pkl`; `--rebuild-cases` lines them up again. |
| 4 | `python -I -X utf8 scripts/exp_rg2026_history.py` | Runs the same search on her 32 charted matches from June 2025 up to Roland Garros, then scores Roland Garros and the 7 matches after it. Took about 35 minutes here. |
| 5 | `python -I -X utf8 scripts/set_close_lag.py` | How long after a set ends Kalshi's set market closes. |
| 6 | `python -I -X utf8 scripts/ablate_history_all.py` | Rescores the earlier-matches setting with one belief changed at a time. |
| 7 | `python -I -X utf8 scripts/export_rg2026_page.py` | Writes the data behind the results page to `outputs/exp_rg2026/page/`. |

## Viewing the results page

The page in `outputs/exp_rg2026/page_src/` was written for a dashboard host; `view.html` stands in for that host
so the page runs on your own machine. From this folder:

```
python -m http.server 8000
```

Then open <http://localhost:8000/outputs/exp_rg2026/page_src/view.html>. It reads the data in
`outputs/exp_rg2026/page/` and loads the d3 charting library from the jsDelivr CDN, so it needs an internet
connection. Opening the file straight from disk doesn't work, because browsers stop a page on disk from reading
other files.

## Code map

```
src/tennis_kalshi/
  config.py                       dates, paths, sources; the training cutoff lives here
  names.py                        player-name keys + Kalshi-to-Sackmann aliases
  pipeline.py                     cached steps: the pretrained network and the pressure model
  kalshi/api.py                   public Kalshi client (historical/live split, paging, back-off)
  data/kalshi_parse.py            Kalshi downloads -> match records, candles, trades, set-end times
  data/sackmann.py, data/mcp.py   readers for Sackmann's results and the charted points (they built data/interim)
  data/results.py                 one results stream: Sackmann's, then Kalshi's
  features/ratings.py, build.py   the network's inputs: ratings, form, fatigue, Swiatek-only context
  features/tournaments.py         event names, surface, level, indoor, altitude, time zone
  analysis/venues.py              where her matches were played: coordinates, time zone, roof
  models/serve_net.py             the serve network: pretrain on everyone, fine-tune on Swiatek
  models/pressure.py              point-level pressure effects, tour-wide + Swiatek's own deviations
  models/pressure_null.py         what chance alone makes look like "clutch"
  tennis/scoring.py               tennis scoring rules (tiebreaks, 10-point final-set tiebreak at Slams)
  tennis/markov.py                exact win probability from any score, with pressure effects
  tennis/inmatch.py               Bayesian in-match updating over a grid of serve rates
  forecasts/kalshi.py             Kalshi's price at a given moment
  forecasts/model.py              the larger project's model for one match; this run uses its match formats
  experiments/timeline.py         when each charted point happened, read off Kalshi's price path
  experiments/player_vs_kalshi.py the run itself: cases, our model with free beliefs, scoring
  experiments/nets.py             bigger serve networks (up to 4 x 512) and a more flexible fine-tune
  experiments/beliefs_data.py     what her own record says about momentum, temperament and time of day
```

## Data and licences

The tables in `data/interim/` were built by the larger project from Jeff Sackmann's WTA results (the
VictorSquidWei/tennis_wta fork, commit 85ef6ef), the Match Charting Project's women's points
(JeffSackmann/tennis_MatchChartingProject, commit 1813a13) and Kalshi's match results. This repository uses them
as they are and has no step to rebuild them. Sackmann's data and the Match Charting Project are CC BY-NC-SA 4.0,
so this project is non-commercial, and the tables here carry the same terms. Kalshi's data comes from its public market-data API, used under Kalshi's terms; it is not stored here
beyond what the outputs and `cases.pkl` derive from it.
