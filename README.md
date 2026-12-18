# Domain-Specialized Market Making for Live Tennis

ECE 473 final project — Joshua Cheng, Emma Hsieh, Lucy Wang.

**Question.** Can tennis knowledge built into a model from public data give an edge over Kalshi's
ATP match markets, as a forecaster or as a market maker?

**Answer.**
1. **As forecasters, our models lose to Kalshi.** At match start the serve network's Brier score is 0.216
   against Kalshi's 0.206 (2,822 matches). Taking Kalshi's quotes with our models loses money at every
   time window we tried, before or during the match.
2. **A day before the match, the model knows something the price doesn't yet.** Kalshi's early price
   drifts about a third of the way toward our forecast.
3. **A market maker can use that, but only early.** Pulling the quote the model expects to be picked off
   between T−24h and T−6h turns a losing mid-quoting maker (−$0.22 per event) into a winning one
   (+$0.38) on 2,782 held-out events. In the last six hours before the match the edge is gone.

Domain knowledge did not make our forecasts better than the market's, but it made them *earlier*.

## Where each result in the report comes from

| Report claim | Folder |
|---|---|
| Data: 5,097 Kalshi ATP markets, 108k TennisMyLife matches, the pre-match time T | [`M3/`](M3/README.md) (`kalshi_bench/`, `scripts/`), [`M2/scripts/collect_kalshi.py`](M2/scripts/collect_kalshi.py) |
| The ensemble (logistic + GBM + MLP) and its accuracy vs Kalshi | [`M3/`](M3/README.md) |
| The serve network + Markov chain (Josh's model) | [`tennis-kalshi/`](tennis-kalshi/README.md) (WTA, Swiatek), ported to ATP in [`M3/ws10_player_nets/`](M3/ws10_player_nets/README.md) |
| Tuning to eight players (overfits) | [`M3/ws10_player_nets/`](M3/ws10_player_nets/README.md) |
| Tuning to all 293 players (no effect; 0.216 vs 0.206) | [`M3/ws11_tour_finetune/`](M3/ws11_tour_finetune/README.md) |
| Early drift and the quote-pulling market maker (−$0.22 → +$0.38) | [`M3/ws3_mm/`](M3/ws3_mm/README.md) |
| The same filter with each forecaster swapped in (ensemble, serve NN, Elo, random) | [`M3/ws20_mm_general/`](M3/ws20_mm_general/README.md) (`model_swap.py`) |
| Forward test of the filter on events after the freeze | [`M3/ws21_forward/`](M3/ws21_forward/README.md) |
| What else didn't work (news, Bluesky, LLMs, weather, Polymarket, the nine brainstormed ideas, ...) | the rest of [`M3/`](#m3-the-final-project), below |

The report itself is not in this repository.

## Repository layout

| Folder | What it is |
|---|---|
| [`M1/`](M1/) | Milestone 1: the first forecasting model (Elo + serve/return ratings + Markov chain), baselines and metrics, and the historical data pipeline. |
| [`M2/`](M2/) | Milestone 2: Kalshi data collection, a simulated market maker, backtests, and a local results dashboard. See [`M2/MARKET_MAKING_README.md`](M2/MARKET_MAKING_README.md) and [`M2/TML_README.md`](M2/TML_README.md). |
| [`M3/`](M3/README.md) | Milestone 3 / the final project: everything benchmarked against real Kalshi prices. One folder per experiment (`wsN_*`), described below. |
| [`tennis-kalshi/`](tennis-kalshi/README.md) | **Josh's code.** The serve neural network, Markov chain and in-match updating, tested on Iga Swiatek vs Kalshi at Roland Garros 2026. A self-contained package (`src/tennis_kalshi/`). |
| `data/` | Raw and processed data. Large or licence-restricted sources (TennisMyLife, Kalshi candles, news, Bluesky, odds) are git-ignored; each workstream README says how to rebuild them. |

## M3: the final project

`M3/README.md` describes the shared base: the Kalshi ↔ TennisMyLife join, the leakage-checked feature
pipeline (`kalshi_bench/`), the ensemble, and the first benchmarks (accuracy, stacking, horizon, taker and
market-maker backtests, in-play efficiency). `M3/scripts/` runs them; `M3/results/` holds the tables.

Each `wsN_*` folder is one experiment with its own README (question, pre-registered plan, results).
Workstreams 1–3 are shared; 4–11 are Lucy's; 12–21 are Emma's.

### Shared base (ws1–ws3)

| Folder | Question | Answer |
|---|---|---|
| [`ws1_news`](M3/ws1_news/README.md) | Do LLM-extracted news signals (injury, withdrawal, fatigue, form) beat Kalshi pre-match? | No. The market had already priced the news. |
| [`ws2_inplay`](M3/ws2_inplay/README.md) | Can points be timed against Kalshi's tape, and does the in-play model beat Kalshi? | Timing yes (≈1 min error); model no. |
| [`ws3_mm`](M3/ws3_mm/README.md) | Does the model help a market maker on the real trade tape? | **Yes, early only:** pulling mispriced quotes T−24h → T−6h beats mid-quoting by +$0.60/event. Contains the market-making simulator `mmsim.py` used by later workstreams. |

### Lucy (ws4–ws11)

| Folder | Question | Answer |
|---|---|---|
| [`ws4_bluesky`](M3/ws4_bluesky/README.md) | Does Bluesky chatter (96k pre-match posts) carry information Kalshi hasn't priced? | No, not with keyword signals. |
| [`ws5_pretrain`](M3/ws5_pretrain/PLAN.md) | Does a transformer pretrained on tennis match sequences beat the ensemble? | No: worse than the ensemble and than Elo; blending adds nothing. |
| [`ws6_early_news`](M3/ws6_early_news/README.md) | Do news and Bluesky signals help at T−24h, where the edge is? | No usable edge; they don't improve ws3's filter. |
| [`ws7_conditions`](M3/ws7_conditions/README.md) | Do heat and schedule-based fatigue explain Kalshi's errors? | No (every p > 0.23). |
| [`ws8_llm_classify`](M3/ws8_llm_classify/README.md) | Do LLM labels (gpt-5.4-mini) of news and posts beat the keyword signals? | Validated labels; still no edge over Kalshi. |
| [`ws9_player_finetune`](M3/ws9_player_finetune/README.md) | Does per-player fine-tuning on top of the ensemble help? | No: player patterns aren't stable over time. |
| [`ws10_player_nets`](M3/ws10_player_nets/README.md) | Josh's serve network ported to ATP, fine-tuned and belief-tuned for 8 men. | Tuning overfits: beats Kalshi on tuning matches, not on test. Holds the ATP port of `tennis_kalshi` and the pretrained network. |
| [`ws11_tour_finetune`](M3/ws11_tour_finetune/README.md) | The serve network across all 293 players, with and without fine-tuning. | Fine-tuning has no effect; both lose to Kalshi (0.216 vs 0.206); as a market-maker filter +$0.43/event over the baseline. |

### Emma (ws12–ws21)

| Folder | Question | Answer |
|---|---|---|
| [`ws12_odds`](M3/ws12_odds/README.md) | Is Kalshi as good as Polymarket on the same matches? Can the gap be traded? | Equal, and no. |
| [`ws13_thin`](M3/ws13_thin/README.md) | Are thinner markets (Challenger on Polymarket) easier? | No at match start; briefly yes a day out. |
| [`ws14_agent`](M3/ws14_agent/README.md) | Can AI agents auto-build models that beat thin Kalshi markets? (Pilot on daily-temperature markets.) | They tie, they don't win. |
| [`ws15_weather`](M3/ws15_weather/README.md) | Does the market price Melbourne weather at the 2026 Australian Open? | No detectable effect. |
| [`ws16_edges`](M3/ws16_edges/README.md) | Do tennis knowledge and crowd biases (late finishes, travel, surface changes, stars) explain Kalshi's errors? | No: 24 pre-registered tests, none significant; leads didn't replicate. |
| [`ws17_fresh`](M3/ws17_fresh/README.md) | Do professional weather inputs let the ws14 agents beat thin markets? | No. |
| [`ws18_slam_weather`](M3/ws18_slam_weather/README.md) | Do bookmaker odds price weather at all four Slams, 2003–2026? | No. |
| [`ws19_screen`](M3/ws19_screen/README.md) | Two-stage screen of 9 brainstormed ideas (milestones, layoffs, qualifiers, letdown, altitude, ...) | Three bookmaker biases found; none carries over to Kalshi. |
| [`ws20_mm_general`](M3/ws20_mm_general/README.md) | Is ws3's market-making edge tennis-specific, and does it need our model? | Mechanism is general; the forecaster matters (ensemble ≈ serve NN > Elo > random). |
| [`ws21_forward`](M3/ws21_forward/README.md) | Does ws3's filter keep working on events after the test was frozen? | Pending: protocol frozen 2026-12-09, first look 2027-04-01. |

## Setup and tests

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest -q                                   # M1 and M2 tests
(cd M3 && python -m pytest -q --ignore=ws10_player_nets)
(cd tennis-kalshi && PYTHONPATH=src python -m pytest -q)
(cd M3/ws10_player_nets && PYTHONPATH=src python -m pytest -q)
```

Several M3 READMEs write `.venv/bin/python` (a macOS/Linux virtual environment); on Windows use
`python` or `.venv\Scripts\python`.

Josh's package can also be installed once with `pip install -e tennis-kalshi`, after which plain `pytest`
works in both `tennis-kalshi/` and `M3/ws10_player_nets/`. `tennis-kalshi/` has its own
`requirements.txt` (it needs PyTorch).

Most M3 experiments need the TennisMyLife data first (`python M1/scripts/prepare_tml.py --download`) and
the Kalshi data (`python M2/scripts/collect_kalshi.py`); the reproduce commands are in each README.
