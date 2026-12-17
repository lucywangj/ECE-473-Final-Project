# WS14 pilot protocol (fixed 2026-12-08, before any test-period evaluation)

**Question.** Can an AI agent, given only a market's rules and time-locked public data,
automatically build a forecaster that is better calibrated than the Kalshi price on thin
markets, and does that survive trading costs?

## Markets
* All 48 Kalshi daily temperature series (daily high and daily low for 24 US cities, settled
  on the NWS Daily Climate Report (CLI)) that had settled markets on 2026-12-08. The national
  max series and the discontinued Houston series are excluded.
* Each event is a target date with about 6 bucket markets (two tails and four 2 °F bins).
* **Thin series:** median contracts traded per event below 10,000 (`results/series_scan.csv`).
  That gives 21 thin series and 27 liquid ones; the liquid series are the control.
  Robustness: per-event volume terciles.

## Time lock
* Decision time T: **06:00 local on the target date** for highs, **18:00 local the day before**
  for lows.
* Forecast inputs are hourly 2 m temperature from 5 NWP models (ECMWF IFS, GFS, ICON, GEM, NBM),
  as issued about 24 h and 48 h ahead (Open-Meteo Previous Runs API). For each hour, the model
  uses the newest of those whose initialisation time plus a conservative publication latency
  (NBM 2 h, ICON 4 h, GFS 5 h, GEM 6 h, ECMWF 7 h) is at or before T. The market at T has seen
  newer runs, so this handicaps our side.
* Observations: the latest CLI report public at T (the previous day's for highs, two days
  back for lows).
* Market price: yes bid and ask from the last hourly candle ending in the 3 h up to T.

## Split
* Train: target dates 2024-01-03 → 2026-06-30. Kalshi prices are collected only from
  2026-05-15 on, and because of API rate limits for about 70% of those markets (download
  stopped at 7.8k of 11.3k; the most recent dates are complete). Some series (Louisville,
  Trenton, Newark, San Diego) have no Kalshi training history at all, only weather and CLI
  history.
* Test: target dates 2026-07-01 → 2026-12-06. This is after the agents' LLM knowledge cutoff
  (2026-06), so the agents cannot recall outcomes.
* Test prices actually collected (Kalshi rate limits, amendment 2026-12-08, before scoring):
  every series for 2026-10-09 → 12-06 (the batched live endpoint), and thin series only for
  07-01 → 10-08 (the one-request-per-market historical endpoint). H1/H2 use all thin test
  markets with a quote. Every thin-vs-liquid comparison uses the common 10-09 → 12-06 window.
* Each model is fit once on train data and frozen. There is no refitting during the test period.

## Agents
* Claude Code subagents (Claude Opus 5.5), each in a sandbox folder holding only its train
  files and a task brief (`agent_brief.md`). No internet. Each must deliver `model.py` with
  `build(train_dir) -> predict(features, buckets) -> Series[ticker -> P(yes)]`.
* The 48 series are split across 6 primary agents, 8 per agent, stratified by volume and
  high/low. Each series is modelled by exactly one primary agent, and the primary results
  use those agents' models.
* Reproducibility: 2 replicate agents independently rebuild the 8 thinnest series.
* Audit: the harness, not the agent, runs `predict` on the test inputs (which carry no
  outcomes). It runs walk-forward, one call per (date, kind), and passes only the feature rows
  whose decision time is at or before that call's own (amendment 2026-12-08, made before any
  scoring: row d+1's `last_cli_*` is day d's outcome, so a full-period call could leak).
  The agent code is grepped for network or file access outside its workspace.

## Comparators
1. Kalshi mid at T. This is the bar to clear.
2. Hand-written simple baseline: a Gaussian around the mean of the five NWP forecasts, with
   per-station/kind linear bias and residual sd fit on train data.
3. Recalibrated market: logistic recalibration of logit(mid), fit on the 2026-05-15 → 06-30
   train prices. This is the "no new information" control.

## Evaluation (test set)
* Unit: bucket market with a valid quote at T (bid and ask present, ask − bid ≤ 10¢).
  Probabilities are clipped to [0.01, 0.99] for every forecast.
* **Primary H1:** on thin series, the agent's mean binary log-loss minus the mid's log-loss
  is below 0. 95% CI from an event-clustered bootstrap (2,000 resamples).
* **Primary H2:** a taker rule on thin series has positive expected P&L per contract after
  Kalshi's taker fee 0.07·P·(1−P). The rule buys YES when p − ask > θ and buys NO when
  bid − p > θ, with θ = 0.05, one contract, held to settlement. Same CI method. Other θ values
  are reported as a curve, not tested.
* Secondary: the same on liquid series. Calibration (reliability, slope, ECE). Per-series
  results. Spread between the replicate agents. Agent versus the simple baseline. A rolling
  stack of the mid with the agent, as an encompassing test.
* Caveats fixed in advance: hourly candles give the top-of-book price but not its size, so
  capacity is unknown. The thin/liquid split uses full-sample series volume.
