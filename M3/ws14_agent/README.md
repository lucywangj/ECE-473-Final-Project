# WS14: can an AI agent auto-build a model that beats thin Kalshi markets?

**Question** (pre-registered in [PROTOCOL.md](PROTOCOL.md) before any scoring): can an agent,
given only a market's rules and time-locked public data, automatically build a forecaster
that is better calibrated than the Kalshi price on thin markets, after trading costs?

**Short answer: not yet.** The agents met the bar of matching the thin-market price, but they
didn't beat it, and they made no money after costs. Three secondary results suggest where
a full-scale version could work.

| | Result | Verdict |
|---|---|---|
| **H1** log-loss vs mid, thin series (13,159 markets, 2,763 events) | agent − mid = **+0.0001** [−0.0017, +0.0019] | tie, not a win |
| **H2** taker θ = 5¢ after fee, thin series | **−0.1¢** per contract [−3.2, +3.0], 761 trades | no edge |
| Liquid control (common Oct–Dec window) | agent − mid = +0.0067 [+0.0046, +0.0087]; taker −5.0¢ [−7.9, −1.8] | the market wins |
| Thin, same window | +0.0042 [+0.0014, +0.0071]; taker −2.5¢ [−7.4, +2.1] | the gap is smaller than on liquid series |

## Setup
* **Markets.** All 48 Kalshi daily temperature series: high and low for 24 US cities, about 6
  buckets per city-day, settled on the NWS climate report (CLI). Thin = median volume below
  10k contracts per event: 21 thin series, 27 liquid. IEM's CLI archive agrees with Kalshi's
  settlement on **99.99%** of 102k markets.
* **Time lock.** Decision time T is 06:00 local on the day for highs and 18:00 local the
  evening before for lows. Inputs are 5 NWP models' archived *as-issued* forecasts (Open-Meteo
  Previous Runs). Each hour uses only runs whose initialisation time plus publication latency
  is at or before T, plus the latest CLI report published by T. The market price is the hourly
  bid/ask candle at T.
* **Split.** Train: target dates 2024-01 → 2026-06 (Kalshi prices only from 2026-05-15).
  Test: 2026-07-01 → 12-06, after the agents' LLM knowledge cutoff. Every model is frozen at
  June 30.
* **Agents.** 6 primary Claude Code subagents (Opus 5.5), 8 series each, plus 2 replicates
  that independently rebuilt the 8 thinnest series. Each agent ran in a sandbox holding only
  its train files and [agent_brief.md](agent_brief.md), with no internet. Each delivered
  `model.py` and `NOTES.md` ([agent_models/](agent_models/)) in **4–14 min**. The code audit is
  clean.
* **Harness** ([run_agents.py](run_agents.py)). The harness, not the agent, runs the model
  walk-forward on outcome-free test inputs. Each call sees only feature rows public by its
  own T. This blocks a leak the agents themselves flagged: row d+1's `last_cli` is day d's
  outcome.
* **What the agents built.** All 8 converged on the same design: per-station ridge regression
  on the NWP ensemble plus recent-bias correction, then a Student-t or KDE predictive
  distribution integrated over the integer buckets. The 6 primary agents also blended the
  result with the market mid. Their holdout notes predicted the outcome correctly: the
  weather model alone loses to the mid, and the blend roughly ties.

## Results (`results/`, log: `results/evaluate_log.txt`)
**1. Accuracy.** The agents' weather knowledge adds nothing beyond the thin price.
Replicates without market input, on the 8 thinnest series: +0.041 log-loss *worse* than the
mid. The simple hand-written baseline is worse still, at +0.055. The primary agents' blends
come out at about 0 because they lean on the mid. The rolling stack of mid + agent gives
−0.0016 [−0.0034, +0.0002] on thin series, not significant.

**2. The agent pipeline is reproducible.** The two replicates built independently score
within 0.0006 log-loss [−0.0038, +0.0025] of each other, and their probabilities correlate
at 0.97. The per-agent Δ ranges from −0.0013 to +0.0076.

**3. Thin markets *are* miscalibrated, but not in a way you can trade.** A no-information
logistic recalibration of the mid, fit on train prices, beats the raw mid on thin series:
−0.0017 [−0.0026, −0.0008]. In the lowest-volume tercile it gives −0.0045 [−0.0053, −0.0037].
The bias is in the tails: thin buckets priced at a 2.3¢ mid settle yes 1.2% of the time.
Bucket probabilities are coarse, priced in whole cents, and capturing the longshot bias means
paying the spread plus the fee, so the recalibration does not convert into taker profit on
thin series.

**4. Exploratory: where an edge appears** (not pre-registered; treat as hypotheses):
* **Early in a market's life.** July thin markets: agent − mid = −0.0083 [−0.0125, −0.0043],
  decaying to ≥ 0 by Oct–Dec. By series age, the first 30 days give −0.008 [−0.020, +0.004] and
  more than 120 days gives +0.005 [+0.003, +0.006]. This is the same decay ws13 found on Challenger.
* **Earlier horizon.** On the common window, lows (decided the evening before) are close to a
  tie at +0.003 [−0.000, +0.006], while highs (decided the morning of) lose by +0.007 to
  +0.010. The market's information advantage grows as T approaches. This matches M3 §3,
  ws3 and ws13.
* **Per series,** 4 thin lows series beat the mid significantly (Louisville, Trenton, Oklahoma
  City, Newark lows). With 48 series, about 1–2 would do so by chance. 7 series, mostly
  liquid highs, are significantly worse.
* A high taker threshold (θ = 15¢) earns +12.7¢ [+1.1, +24.6] on 51 thin trades. It is the
  best of 6 thresholds, so it doesn't count as evidence.

## What this means for the full-scale idea
1. **The automation works; the information doesn't, yet.** An agent turns a market's rules
   plus a data feed into a calibrated, audited, reproducible model in about 10 minutes. But
   with public, 1–2-day-old forecast runs it can only *match* the thin-market price. Thin
   weather markets still have informed traders, who see the latest model runs and live
   station observations.
2. **Where to aim at scale.** The edge that exists is early and short-lived: newly listed
   series and evening-before horizons. Full scale should mean many new markets scanned as
   they launch, with a model ready in their first weeks, not more model capacity. That
   needs fresher time-locked inputs (latest runs, observations at T) and a maker strategy
   rather than taker, because spreads and fees eat a tail-calibration edge.
3. **Caveats.**
   * One domain only.
   * Hourly candles give the price but not its depth, so capacity is unknown.
   * Liquid series have test prices only for Oct–Dec (Kalshi rate limits), which is why the
     thin-vs-liquid comparison uses that common window.
   * Train prices cover only 6 spring weeks, so the agents' blend weights were tuned on
     spring and scored on summer–winter.

## Reproduce
```
python M3/ws14_agent/scan_series.py        # series inventory (needs data/kalshi_ws6/series.json)
python M3/ws14_agent/collect_weather.py    # CLI labels + archived NWP (Open-Meteo, IEM)
python M3/ws14_agent/collect_prices.py     # Kalshi hourly candles (slow: API rate limits)
python M3/ws14_agent/build_dataset.py
python M3/ws14_agent/make_workspaces.py    # agent sandboxes; then run the agents on agent_brief.md
python M3/ws14_agent/make_workspaces.py --test-inputs-only
python M3/ws14_agent/run_agents.py && python M3/ws14_agent/baselines.py && python M3/ws14_agent/evaluate.py
```
Tests: `M3/tests/test_ws14.py`.
