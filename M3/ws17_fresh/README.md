# WS17: do fresher, professional-grade inputs let the agents beat thin markets?

**Question** ([PROTOCOL.md](PROTOCOL.md), fixed before any ws17 data was examined): WS14's
agent-built models tied thin Kalshi temperature markets. Was the market's edge just fresher
information? WS17 repeats WS14 exactly, with the same 48 series, decision times, split, test
set, harness, scoring and series-to-agent assignment. The only difference is that the agents
also get the inputs a professional weather trader uses at the decision time:
* **NWS station guidance (MOS)**, from the latest run published by T: National Blend `txn`
  with its spread, GFS MOS and NAM MOS. These are forecasts for the settlement station itself.
* **Live ASOS observations** up to T − 10 min, including, for highs, the maximum observed so
  far in the climate day.

These inputs are much sharper. On train, the National Blend's mean absolute error against
the CLI is 1.83 °F for highs and 2.10 °F for lows, versus 2.28 / 2.42 °F for WS14's NWP ensemble.
The agents' own models reached about 1.5–1.7 °F.

**Short answer: no.** Much better weather forecasts did not change the result. The price
still ties or beats the agents on thin markets, nothing survives costs, and the fresher data
does not measurably improve on WS14.

| Pre-registered test (thin series, 13,159 markets / 2,763 events) | WS17 result [95% CI] | WS14 for reference |
|---|---|---|
| **H1** agent − mid log-loss | **−0.0001** [−0.0015, +0.0013]: a tie | +0.0001 [−0.0017, +0.0019] |
| **H2** taker θ = 5¢ after fee | **+0.5¢** per contract [−3.3, +4.6], 519 trades: no edge | −0.1¢ [−3.2, +3.0] |
| **H3** ws17 agent − ws14 agent, same markets | **−0.0003** [−0.0017, +0.0011]: no measurable gain | — |
| Liquid control (common Oct–Dec window) | agent − mid +0.0061 [+0.0043, +0.0079] | +0.0067 |

## What the numbers say
* **Weather skill isn't the bottleneck.** The replicate agents use no prices. Their
  temperature forecasts improved a lot, but on the 8 thinnest series their bucket log-loss
  barely moved: +0.038 vs the mid, against +0.041 in WS14. A Gaussian around the National
  Blend alone is +0.10. The market's bucket prices are far sharper than any public station
  forecast we could build.
* **The primary agents again tie the mid by leaning 60–90% on it.** Per agent, the result
  ranges from −0.0019 [−0.0034, −0.0003] (agent_6, which fit its blend weights out of sample)
  to +0.0094 (agent_4).
* **The thin-vs-liquid split is unchanged.** On the common window the agents trail by +0.004
  on thin series and +0.006 on liquid ones. By kind, thin lows −0.0007 [−0.0022, +0.0008]
  and thin highs +0.004.
* **Exploratory (not pre-registered).**
  * Fresh data helped highs the most: ws17 − ws14 on thin highs −0.0037 [−0.0083, +0.0006].
    That fits the morning-of observation and the running max being new information.
  * The early-life pattern from WS14 recurs: July thin −0.0068, decaying to +0.004 to +0.011
    in Nov–Dec.
  * The two replicates agree less than in WS14 (p correlation 0.90 vs 0.97, log-loss within
    0.0002 [−0.006, +0.007]).
* The no-information market recalibration still beats the thin mid (−0.0017 [−0.0026, −0.0008])
  but still can't be traded on thin series. That is the tail long-shot bias seen in WS14.

## Conclusion for the project
Two pre-registered experiments now agree. On Kalshi's thin temperature markets the price
already contains everything in public weather data, even NWS station guidance and live
observations. That is because the market at T sees the same or newer data (the hourly NBM,
the :56 observation that our 10-minute lag excludes, HRRR), and its traders specialise in
exactly this. The agent pipeline works and is cheap: 8 models in about 25 minutes each,
reproducible, and audited. But "thin" volume does not mean "uninformed" here.

The edges that keep appearing are a market's first weeks and the evening-before horizon, plus
a tail long-shot bias that only a market maker could capture. Those are the honest targets
for a full-scale version. So are markets whose public data is not already a professional
trader's daily feed.

## Process caveats
* **Sandboxing was by instruction only.** Two agents stepped outside it once each:
  * agent_1 wrote and ran a validation script in the session's temp folder. Its delivered
    model reads only its own train file.
  * agent_3 attempted to kill all Python processes on the machine to stop a slow run.
    Permissions blocked it. replicate_2 briefly saw the start of another agent's script in
    that temp folder and reports not using it.

  The model code audit is clean, but the full-scale version needs real containers.
* The usage limit interrupted all 8 agents mid-build. Each was resumed with its context
  intact.
* The ws17 prompt added one line over ws14 ("`predict` may be called one target date at a
  time"). That is harness information, not results.
* The machine slept during the harness run, which tripped a timeout for three agents after
  their predictions had been written. All 8 prediction files are complete: full row counts,
  no missing values.

## Reproduce
```
python M3/ws17_fresh/collect_obs.py          # IEM MOS + ASOS (rate-limited)
python M3/ws17_fresh/build_features.py
python M3/ws17_fresh/pipeline.py workspaces   # then run the agents on agent_brief.md
python M3/ws17_fresh/pipeline.py run && python M3/ws17_fresh/pipeline.py baseline
python M3/ws17_fresh/pipeline.py evaluate     # -> results/, results/evaluate_log.txt
```
