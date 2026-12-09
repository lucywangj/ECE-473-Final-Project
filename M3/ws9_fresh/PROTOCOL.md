# WS9 protocol: fresher inputs (fixed 2026-12-08, before any ws9 data is examined)

**Question.** WS6's agent-built models tied thin Kalshi temperature markets but did not beat
them. The likely reason is information: the market sees newer forecasts and live
observations. If the agents get the inputs a professional weather trader uses at the decision
time, do they beat the thin-market price, after costs?

## What changes relative to WS6 (everything else is identical)
Same 48 series, thin/liquid split, decision times T, train/test split (train ≤ 2026-06-30,
test 2026-07-01 → 12-06), quote filter, scoring, bootstrap, taker rule and fee as
[../ws6_agent/PROTOCOL.md](../ws6_agent/PROTOCOL.md), including its amendments (test prices:
thin series all of Jul–Dec, liquid series only 10-09 → 12-06).

New inputs, each strictly public by T (Iowa Environmental Mesonet archives):
* **NWS station guidance (MOS), latest run published by T.** National Blend station text
  (NBS: `txn` max/min forecast and its spread `xnd`), GFS MOS and NAM MOS (`n_x`). Each is the
  forecast for the station itself, already bias-corrected, so it targets the variable Kalshi
  settles on. A run counts only if its cycle time plus a conservative publication latency
  (NBS 2 h, NAM 4 h, GFS 5 h) is at or before T.
* **ASOS observations up to T − 10 min.** The latest temperature, dew point, wind and sky
  cover, plus, for highs, the running maximum since the CLI day began (midnight local
  standard time).
* The WS6 NWP features are kept.

## Agents
6 new primary agents with the same series assignment as WS6, plus 2 replicates on the 8
thinnest series. They get the same brief with the new columns documented. They are not told
WS6's test results. The same harness (walk-forward, one call per date and kind, only rows
public by T) and the same code audit apply.

## Hypotheses (thin series, all test markets with a valid quote)
* **H1:** agent log-loss − mid log-loss < 0 (95% event-clustered bootstrap CI below 0).
* **H2:** taker P&L per contract > 0 at θ = 5¢ after Kalshi's fee (CI above 0).
* **H3 (did fresher data help?):** ws9 agent log-loss − ws6 agent log-loss < 0 on the same
  markets.
* Secondary: the same on liquid series (common 10-09 → 12-06 window); the 8-thinnest replicate
  spread; highs vs lows; a mid + agent rolling stack; and a simple non-agent baseline: a
  Gaussian around NBS `txn` with a train-fitted bias and sd.
