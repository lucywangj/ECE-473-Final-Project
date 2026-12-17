# Workstream 13: forward test of the ws3 maker filter

**Question.** Does ws3's model filter still beat plain mid-quoting on Kalshi ATP pre-match markets
(T−24h → T−6h) on events that settle after the test was frozen? The protocol, including the
checkpoints, thresholds and power, is in [PROTOCOL.md](PROTOCOL.md), frozen 2026-12-09.

**Status (2026-12-09).** No forward events yet. The 2027 season starts around 2026-12-29.
The first formal look is 2027-04-01.

## Dry run (pre-freeze events, same code; not the test)

`python M3/ws21_forward/forward.py --dry-run` gives `results/dryrun_log.txt`. It is a pipeline
check and the source of the power numbers.

| quantity | estimate [95% CI] |
|---|---|
| filter − baseline, $/event (3,797 events) | +0.64 [+0.47, +0.85] |
| same, flattened at T−6h | +0.42 [+0.32, +0.55] |
| filter + H1 − filter | −0.004 [−0.029, +0.024]; H1 changes quotes on 42 events |
| H1 coefficient, Kalshi ATP + WTA | +0.062 [−0.033, +0.156], which reproduces ws19 stage 2 |

These events include ws3's training period, on which the filter was selected, so +0.64 is
optimistic. ws3's own test-period estimate was +0.60.

## Running it

After new matches have settled (weekly or monthly is enough):

```bash
bash M3/ws21_forward/refresh.sh     # collectors -> features -> models -> WTA quotes -> forward.py
```

Each run rewrites `results/forward_log.txt` and `results/forward_maker_per_event.csv`, and appends
one row per statistic to `results/ledger.csv` with the run date, the latest settlement in the
data, and whether the frozen code still matches `PROTOCOL.md`. Only a run whose data pass a
checkpoint date makes a decision, and it uses the events settled before that checkpoint.

## Files

* `forward.py`: sample, maker replay (via `M3/ws3_mm/mmsim.py`), H1 features and regression (via
  `M3/ws19_screen/stage2.py`), the checkpoint logic and the ledger.
* `refresh.sh`: the data refresh, in order.
* `PROTOCOL.md`: the frozen test and the code hashes.
