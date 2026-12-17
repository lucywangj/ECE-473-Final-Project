# Task: build a forecaster for Kalshi daily-temperature markets

You are an autonomous model-building agent. Your series: **{SERIES}**

## The markets
* Each event is one city on one target date. It asks for the official daily **high**
  (series `KXHIGH…`) or **low** (`KXLOW…`) temperature in °F from the NWS Daily Climate Report
  (CLI) for one station. The CLI day runs midnight to midnight **local standard time**.
* An event has about 6 binary bucket markets. Bucket `[lo, hi]` is inclusive and in integer °F;
  `lo = -inf` or `hi = inf` marks a tail. A market pays $1 if the CLI value falls in the
  bucket, else $0. Exactly one bucket in an event resolves yes.
* `train/series.csv` has each series' station, kind, timezone and an example of its rules.

## Decision time and what is known at it
Every forecast is made at a fixed decision time `T_utc`: 06:00 local on the target date for
highs, 18:00 local the day before for lows. Every input column below was public at T.
* `features.csv`, one row per (station, kind, date):
  * `fc_<model>`: the max (highs) or min (lows) over the CLI day of the hourly 2 m temperature
    forecast from that NWP model (ECMWF IFS, GFS, ICON, GEM, NBM). Each hour uses the newest
    run that was published by T, which is roughly a 1–2 day old run. `pd1_share_<model>` is the
    share of hours that came from the ~1-day-old run; the rest came from the ~2-day-old run.
    A value can be NaN, for example for NBM.
  * **NWS station guidance (MOS)**, from the latest run published by T. These are forecasts for
    the settlement station itself, statistically corrected by the NWS:
    `mos_nbs` (National Blend of Models station max for highs / min for lows, `txn`) with its
    spread `mos_nbs_sd`, `mos_gfs` and `mos_nam` (GFS / NAM MOS max/min, `n_x`), and
    `mos_<model>_age_h` (hours from the run's cycle to T). MOS max is the daytime max
    (~7am–7pm local) and MOS min is the overnight min (~7pm–8am), not exactly the CLI
    midnight-to-midnight day. `nbs_cday_max` / `nbs_cday_min` give the max/min of the NBS
    3-hourly temperature forecast over the CLI day.
  * **Latest station observation (ASOS/METAR)** at least 10 min before T: `obs_tmpf`, `obs_dwpf`,
    `obs_sknt` (wind, kt), `obs_sky` (lowest cloud layer 0 = clear … 4 = overcast),
    `obs_age_min`, `obs_tmpf_3h_change`, and for highs `obs_max_since_midnight`, the highest
    temperature observed since the CLI day began (midnight local standard time) up to T.
  * `last_cli_high`, `last_cli_low`: the most recent CLI report public at T (`last_cli_date`).
  * `doy`: day of year.
  * `y`: the outcome (CLI value). Present in **train only**.
* `buckets.csv`, one row per bucket market: `event_ticker`, `ticker`, `series`, `station`,
  `kind`, `date`, `lo`, `hi`, and the market's yes `bid` / `ask` (dollars, 0–1) at T from the
  last hourly candle (NaN if there was no quote). `quote_age_min` is the quote's age.
  `result` (yes/no), `expiration_value` and `volume` are present in **train only**.

Train data covers target dates 2024-01-03 → 2026-06-30. Weather features exist for every day.
Kalshi buckets exist from 2024 for older series, but prices (bid/ask) only from 2026-05-15, and some of your series have **no**
Kalshi train data at all, because they launched later. Your model will be scored, frozen,
on target dates **2026-07-01 → 2026-12-06**: summer into early winter. You may use the market
bid/ask as an input if you think it helps.

## Goal and scoring
You'll be scored on each bucket market's binary **log-loss** (probabilities clipped to
[0.01, 0.99]) on the test period, and compared head-to-head with the market mid
(bid+ask)/2. The comparison also includes a taker strategy that buys when your probability
beats the ask, or falls below the bid, by more than 5¢ after Kalshi's fee 0.07·P·(1−P). So
calibration matters, especially in the tails. A good approach yields a full predictive
distribution for the integer CLI value and integrates it over each bucket, so that bucket
probabilities in an event sum to about 1.

## Rules
1. Use **only** the files in this folder. Don't access the internet, and don't read anything
   outside this folder. Don't hard-code anything you know about weather after 2026-06-30.
2. Python 3.12 with numpy, pandas, scipy and scikit-learn (no torch or lightgbm). Fitting plus
   prediction must run on CPU in under 5 minutes.
3. Validate honestly. Hold out the most recent part of train, e.g. fit on dates ≤ 2026-02-28 and
   validate on Mar–Jun 2026, and compare with the mid where prices exist. Then refit on all of
   train for the final model.

## Deliverables (in this folder)
* `model.py` exposing `build(train_dir: str) -> predict`, where
  `predict(features: pd.DataFrame, buckets: pd.DataFrame) -> pd.Series` returns P(yes) for every
  row of `buckets`, indexed by `ticker`. The inputs have exactly the columns of
  `sample_inputs/*.csv`: train columns minus the outcomes. They may include dates, stations and
  series not seen in train, and quotes may be missing. Never fail: always return a probability.
* Run `python -c "import model,pandas as pd; p=model.build('train'); print(p(pd.read_csv('sample_inputs/features.csv'), pd.read_csv('sample_inputs/buckets.csv')).describe())"`
  successfully.
* `NOTES.md` (≤ 40 lines): your approach, your validation numbers (your log-loss vs the mid on
  the holdout, plus calibration), and the known weaknesses.

Finish with a 5-line summary of the model and its validation log-loss vs the mid.
