# Swiatek's own model vs Kalshi at Roland Garros 2026

Run on 8 Dec 2026. Two forecasts only: our player-specific model and Kalshi's match price. No combined forecast, Elo or other baselines.

- **Our model.** A serve network pretrained on WTA matches 2010-2024 and fine-tuned on Swiatek (L2-SP), plus our beliefs about her (level shifts, momentum, temperament, time of day), feeding a prior over both players' serve rates. The prior is updated after every game with the points actually played, and a Markov chain of the scoring (with pressure effects) turns the rates into P(she wins).
- **Kalshi.** After each game, the median trade price 5-35 s after the game's last point (or the quote mid at the next minute). The charted points have no clock, so they are lined up with Kalshi's trades by a dynamic program.
- **Score.** Brier score per match (mean over its checkpoints: before the first point, then after every game but the last), then the mean over matches. Intervals: 95%, from 4,000 resamples of matches.
- **Matches.** Roland Garros 2026: Jones (W), Bejlek (W), Linette (W), Kostyuk (L), all charted point by point. Held out: her 7 charted Kalshi matches after Roland Garros (all wins) and her 32 charted Kalshi matches from 18 Jun 2025 (end of pretraining data) to Roland Garros. Also every Kalshi match in both periods, scored before the first point only (27 after, 57 before).

## Bottom line

1. **Tuned on the four Roland Garros matches, our model beats Kalshi there easily**: Brier 0.048 with only its data inputs, network, learning speed and sharpness tuned, and 0.001 with every belief free, against Kalshi's 0.089. With four matches and about two dozen knobs this is memorisation, not skill. The "all beliefs" setting calls the Kostyuk loss before the first point by deciding, against her own record, that she serves and returns worse than the network thinks.
2. **Those settings don't carry over.** On the 7 charted matches after Roland Garros they score 0.093 and 0.288, against Kalshi's 0.073.
3. **The fair test gives one setting that beats Kalshi on matches it never saw, for a fragile reason.** Tuned on her 32 charted matches from June 2025 to Roland Garros, with every belief free, it scores 0.040 at Roland Garros against Kalshi's 0.089 (ours minus Kalshi -0.049, 95% interval -0.159 to +0.013) and 0.051 against 0.073 on the 7 matches after (-0.022, -0.039 to -0.009). The Roland Garros gain rests on one belief: a clay penalty of -0.2, learned from the only two clay matches among the 32 (she beat Siegemund and lost to Andreeva, both at Stuttgart). With that belief at zero the setting scores 0.103 at Roland Garros, behind Kalshi; at the +0.144 her wider record gives, 0.152. Before the start-hour fix the same search ended elsewhere and scored 0.100 there. The speed-and-sharpness setting tuned the same way scores 0.111 at Roland Garros and 0.054 after.
4. **The untuned model is about level with Kalshi at Roland Garros**: 0.094 against Kalshi's 0.089 (ours minus Kalshi +0.006, 95% interval -0.002 to +0.018), and better after it (0.038 vs 0.073). All 7 matches after Roland Garros were wins, which flatters any forecast more confident in her than the market. Before the first point, on every Kalshi match after Roland Garros (27, charted or not), Kalshi stays a little ahead of every setting (0.171, against 0.178 to 0.274). So level with Kalshi at Roland Garros is where the model already was, and the one tuned version that beats it there does so through a belief drawn from two matches.
5. **Her record shows no momentum or temperament** beyond what the model already has (every estimate within about one standard error of zero). After fixing the local start times (below), her day matches ran 0.15 log-odds above her evening ones (plus or minus 0.13): a lead to follow, not a finding. All four Roland Garros matches started before 1 pm, so there any time-of-day belief is one constant shift.
6. **Bigger networks didn't help**: on Roland Garros the small network stayed best; on the earlier matches the 4x512 network was picked, by 0.002 Brier over the next size down.
7. **Found along the way**: Kalshi's set markets close a median 6.3 minutes after the set's last point, which tilted the main pipeline's set-break comparisons toward Kalshi; and two data bugs, both fixed (65 tour matches dropped by a duplicate check; local start hours left in UTC).

## 1. Tuning on Roland Garros (what was asked)

A coordinate-descent search: change one knob at a time, keep any change that lowers the mean Brier on the four matches. Three stages, every setting logged in `tuning_log.csv` (525 in all):

- **A. Data inputs and network** (32 settings): which of her matches fine-tune the network (before the month, the tournament, or the match), how fast her older matches fade (half-life), how much her matches on the same surface count, how hard the fine-tune is pulled toward the tour-wide network, network size (2x64 up to 4x512), and how long and how deep to fine-tune.
- **B. Learning speed and sharpness** (103): weight of the pre-match view in points (n0), the link between her form and the opponent's (rho), forgetting per game, the stretch of the serve gap (kappa), and the scale of the pressure effects.
- **C. Free beliefs** (389): shifts to her serve and return, on clay, before 1 pm; momentum (per game led or trailed in the set, per set led); temperament (her serve facing break point, her return holding one). Then B's knobs again, finer steps, and A's once more.

| Setting | RG 2026 (4, tuned on) | After RG (7) | Jun 2025-RG (32) | Pre-match only, after RG (27) | Pre-match only, Jun 2025-RG (57) |
|---|---|---|---|---|---|
| Kalshi | 0.089 | 0.073 | 0.121 | 0.171 | 0.174 |
| Untuned (main pipeline) | 0.094 | **0.038** | 0.126 | 0.188 | 0.169 |
| RG: speed and sharpness | **0.048** | 0.093 | 0.112 | 0.186 | 0.160 |
| RG: all beliefs | **0.001** | 0.288 | 0.128 | 0.274 | 0.211 |

Ours minus Kalshi, with 95% intervals:

| Setting | RG 2026 | After RG | Jun 2025-RG |
|---|---|---|---|
| Untuned | +0.006 (-0.002 to +0.018) | -0.035 (-0.058 to -0.014) | +0.006 (-0.007 to +0.020) |
| RG: speed and sharpness | -0.041 (-0.131 to +0.006) | +0.020 (+0.001 to +0.042) | -0.009 (-0.040 to +0.020) |
| RG: all beliefs | -0.088 (-0.261 to +0.000) | +0.216 (+0.072 to +0.359) | +0.007 (-0.067 to +0.088) |

Even on the matches they were tuned on, neither tuned setting's interval excludes zero: four matches are too few to resample with any precision.

**At Roland Garros the comparison is one match.** Per match, before the first point and Brier over the match:

| Match | Result | Kalshi before | Untuned before | RG: speed, sharpness before | RG: all beliefs before | Brier: Kalshi | Untuned | RG: speed, sharpness | RG: all beliefs |
|---|---|---|---|---|---|---|---|---|---|
| Jones (R1) | won | 97.5% | 98.5% | 96.7% | 99.9% | 0.0001 | 0.0000 | 0.0001 | 0.0000 |
| Bejlek (R2) | won | 95.5% | 95.1% | 90.9% | 94.6% | 0.0008 | 0.0005 | 0.0026 | 0.0011 |
| Linette (R3) | won | 94.2% | 95.6% | 91.9% | 96.3% | 0.0041 | 0.0021 | 0.0125 | 0.0013 |
| Kostyuk (R4) | lost | 73.0% | 75.6% | 58.5% | 4.6% | 0.3504 | 0.3751 | 0.1750 | 0.0026 |

The Kostyuk loss is 0.350 of Kalshi's 0.355 summed over the four matches. The untuned model beats Kalshi in the three wins and loses by more in the Kostyuk match, because it was a little more sure of her there. "Speed and sharpness" beats Kalshi overall by being less sure of her in every match (it gave her 58.5% against Kostyuk, and is worse than Kalshi in two of the three wins), and "all beliefs" by calling the loss outright. Being less sure of her is exactly what costs both settings after Roland Garros, where she won all seven charted matches.

## 2. Tuning on earlier matches (the fair test)

The same three-stage search, tuned on her 32 charted Kalshi matches from 18 Jun 2025 to Roland Garros (24 won), so that Roland Garros and the 7 matches after it are unseen. 254 settings (`tuning_log_history.csv`): A 16 (the 4x512 network was picked), B 96, C 141 (free beliefs in two passes, 0.1016 then 0.0992). Kalshi's Brier on those 32 matches is 0.121.

| Setting | RG 2026 (4, unseen) | After RG (7) | Jun 2025-RG (32, tuned on) | Pre-match only, after RG (27) | Pre-match only, Jun 2025-RG (57) |
|---|---|---|---|---|---|
| Kalshi | 0.089 | 0.073 | 0.121 | **0.171** | 0.174 |
| Untuned (main pipeline) | 0.094 | **0.038** | 0.126 | 0.188 | 0.169 |
| Earlier: speed and sharpness | 0.111 | 0.054 | 0.107 | 0.178 | **0.163** |
| Earlier: all beliefs | **0.040** | 0.051 | **0.099** | 0.179 | 0.177 |

Ours minus Kalshi, with 95% intervals:

| Setting | RG 2026 | After RG | Jun 2025-RG |
|---|---|---|---|
| Earlier: speed and sharpness | +0.022 (-0.003 to +0.071) | -0.018 (-0.032 to -0.007) | -0.013 (-0.036 to +0.006) |
| Earlier: all beliefs | -0.049 (-0.159 to +0.013) | -0.022 (-0.039 to -0.009) | -0.022 (-0.056 to +0.008) |

Per match at Roland Garros, her chance before the first point and the Brier over the match:

| Match | Result | Kalshi | Earlier: speed, sharpness | Earlier: all beliefs |
|---|---|---|---|---|
| Jones (R1) | won | 97.5%, 0.0001 | 99.7%, 0.0000 | 97.4%, 0.0001 |
| Bejlek (R2) | won | 95.5%, 0.0008 | 98.9%, 0.0000 | 91.1%, 0.0010 |
| Linette (R3) | won | 94.2%, 0.0041 | 97.8%, 0.0007 | 85.8%, 0.0208 |
| Kostyuk (R4) | lost | 73.0%, 0.3504 | 84.0%, 0.4447 | 46.4%, 0.1385 |

"All beliefs" wins at Roland Garros by being less sure of her on clay: 46% against Kostyuk, which it pays for, a little, against Linette.

**What it rests on.** The same setting rescored with one belief changed and nothing else (`scripts/ablate_history_all.py`, `ablate_history_all.csv`):

| Belief changed | Clay | Her serve | Brier at RG | Ours minus Kalshi (95% interval) | Her chance before the Kostyuk match | Brier after RG |
|---|---|---|---|---|---|---|
| None (as tuned) | -0.2 | -0.1 | 0.040 | -0.049 (-0.159 to +0.013) | 46% | 0.051 |
| Clay at 0 | 0 | -0.1 | 0.103 | +0.014 (-0.002 to +0.045) | 84% | 0.051 |
| Clay at her wider record | +0.144 | -0.1 | 0.152 | +0.063 (-0.003 to +0.192) | 96% | 0.051 |
| Her serve at 0 | -0.2 | 0 | 0.052 | -0.037 (-0.114 to +0.005) | 57% | 0.034 |
| Clay and her serve at 0 | 0 | 0 | 0.121 | +0.033 (-0.003 to +0.101) | 89% | 0.034 |
| Momentum at 0 (game and set leads) | -0.2 | -0.1 | 0.031 | -0.058 (-0.184 to +0.010) | 39% | 0.065 |
| Kalshi | | | 0.089 | | 73% | 0.073 |

The clay penalty is the whole of the Roland Garros gain: without it the setting is behind Kalshi there. It was learned from two matches at Stuttgart in April 2026, a win over Siegemund and a loss to Andreeva, and her wider record (55 Kalshi matches from June 2025 to Roland Garros, her points against the network) says the opposite: +0.144 on clay, plus or minus 0.090. The search's path matters as well. Before the start-hour fix, the same search split her level between clay (-0.1) and mornings (+0.1); all four Roland Garros matches started before 1 pm, so the two cancel there, and it scored 0.100, behind Kalshi. So 0.040 is a genuine out-of-sample score, but it hangs on one belief, learned from two matches, that pointed the right way in the one match that decides the Roland Garros score.

After Roland Garros the edge has other sources. Those matches were on grass and hard courts, so the clay belief doesn't touch them; setting her serve belief (-0.1) to zero makes them better still (0.034), and dropping the momentum beliefs makes them worse (0.065, though better at Roland Garros, 0.031). All 7 were wins.

## 3. Beliefs: what her record says against what the search chose

Momentum and temperament come from 27,383 of her charted points in 218 matches before Roland Garros, each point measured against the model (match serve rates plus pressure effects), minus the same regression fitted to replays of her matches with no momentum (leading is itself a sign of a good day, which looks like negative momentum otherwise). Serve, return, clay and time of day come from her Kalshi matches from June 2025 to Roland Garros, her points against the fine-tuned network's prediction, weighted by points.

| Belief (log-odds) | Her record says | RG: all beliefs | Earlier: all beliefs |
|---|---|---|---|
| Her serve | +0.064 (±0.037) | -0.325 | -0.1 |
| Her return | -0.002 (±0.046) | -0.175 | 0 |
| On clay | +0.144 (±0.090) | -0.1 | -0.2 |
| Before 1 pm local | +0.096 (±0.075) | 0 | 0 |
| Momentum: per game she leads by in the set | +0.002 (±0.009) | -0.0375 | +0.05 |
| Momentum: per game she trails by | -0.008 (±0.016) | +0.0375 | 0 |
| Momentum: per set she leads by | -0.003 (±0.019) | 0 | +0.2 |
| Her serve, facing break point | -0.041 (±0.061) | +0.2625 | 0 |
| Her return, holding break point | +0.002 (±0.047) | -0.4125 | 0 |

Plus or minus one standard error. Both searches moved beliefs far past anything her record shows. The Roland Garros search made her worse on serve and return and gave her large break-point effects, which is how it called the Kostyuk loss. The earlier-matches search gave her a momentum of +0.2 per set led, ten standard errors from her record, and a clay penalty against her record's clay bonus. Her record measures how she played, point by point, over thousands of points; the search fits how a few dozen matches ended. At Roland Garros the search's clay belief won because she lost the one match that decides the score, and four matches can't tell that apart from luck.

## 4. Network size

The search could grow the network from 2x64 to 4x512 hidden units. On Roland Garros the small network stayed best (best Brier with each size in stage A: small 0.075, medium 0.103, large 0.105, extra large 0.101). On the earlier matches the extra-large one was picked, but by little (extra large 0.121, large 0.123, medium 0.125, small 0.125, untuned 0.126); the speed-and-sharpness setting built on it did worse at Roland Garros than the untuned small network (0.111 against 0.094), and the all-beliefs one did better only through its clay belief (section 2). More capacity doesn't help when the network's job is to predict two serve rates from a few dozen of her matches.

## 5. Time of day

Her serve and return points against the network, by the venue's local start time (55 Kalshi matches, June 2025 to Roland Garros; plus or minus two standard errors):

| Start | Matches | Serve | Return |
|---|---|---|---|
| Before 1 pm | 14 | +0.18 (±0.17) | +0.03 (±0.16) |
| 1-5 pm | 16 | +0.11 (±0.13) | +0.11 (±0.16) |
| From 5 pm | 25 | -0.02 (±0.10) | -0.07 (±0.14) |

Serve and return together, before 5 pm against from 5 pm: +0.15 (±0.13). The morning knob's own split, before 1 pm against later: +0.10 (±0.15). We looked at several splits, so the evening gap is a lead to test on new matches, not a finding. At Roland Garros the first points of all four matches came between 11:06 and 12:08 local time, so there a time-of-day belief can't be told apart from a level shift.

## 6. Kalshi's set markets close late

Lining the points up with Kalshi's trades showed that a set's Kalshi market closes a median 6.3 minutes after the set's last point (half between 4.8 and 8.4; 57 set ends). Lining the points up without using close times at all gives 6.7, so this is not an artifact of the alignment. The main pipeline compares forecasts at set breaks a minute after that close; by then 11 of 14 such checkpoints had already seen at least one game of the next set, which Kalshi's price knew and our set-score forecast did not. Kalshi's Brier there was 0.0923, against 0.0963 right after the set's last game. The main pipeline's set-break comparisons were tilted toward Kalshi; re-running them at the set's last point is a follow-up.

## 7. Data fixes

- **65 tour matches were missing from the training results**, two of them hers (Linette at Roland Garros; Ann Li at Wuhan in October). A duplicate check matched Kalshi results to Jeff Sackmann's by the pair of players alone, so any pair that met in the last weeks of his data lost every later Kalshi meeting. Fixed and rebuilt; the main pipeline's earlier 2026 numbers were computed without those matches.
- **Local start hours were wrong for most matches.** `_local_hour` found a time zone only for results recorded from Kalshi itself (and then without daylight saving), and left the rest in UTC: Australian Open evening matches counted as mornings. It now uses each venue's IANA time zone (`analysis/venues.py`). 39 of 127 matches were on the wrong side of 1 pm. What it changed: the time-of-day table, the data's morning estimate (-0.004 before, +0.096 now) and the "earlier matches: all beliefs" setting, whose stage C was re-run (`exp_rg2026_history.py --resume-c`; the outputs from before the fix aren't in this repository): it scored 0.100 at Roland Garros before the fix and 0.040 after, through a different split of the same level shift (section 2). The Roland Garros search kept the morning knob at zero and none of its four matches changed side, so its results are unchanged.

## Files

- `summary.csv`, `summary_history.csv`: every score above, with log loss and the pre-match and in-play parts.
- `checkpoints.csv`, `checkpoints_history.csv`, `prematch.csv`, `prematch_history.csv`: each forecast at each checkpoint.
- `tuning_log.csv`, `tuning_log_history.csv`: every setting tried, with its score per match.
- `configs.json`, `configs_history.json`: the chosen settings.
- `beliefs_from_data.csv`, `time_of_day.csv`, `set_close_lag.csv`: the data checks.
- `ablate_history_all.csv`: the earlier-matches setting rescored with one belief changed.
- `trajectories.json`, `trajectories_history.json`: forecasts after every game and every point.
- `page/`: the same, as the JSON files behind the dashboard.
