# M3: benchmarking a tennis model against real Kalshi prices

This responds to the M2 feedback ("basic ML project with limited data and testing; to be
competitive you must outperform Kalshi market makers"). It implements the revamped plan
on real data and records where that plan works and where it does not.

## Critique of the revamped plan

| Plan step | Assessment | What we did |
|---|---|---|
| Deep neural net on tennis features | The bottleneck is information, not model capacity. Pre-match tennis outcomes have few useful signals, and a DNN on a few thousand tabular rows rarely beats a tuned GBM or logistic model. The plan must also show the result is not leaked. | Logistic, GBM and MLP (sklearn) on the same features, refit monthly. They finish within 0.002 log-loss of each other, so model class does not matter here. Two deeper networks were tested later and did no better: a pretrained transformer ([ws5](ws5_pretrain/PLAN.md)) and Josh's PyTorch serve network, fine-tuned per player ([ws10](ws10_player_nets/README.md), [ws11](ws11_tour_finetune/README.md)). |
| Market-price forecast as the baseline | Right idea, but the Kalshi mid is not a baseline: it is the **bar to clear**. It aggregates every bettor's information, including ours. | The Kalshi mid at a verified pre-match time is the reference forecast. |
| "When each score became available" for the in-play comparison | **This is the plan's main blocker.** Our point data (MCP, TennisRace for Paris) has no per-point timestamps, and Kalshi gives 1-minute candles while points come every ~40 s. A point-level in-play comparison cannot be built without a timestamped score feed. | Pre-match is aligned exactly. In-play is tested with Kalshi-only data (efficiency, over-reaction). |
| Same MM strategy driven by each forecast | Good design, but the result depends entirely on the fill model, which must come from **real trades**, not simulated order flow (M2's synthetic noise/informed/courtsider traders). | Passive quoting is replayed on Kalshi's real 1-minute trade tape (fills only when a real trade printed through our quote), plus a taker test at the real bid/ask with Kalshi's fee. |
| Missing from the plan | A test of whether the model adds *anything beyond* the market. Beating the market standalone is the wrong target: combining market and model can win even when the model alone loses. | Rolling market+model stacking and an encompassing regression. |

## Data (all real, 2025-06 → 2026-11)

* Kalshi: 5,097 settled `KXATPMATCH` events with 1-minute bid/ask/trade candles
  (`M2/scripts/collect_kalshi.py`). Median pre-match spread 1–2¢; median 350k contracts traded per market.
* TennisMyLife: 108k ATP tour / Challenger / qualifying matches, 2015–2026, used for
  features and training (local only: `M1/scripts/prepare_tml.py --download`).
* Join: 4,853 events (95%) matched to a TML match; **99.96% agree on the winner**.
  4,538 events have a valid pre-match book (bid ≥ 1¢, ask ≤ 99¢, spread ≤ 10¢).
* Data fix (2026-12-06): Kalshi's API switched to `*_dollars` / `*_fp` fields around
  2026-09-29, and the collector's parser dropped every price after that date, including
  all of Paris 2026. `M2/scripts/collect_kalshi.py` now reads both formats. Every number
  below is from the rebuilt data.
* Pre-match decision time `T = settlement − TML match duration − 15 min`. Check: the mid
  moves 0.07 in total over the 30 min before T, versus 0.60 over the 30 min after the
  estimated start, so T is genuinely pre-match.

## Model

`kalshi_bench/features.py`, one chronological pass with no look-ahead: overall and
surface Elo, opponent-adjusted serve and return ratings (overall and per surface) with
the Markov match probability they imply, rank and points, workload (rest, matches in the
last 14 and 30 days, minutes in the last 3 and 7 days, length of the previous match at
this event), form, Elo momentum, retirement history, H2H, age, height, handedness, level,
round, best-of. Swap-symmetric training; monthly walk-forward refits with a 7-day guard.

**Leakage found and fixed along the way.** The first run showed the model beating Kalshi by
0.045 log-loss, with a +15% taker ROI. The cause: the round label `"QF".startswith("Q")`
dated quarterfinals as qualifying matches, so QF results entered the features of earlier
rounds. Olympic bronze-medal matches and inconsistent tournament start dates caused
smaller cases of the same problem. `check_round_order` now refuses to build features if any
player's matches are processed out of round order, and `M3/tests/` covers these cases.
Lesson: an apparent edge over a liquid market is a bug until proven otherwise.

## Results

Reproduce (after the TML download): `python M3/kalshi_bench/features.py`,
`python M3/scripts/build_matched.py`, `python M3/scripts/run_models.py`,
`python M3/scripts/run_eval.py`, `python M3/scripts/run_timing.py`. Tables are in `M3/results/`.

**1. Pre-match accuracy (4,538 events; Δ = model − market log-loss, 95% bootstrap CI)**

| forecast | log-loss | Brier | Δ vs market |
|---|---|---|---|
| Kalshi mid | **0.5884** | **0.2026** | — |
| Elo | 0.6196 | 0.2158 | +0.031 [0.024, 0.038] |
| Elo + rank + Markov | 0.6078 | 0.2106 | +0.019 [0.014, 0.025] |
| logistic, all features | 0.6018 | 0.2079 | +0.013 [0.008, 0.019] |
| GBM | 0.6022 | 0.2081 | +0.014 [0.009, 0.019] |
| MLP | 0.6027 | 0.2084 | +0.014 [0.009, 0.020] |
| ensemble | 0.6010 | 0.2076 | +0.013 [0.008, 0.018] |

The richer feature set closes about 60% of the gap between Elo and Kalshi, but the market
is still significantly better. That holds in every segment: Slams +0.018, Masters +0.008
(CI includes 0), ATP 250/500 +0.013, and on every surface. The gap is smallest in the
most liquid third of markets (+0.006, CI includes 0).

**2. Does the model add information beyond the market?** Barely, and not significantly.
In the rolling stack `P = σ(a + b·logit(mid) + c·logit(model))`, fit only on earlier months,
the result is +0.0007 log-loss [−0.0004, 0.0017] versus the market alone. In the
in-sample encompassing regression the model coefficient is 0.15 against 0.87 for the
market (likelihood-ratio p = 0.10). No single feature (fatigue, rest, serve/return, age,
etc.) significantly explains the market's errors after Bonferroni correction.

**3. When is the market beatable?** On 1,897 events with quotes at every horizon, the gap
(model − market) grows from **+0.008 [0.002, 0.014] at T−24h** to +0.010 at T−6h and T−1h,
and to +0.017 at T. Kalshi absorbs information in the final hours (late news, physical
condition, smart money). Our public-data model is closest to the market a day out.

**4. Trading at real quotes** (1 contract, Kalshi fee 0.07·P·(1−P), held to settlement):

* Taker, buying whenever model − ask > θ: every model loses at θ ≤ 0.04 (ensemble
  −1.1¢ to −1.4¢ per contract; Elo −2.6¢ to −3.1¢, significant). At θ = 0.08–0.10 the
  ensemble shows +1.4¢ to +1.7¢, but the CIs include 0 and this is the best of many thresholds.
* Market making on the real tape (last 6 h before the start, size 10, |inventory| ≤ 100):

| quoting around | half-spread 2¢: $ / event [95% CI] | contracts traded / event | \|final inventory\| |
|---|---|---|---|
| Kalshi mid ("market MM") | −0.08 [−0.18, 0.02] | 13 | 2 |
| our model | +0.50 [−0.19, 1.19] | 36 | 30 |
| market+model blend | +0.08 [−0.10, 0.26] | 15 | 5 |

Quoting around the mid roughly breaks even: spread capture is offset by adverse
selection. The model MM's higher mean comes from carrying a directional inventory (its
disagreement with the market), not from better market making, and it is not significant.

**5. In-play efficiency** (35k snapshots, 4,675 events): Kalshi's in-play prices are well
calibrated (coefficient on logit(mid) = 1.02 [0.96, 1.08]), and the 5-minute price change
has no predictive power beyond the current price (0.06 [−0.00, 0.13]). Fading 5-minute
moves loses −2¢ to −3¢ per contract (significant); following them is about −1¢ (n.s.).
At 1-minute resolution there is no over-reaction to exploit.

## What this means for the project

1. **The honest headline:** using public data and standard ML (including a neural net),
   we could not beat Kalshi's pre-match ATP prices. Over 4,500 real markets, Kalshi beats
   Elo by 0.031 log-loss and our best model by 0.013, and the model adds no significant
   information on top of the market. With leakage-checked, real-quote trading
   backtests, that is a substantive and defensible result, and much stronger
   evidence than M2's 45-match Paris simulation.
2. **A bigger DNN is not the next step.** The ML models already agree within 0.002, so any
   remaining edge has to come from new information or from speed:
   * **Latency in play.** The only source of in-play edge is reacting to a point before
     the market does, which needs a timestamped point feed. That is the "score
     availability" step the plan assumed. If the team can get one (official live-score
     API or scraped live-scoring timestamps), our in-play Markov model can be tested
     properly against the Kalshi tape.
   * **Earlier horizons.** The model is closest to the market a day out. Testing quotes
     posted at market open (thinner markets) is the most promising pre-match angle.
   * **Information the market lacks.** Examples: Match Charting shot-level tendencies,
     travel and time-zone changes, schedule and court conditions. Each new feature can be
     checked cheaply with `market_residual_features.csv`'s test (does it explain y − mid?).
3. **Market making as a business, not a forecast.** For an MM the question is spread capture
   versus adverse selection on the real tape (here ≈ 0), and how the result depends on
   quote width, inventory limits and the Kalshi maker fee (`maker_fee_rate`). That can be
   studied with this simulator without beating the market's forecast.

Where these were followed up (table below): latency in play → ws2; earlier horizons → ws3, ws6,
ws13; information the market lacks → ws1, ws4, ws7, ws8, ws15, ws16, ws18, ws19; bigger or
per-player models → ws5, ws9, ws10, ws11; market making as a business → ws3, ws20, ws21.

## Workstreams (2026-12-06 → 2026-12-17)

These follow up on the next steps above. Details are in each folder's README. ws1–ws3 are
shared; ws4–ws11 are Lucy's; ws12–ws21 are Emma's (renumbered on 2026-12-17 from ws4–ws13 so the
two sets don't clash).

| | Question | Answer |
|---|---|---|
| [ws1_news](ws1_news/README.md) | Do news signals extracted by an LLM (injury, withdrawal, fatigue, form) beat Kalshi pre-match? | **No.** 4,678 timestamped articles from 2 outlets; hand-extracted LLM signals on a 200-event pilot, regex signals on all 4,538 events; 1,452 events settled after the extractor's knowledge cutoff. No signal explains the market's errors after Bonferroni correction; stacking is +0.002 log-loss [−0.001, 0.004] (n.s.) on the clean set and +0.004 [0.001, 0.006] (worse) on all events; news-driven taker rules lose or break even. The market barely moves between publication and T, so it had already priced the news. |
| [ws2_inplay](ws2_inplay/README.md) | Can points be timed against Kalshi's tape, and does the in-play domain model beat Kalshi? | **Timing: yes. Model: no.** 262 matches (Paris 2026 + 217 charted 2025–26 matches) aligned with a model-independent fit. Synthetic test: median error 1 min. Real data: match length within 2.0 min of official. Domain model vs mid: +0.014 log-loss [−0.009, 0.036]; it adds nothing beyond the market (encompassing coefficient 0.29 [−0.29, 0.84]) and shows no lead over Kalshi once the score is delayed 1–2 min. A real latency edge needs a timestamped live score feed. |
| [ws3_mm](ws3_mm/README.md) | Does the model help a market maker trading on the real tape? | **Only early, as a filter.** Mid-quoting earns about 3¢ of spread per contract but loses about 4¢ to adverse selection. T−24h → T−6h, test period: pulling quotes the model says are mispriced by > 4¢ beats mid-quoting by **+$0.60 per event [0.38, 0.82]**, robust to fill model and maker fee. Early prices drift about a third of the way toward the model (slope 0.36 [0.29, 0.43]). Not significant in the last 6 h. |
| [ws4_bluesky](ws4_bluesky/README.md) | Does Bluesky chatter carry information Kalshi hasn't priced? | **Not with keyword signals.** 96k pre-match posts on 3,583 of the 4,538 events (T−48h → T−60 min). Attention and injury-keyword signals add nothing to Kalshi's price, don't lead its moves, and don't help a market maker. Most injury-keyword posts turn out not to be about the player's current fitness (followed up with an LLM in ws8). |
| [ws5_pretrain](ws5_pretrain/PLAN.md) | Does a small transformer pretrained on tennis match sequences (ideas from SWE-PreTrain) beat the ensemble? | **No.** Best run on 2024: log-loss 0.619 vs the ensemble's 0.597 (and vs Elo 0.620); a cross-fit blend with the ensemble adds nothing (−0.0000 [−0.0005, +0.0004]). |
| [ws6_early_news](ws6_early_news/README.md) | Do news and Bluesky signals help at T−24h, where the model's only edge is? | **No usable edge.** Three attention signals predict a tiny drift (+0.2¢ per SD), but no signal explains the outcome beyond the T−24h price, and adding either source to ws3's filter doesn't help (−$0.02 to −$0.03 per event). Side finding: ws3's drift slope comes mostly from wide-spread books; its market-maker gain holds on tight books (+$0.36 [+0.08, +0.65]). |
| [ws7_conditions](ws7_conditions/README.md) | Do venue heat and schedule-based fatigue explain Kalshi's errors? | **No.** No feature comes close to Bonferroni (every p > 0.23); every market + feature stack is worse than the market. A player's "heat response" is barely a stable trait (split-half correlation 0.04). |
| [ws8_llm_classify](ws8_llm_classify/README.md) | Do LLM labels (gpt-5.4-mini, validated against reference labels) of news and Bluesky posts beat the keyword signals? | **No.** Labels agree with references (κ ≈ 0.7 on bad news), but nothing survives Bonferroni; the strongest result runs opposite to the injury hypothesis. No gain in log-loss or for the early market maker. |
| [ws9_player_finetune](ws9_player_finetune/README.md) | Does per-player fine-tuning (L2-SP adjustments for level, surface, opponent type, ...) on top of the ensemble help? | **No.** Fine-tuned vs ensemble on 4,853 Kalshi events: +0.0001 log-loss [−0.0004, +0.0006]. Player patterns aren't stable over time (split-half correlations 0.22 or lower). |
| [ws10_player_nets](ws10_player_nets/README.md) | Josh's serve network ported to ATP, fine-tuned and belief-tuned for 8 men (Sinner, Alcaraz, Djokovic, ...). | **Tuning overfits.** It beats Kalshi on the tuning matches for all 8 (in play −0.023 Brier), but not on test (+0.017 [−0.007, +0.043]); pre-match with all beliefs tuned it is significantly worse (+0.022 [+0.006, +0.037]). Untuned is level with Kalshi. Holds the ATP port of `tennis_kalshi` and the pretrained network used by ws11 and ws20. |
| [ws11_tour_finetune](ws11_tour_finetune/README.md) | The serve network across every player in 2,822 Kalshi events (293 players), with and without fine-tuning. | **Fine-tuning has no effect; both lose to Kalshi.** Brier 0.2163 with and without (difference −0.0000 [−0.0008, +0.0008]) vs Kalshi 0.2056. As ws3's early-window filter it beats the baseline by +$0.43 per event after fees [+0.22, +0.66] (test, 1,975 events). |
| [ws12_odds](ws12_odds/README.md) | Is Kalshi as good as another large prediction market (Polymarket) on the same matches, and can a Kalshi trader profit from the gap? | **Equal, and no.** 4,108 shared matches, 100% winner agreement. Polymarket vs Kalshi at T: −0.0006 log-loss [−0.0026, +0.0013]; an out-of-sample stack of both is no better than Kalshi. Kalshi leads: within 2 h Polymarket closes 53% of a disagreement, Kalshi 23%. Trading Kalshi's real quotes on Polymarket's signal loses 3–5¢ per contract; liquid-market variants are not significant. Polymarket's schedule also confirms M3's T (median 1.7 min before scheduled start). |
| [ws13_thin](ws13_thin/README.md) | Are thinner markets easier? Our model vs Polymarket on Challenger matches. | **No at match start; briefly yes a day out.** 5,524 Challenger matches (99.8% winner agreement). At start, Polymarket beats the model by 0.023 log-loss [0.018, 0.028], wider than on the ATP tour, and trading the gap loses. A day out the model ties the price, and the price then closes 39% of the gap (cf. 36% on Kalshi). An early-trade rule on active markets shows +4.8¢ per contract [+1.6, +8.1] at an assumed 1¢ half-spread, but it fell from +18¢ (Q1 2026) to ≈ +2¢ (Q3–Q4, n.s.), and only 6% of Challenger books a day out have a spread ≤ 4¢. |
| [ws14_agent](ws14_agent/README.md) | Can an AI agent auto-build a model that beats *thin* Kalshi markets after costs? (Pilot on 48 daily-temperature series, pre-registered.) | **It ties, it doesn't win.** 8 Claude agents built time-locked, audited, reproducible forecasters in about 10 min each. On 13k thin test markets: agent − mid = +0.0001 log-loss [−0.0017, +0.0019]; taker after fee −0.1¢ [−3.2, +3.0]. Liquid markets beat the agent (+0.0067). Thin prices are miscalibrated in the tails (no-info recalibration −0.0017, significant), but that can't be traded. Exploratory: an edge appears in a series' first weeks and at the evening-before horizon, then decays. |
| [ws15_weather](ws15_weather/README.md) | Does the market price Melbourne weather at the 2026 Australian Open (heat, wind, humidity, sun)? | **No detectable effect.** 221 Polymarket + 195 Kalshi men's matches, hourly Open-Meteo weather over each match (day-before forecast and observed). No weather variable or player × weather interaction (wind × serve gap, heat × age gap) changes how the price predicts the winner; all CIs include 0 and nothing improves leave-one-day-out log-loss. Power is limited (~16 match days, unknown roof use). An early heat 'effect' was an artifact of Polymarket's placeholder start times. |
| [ws16_edges](ws16_edges/README.md) | TA feedback: does tennis knowledge or data others wouldn't use (recovery in hours from Kalshi close times, Kalshi crowd biases, schedule/motivation/travel, surface and court-speed conditions) explain Kalshi's errors? | **No.** 24 pre-registered tests on 4,538 events; none significant after Bonferroni. Prices are calibrated (slope 0.992), and stars, Americans and recent upsets are priced correctly. Strongest lead: players who finished 22:00–05:00 local and were back within 36 h won 37% at a 47% price (n = 134, p = 0.016, not significant after correction). A pre-registered re-test on new WTA (Kalshi) and Challenger (Polymarket) matches did not replicate it: +1.9 pts [−5.4, +9.3], n = 156. The other lead (first match on a new surface, p = 0.047) did not replicate either: +2.1 pts [−1.7, +6.1], n = 479. Every out-of-sample stack is worse than the market (+0.002 to +0.008 log-loss). |
| [ws17_fresh](ws17_fresh/README.md) | Does giving the agents professional inputs (NWS station guidance (MOS) and live ASOS observations, time-locked) let them beat thin markets? (Same design as ws14, pre-registered.) | **No.** Temperature error fell from about 2.3 °F to 1.5–1.7 °F, but on thin markets agent − mid = −0.0001 [−0.0015, +0.0013]; taker +0.5¢ [−3.3, +4.6]; ws17 vs ws14 −0.0003 [−0.0017, +0.0011]. Weather-only agents still trail the mid by +0.038. The thin price already contains the public weather data. |
| [ws18_slam_weather](ws18_slam_weather/README.md) | ws15 with power: do bookmaker odds price weather at all four Slams, 2003–2026? (Pre-registered.) | **No.** 11,443 ATP main-draw matches over 1,201 match days (Kaggle odds, ~Bet365; Open-Meteo day-session weather). Heat d = −0.049 [−0.106, +0.010], wind, gusts and humidity also n.s. after Bonferroni (humidity p = 0.046, wrong sign). Held-out log-loss gain ≈ 0 and no betting rule has ROI above 0. Exploratory lead: Wimbledon heat (p = 0.005 uncorrected, 1 of 16 tests). |
| [ws19_screen](ws19_screen/README.md) | Two-stage screen of 9 brainstormed ideas (milestones, entry cutoffs, layoffs, qualifiers/lucky losers, style matchups, compatriots, letdown, altitude, air quality): stage 1 on bookmaker odds (ATP 2003–2026), stage 2 on Kalshi ATP/WTA + Polymarket Challenger. (Both pre-registered.) | **Bookmaker biases found; none carries over to Kalshi.** Stage 1 (59,663 matches): qualifiers (+), letdown after a big upset or title (−) and altitude acclimatisation (+) pass Benjamini–Hochberg, but none is beatable at a ~5 % margin. Stage 2 (13,786 events): already played at the event +0.062 [−0.036, +0.162] (inconclusive, same direction); letdown flips sign (fails); altitude uninformative (40 active). Kalshi taker rule with fixed stage-1 coefficients: −1.5¢ per contract [−3.7, +0.5]. |
| [ws20_mm_general](ws20_mm_general/README.md) | Is ws3's market-making edge tennis-specific, and does it need our model? | **Mechanism general; model matters.** Kalshi weather prices drift toward the ws14/ws17 agents' forecasts (+6 h slope 0.24 [0.18, 0.30], 0.22 controlling for a price-only placebo; tennis 0.34). In ws3's simulator (test period, 2,782 events) the early filter earns +$0.39/event with our ensemble, +$0.13 with plain Elo (−0.26 [−0.48, −0.04] vs ensemble), −$0.06 with a random-direction or price-only filter, and −$0.22 for plain mid-quoting. Josh's serve NN (Lucy's ws11) in the same filter: +$0.51/event over the baseline on the 1,950 events it covers (ensemble +$0.61; difference not significant). |
| [ws21_forward](ws21_forward/README.md) | Does ws3's filter keep beating mid-quoting on events that settle after the test was frozen? (Pre-registered, hash-locked code.) | **Pending.** Protocol frozen 2026-12-09; the 2027 season starts around 2026-12-29 and the first formal look is 2027-04-01. Dry run on pre-freeze events (includes ws3's training period, so optimistic): +$0.64 per event [+0.47, +0.85]. |

**Overall finding.** Kalshi's final pre-match and in-play prices incorporate everything we
could add: richer stats, ML models (including Josh's serve network, fine-tuned per player or not),
news and social-media text read by keyword or by LLM, weather and schedule conditions, and
point-level in-play modelling, and they match the other large prediction market (Polymarket)
on the same matches. Our one
measurable edge is **early**: a day before the match, Kalshi's price is less complete, and
our public-data model predicts part of its later move. A market maker can monetise that
modestly by not quoting into the drift. This matches the horizon result in section 3 above. The
edge holds with either forecaster (ensemble or serve network), shrinks with plain Elo and vanishes with a
random one (ws20), and is concentrated 48 → 12 h before the match (ws3, finer windows).

## Explicit early drift trade (2026-12-06)

`M3/scripts/run_drift_trade.py` tests the market maker's early edge as a plain bet. At T − 24 h,
if the model is above the ask by more than a threshold, buy YES at the ask; if it is below the
bid, sell YES at the bid. One contract, with Kalshi's taker fee 0.07·P·(1−P) on every leg. The
threshold is chosen on events settled before 2026-03-01; the table reports events settled after
(1,934 events have a book at both T − 24 h and T − 6 h; 1,431 of them in the test period).

| exit (threshold chosen on train) | trades | ¢ per contract, test |
|---|---|---|
| close at T − 6 h | 599 | **−3.8 [−4.0, −3.5]** |
| close at T | 905 | **−4.0 [−4.4, −3.6]** |
| hold to settlement | 225 | +2.8 [−3.2, +8.9] (not significant; best of 6 thresholds on train) |
| *frictionless: mid at T − 24 h → mid at T − 6 h, no fees* | 599 | *+0.47 [0.20, 0.73]* |

The drift is real (about half a cent per contract before costs), but crossing the spread twice
plus two taker fees costs about 4¢, so betting on it loses. Holding to settlement isn't
significant either way, consistent with the model being no better than the T − 24 h price at
predicting the winner (section 3). The edge exists only for a **market maker**, who earns the
spread instead of paying it and uses the model to avoid quotes about to be run over
(ws3_mm: +$0.60 per match over plain mid quoting).

## Hyperparameter tuning on a 2024 validation year (2026-12-06)

The original settings were chosen by hand and never tuned. To check whether that explains the
gap to Kalshi, `M3/scripts/tune_2024.py` tunes them with a proper split:

| split | dates | used for |
|---|---|---|
| train | 2016-01 → 2023-12-24 | fitting |
| validation | 2024 (4,189 tour-level and qualifying matches; no Kalshi data exists yet) | choosing settings |
| test | the Kalshi events, 2025-06 → 2026-11 | scored **once**, after tuning (`M3/scripts/run_tuned.py`) |

* Stage 1: random search over the rating settings (Elo K-factor scale and decay, surface-Elo
  blend, serve/return update rate, serve baseline, form weight); 24 random configurations plus
  the original, scored on validation log-loss.
* Stage 2: grid over the logistic, GBM and MLP settings (41 configurations).
* Chosen (`M3/results/tuning/tuned_params.json`): faster Elo (K ≈ 390/(n+5)^0.54 vs 250/(n+5)^0.4),
  slower serve/return updates (0.06 vs 0.12), heavier form weight, logistic C = 3, GBM with 31
  leaves and ≥ 500 samples per leaf, MLP with weight decay 0.1.

| | tuned − original ensemble (log-loss) |
|---|---|
| validation 2024 | **−0.0034 [−0.0053, −0.0016]** (optimistic: best of about 66 configurations) |
| Kalshi test | −0.0002 [−0.0017, +0.0015] (no change) |
| tuned ensemble vs Kalshi mid | +0.0124 [0.0075, 0.0175] (original: +0.0126) |
| tuned Kalshi + model stack vs Kalshi | +0.0008 [−0.0002, 0.0017] (original: +0.0007) |

Tuning bought a small gain on validation that did not carry over to the Kalshi period, and the
gap to the market is unchanged. Under-tuning is not why we lose to Kalshi.

## Caveats

* The fill model assumes we would have been filled whenever a real trade printed through
  our price (or at our price when we were alone at the best price). It ignores queue
  position and how our presence would change other traders' behaviour, and candles only
  show each minute's min/max trade price.
* T relies on TML durations and on settlement following the match end. The pre/post
  volatility check supports it, but individual events can be off.
* One market per event (alphabetical ticker); the two sides of an event are near mirror images.
* Fees are approximated per contract, without Kalshi's per-order rounding up to the cent.
