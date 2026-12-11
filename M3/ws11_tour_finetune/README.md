# ws11: Josh's serve network across the whole ATP tour, with and without per-player fine-tuning

**Question.** Josh's method starts from a serve network trained on the whole tour, then fine-tunes it on one
player. Does that fine-tuning make pre-match forecasts better than the same network without it? Does either
version beat Kalshi, or make a market maker money? ws10 tested 8 men with about 30 test matches each, too few
to separate "no effect" from "not enough data". Here every player in about 2,800 Kalshi events is fine-tuned.

**What is reused, unchanged.**
* `ws10_player_nets/src`: the ATP port of Josh's `tennis_kalshi` package.
* `ws10_player_nets/cache/processed/serve_net_pretrained.pt`: the men's serve network, weights frozen 2025-06-17.
* Josh's `fine_tune_x` with `NetSpec()` defaults: monthly cutoff, 12-month half-life, L2-SP strengths, training
  steps chosen on the player's last 10 matches (0 if extra training doesn't help there).
* Josh's `prematch_forecast` with `Beliefs()` defaults: his "untuned" setting.
* ws3's market-making simulator, `ws3_mm/mmsim.py`, and its prepared Kalshi tape, `ws3_mm/cache/events.pkl`.

**Step 2 of Josh's method is not run.** The beliefs search overfit in ws10: best on the tuning matches, worst
on new ones.

## Plan (fixed 2026-12-09, before any forecast was scored or simulated)

**Events.** ws3's 3,892 Kalshi `KXATPMATCH` events with a valid book at T (settled 2025-10-01 to 2026-11-22),
linked to the match's two serve rows. Linking uses Josh's `link_pair` rule: the same pair of players within
8 days of T.
* Josh's network covers main-draw tour matches only, so qualifying matches don't link. A link check before
  scoring found 2,822 linked events, 99% of main-draw events.
* Periods follow ws3: **train** settled before 2026-03-01, **test** from then on.

**Forecasts.** P(the Kalshi YES player wins), for each event:
* **A (baseline):** the pretrained men's network with no fine-tuning.
* **B (fine-tuned):** the same network fine-tuned on the player with `fine_tune_x`, using only his serve rows
  dated before the first of the event's month.

Both use the player's pressure model (`fit_pressure` on charted points before 2025-06-17) and Josh's
pre-match Markov forecast with default beliefs. A and B differ only in the network.

The network is fine-tuned on one target player at a time, so each event is forecast from **both players'
perspectives**: once with the first player as target, once with the second. The two forecasts of
P(YES wins) are averaged.

Nothing is chosen on the outcomes, so every linked event is out of sample for both A and B. The network was
frozen before the first event.

**Forecast tests.** Brier and log loss.
* **F1 (primary):** B − A on all linked events; paired bootstrap over events, 4,000 resamples.
* **F2:** A − Kalshi and B − Kalshi, where Kalshi is the mid at T.
* Robustness:
  * the test period alone,
  * a bootstrap that resamples whole tournaments,
  * events with at least one top-100 player (by number of Kalshi events), the "~100 players" of the original
    proposal.
* Reported alongside: the share of (player, month) fine-tunes that train for 0 steps, where B = A.

**Market-making tests.** ws3's early window (T − 24 h to T − 6 h, base fill model, 1-minute real tape).
* **Model filter:** ws3's filter family of 36 configurations, quoting around the Kalshi mid and pulling or
  widening the side the forecast says is mispriced, with ws3's `p_ensemble` replaced by forecast A or B.
* **Baseline:** ws3's mid family, 36 configurations, with no forecast.
* For each of baseline, filter-A and filter-B, the configuration with the highest mean train PnL is chosen.
  Selection is done separately before and after the maker fee, 0.0175·P(1 − P) per contract.
* Test-period PnL per event, with 95% bootstrap CIs, for:
  * **M1:** filter-A − baseline,
  * **M2:** filter-B − baseline,
  * **M3:** filter-B − filter-A.
* Reported before and after fees. The late window (T − 6 h to T) is secondary.

**Disclosed before scoring.**
* A smoke run on the 3 players with the most events (de Minaur, Zverev, Medvedev; 254 forecasts) was checked
  for sanity: forecasts correlate 0.96 with the Kalshi mid, and fine-tuning moves them by 0.012 on average.
  Their Brier scores were seen: A 0.158, B 0.158, Kalshi 0.158.
* Nothing in the plan or the code was changed after that.

## Reproduce

    .venv/bin/python -I M3/ws11_tour_finetune/forecast.py      # forecasts A and B -> cache/forecasts.csv
    .venv/bin/python -I M3/ws11_tour_finetune/evaluate.py      # scores and the market maker -> results/

## Results (2026-12-09; compute only, no API spend; `results/`)

**Run.** 2,822 linked events (train 847, test 1,975), 293 players.
* Every event was forecast from both players' perspectives.
* Fine-tunes: 1,624 (one per player per month), taking 276 s on 8 cores.
* **60% of fine-tunes trained for 0 steps**, so B = A for those. The median is 0 steps.
* B differs from A by 0.014 on average; a third of events differ by less than 0.001.

**Forecasts** (first minus second; 95% CI by event, then by tournament; `results/forecast_tests.csv`):

| comparison | Brier, all 2,822 | log loss, all | Brier, test 1,975 |
|---|---|---|---|
| **F1: B − A (fine-tuned − not)** | **−0.0000 [−0.0008, +0.0008]** (tournament CI −0.0009, +0.0007) | +0.0002 [−0.0016, +0.0020] | −0.0000 [−0.0010, +0.0010] |
| F2: A − Kalshi | +0.0108 [+0.0066, +0.0148] | +0.0252 [+0.0153, +0.0345] | +0.0108 [+0.0055, +0.0158] |
| F2: B − Kalshi | +0.0107 [+0.0065, +0.0147] | +0.0254 [+0.0156, +0.0346] | +0.0108 [+0.0056, +0.0157] |

Brier scores: A 0.2163, B 0.2163, Kalshi 0.2056. Events with a top-100 player (2,720) give the same result:
B − A −0.0000 [−0.0009, +0.0008].

* **Fine-tuning has no effect, and the interval is tight.** Any gain or loss bigger than 0.0008 Brier is ruled
  out. That is about 8% of the network's gap to Kalshi.
* **The network is significantly worse than Kalshi**, with or without fine-tuning.

**Market maker** (test-period $ per event [95% CI]; configuration chosen on train; `results/mm_tests.csv`,
`results/mm_selected.csv`):

| early window (T − 24 h to T − 6 h) | before fees | after fees |
|---|---|---|
| baseline (mid, no forecast) | −0.087 [−0.259, +0.087] | −0.125 [−0.299, +0.050] |
| filter A | +0.322 [+0.113, +0.547] | +0.302 [+0.094, +0.524] |
| filter B | +0.322 [+0.109, +0.545] | +0.301 [+0.091, +0.525] |
| **M1: filter A − baseline** | **+0.409 [+0.203, +0.635]** | **+0.427 [+0.220, +0.655]** |
| **M2: filter B − baseline** | **+0.408 [+0.201, +0.635]** | **+0.426 [+0.219, +0.656]** |
| M3: filter B − filter A | −0.001 [−0.027, +0.024] | −0.001 [−0.027, +0.024] |

The train-chosen filter is `d0.08-pull`: it stops quoting the side the network says is mispriced by more than
8¢.

**Late window (T − 6 h to T, secondary).** Nothing beats the baseline. Filter B − filter A is
+0.029 [+0.001, +0.062], barely above zero. That's one secondary comparison out of many, so I don't read it as
an effect.

**Conclusions.**
1. Josh's step 1 (per-player fine-tuning) doesn't change pre-match forecasts, on 2,822 events and 293 players.
   For 60% of player-months his own validation rule declines to fine-tune at all.
2. His tour network is about 0.011 Brier behind Kalshi before the match.
3. Even so, as a market-making filter a day out, it beats quoting around the mid by about $0.41 per event,
   both before and after fees, with a CI clear of zero.
   * This matches ws3, which used a different model.
   * The edge comes from where the early Kalshi price will drift, not from forecasting the match better than
     Kalshi.
   * Fine-tuning adds nothing to it.

## Add-on: LLM news signals on top of Josh's network (plan fixed 2026-12-09, before scoring)

**Where the news goes, and why.** The news is not fed into the network and not used in fine-tuning. It is one
adjustment applied **after** the network, on its pre-match forecast, in the same place Josh's beliefs go:

    logit(p_news) = logit(p_network) + β1·d_bad_new + β2·d_recovered + β3·d_mental_neg

* **Not a network input.** The network learns from matches from 2015 to June 2025. The LLM labels (ws8) only
  exist from October 2025, because we labelled only news the LLM could not already know about. The network
  has no training matches with news, so a news input would get a weight of zero.
* **Not per player.** Each player has only about 5 to 17 matches with news, so one upset would flip a
  per-player estimate. That is the same overfitting as the beliefs search.
* **One shared adjustment across all players.** "New injury news lowers a player's chance by x" uses the same
  x for everyone. It is fit on the training months, where a few hundred events carry news.
* A middle ground is not run here: a shared effect plus small per-player deviations pulled toward zero.

**Signals.** ws8's three pre-registered primary signals, each the YES player's count of new labelled items
minus the NO player's:
* `d_bad_new`: new bad-fitness news,
* `d_recovered`: recovered from an injury,
* `d_mental_neg`: negative mental state.

When there is no news the adjustment is 0. There is no intercept, so the adjustment can't recalibrate the
network in other ways.

**Timing.**
* Forecasting tests use news published before T.
* The market maker quotes from T − 24 h, so it uses only news published before **T − 24 h** (ws8's `H24`
  labels). Otherwise the filter would react to news it couldn't have seen yet.
* The β values are fit separately for each horizon.

**Fit.** Maximum likelihood, logistic with logit(p_network) as a fixed offset, on train events (settled before
2026-03-01). The network is A, the plain tour network, which is the primary. B, the fine-tuned network, is
reported as well.

**Tests (test period, Mar – Nov 2026).**
* **N1:** Brier and log loss, network + news (T) − network. Paired bootstrap over events, 4,000 resamples.
* **N2:** the same with news at T − 24 h.
* **N3:** market maker, early window: filter using network + news (T − 24 h) − filter using the network.
  * The configuration is chosen on train for each, and the comparison is reported before and after fees.
  * Fill model: base.

### Add-on results (2026-12-09; no API spend; `results/news/`)

**Coverage.** Events with any news signal: 151 train and 286 test with news at T; 129 train and 235 test with
news at T − 24 h.

**Shared coefficients** (log-odds per item, fit on train; SE in brackets; network A):

| signal | news at T | news at T − 24 h |
|---|---|---|
| `d_bad_new` | −0.003 (0.087) | −0.011 (0.103) |
| `d_recovered` | −0.162 (0.159) | −0.151 (0.195) |
| `d_mental_neg` | +0.472 (0.265) | +0.815 (0.333) |

None is the expected size and sign.
* Bad-fitness news has no effect.
* Negative mental news gets a large **positive** weight. That is the wrong direction, about 2 SE, from a few
  dozen training events.

**Forecasts** (test, 1,975 events; network + news − network; 95% CI):

| | Brier, network A | log loss, network A | Brier, network B |
|---|---|---|---|
| N1: news at T | +0.0015 [−0.0002, +0.0034] | +0.0035 [−0.0007, +0.0082] | +0.0019 [+0.0001, +0.0040] |
| N2: news at T − 24 h | **+0.0025 [+0.0006, +0.0046]** | **+0.0066 [+0.0012, +0.0125]** | +0.0028 [+0.0007, +0.0049] |

Adding the news makes forecasts **worse**, and significantly so with news at T − 24 h. The training-period
weights don't carry over to new events.

**Market maker** (early window, test $ per event):

| | before fees | after fees |
|---|---|---|
| filter: network | +0.322 [+0.113, +0.547] | +0.302 [+0.094, +0.524] |
| filter: network + news (T − 24 h) | +0.330 [+0.110, +0.564] | +0.315 [+0.097, +0.547] |
| **N3: difference** | **+0.007 [−0.073, +0.091]** | **+0.013 [−0.067, +0.097]** |

The news-adjusted filter was chosen on train with a much lower threshold, 2¢ against 8¢, but it ends up in the
same place.

**Conclusion.** A single news adjustment, shared across all players, adds nothing to Josh's network. As a
forecast it hurts, and as a market-making filter it changes nothing. This matches ws8 (news on top of the
Kalshi price) and ws6 (news in M3's filter).
