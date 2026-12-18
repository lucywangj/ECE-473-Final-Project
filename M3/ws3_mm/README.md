> **Re-run on corrected data (2026-12-06).** The tables below were written before the Kalshi
> parser fix that restored Oct–Nov 2026 quotes. Every script was re-run on the fixed data; the
> CSVs in `results/` are current and override the numbers in the text where they differ. The
> same strategies were selected on training. Updated headline (test period, 2026-03-01 on):
> * events: 3,892 (train 1,071, test 2,821)
> * early window, model filter vs mid baseline: **+$0.60 per event [+0.38, +0.82]** (filter
>   +0.38 [+0.17, +0.60]; baseline −0.22 [−0.40, −0.05])
> * late window: mid baseline −0.02 [−0.09, 0.06]; filter +0.09 [−0.07, 0.25], not significant
> * drift slope T−24h → T−6h on test: 0.36 [0.29, 0.43] (n = 1,638)
> * **decay (2026-12-09):** the early-window edge shrinks within the test period, from +0.78 (Mar–Jul) to
>   +0.34 (Aug–Nov), a trend of −$0.90/event per year with p = 0.007. The drift slope does not. See
>   "Is the edge decaying?" below.

# Workstream 3: market making on Kalshi's real pre-match ATP tape, with the model as a filter

**Question.** Using Kalshi's real 1-minute trade tape for ATP match markets, can a passive
market maker (MM) make money before the match starts? Does our forecasting model help, not as
the fair price but as a filter that pulls or widens the side of the book that is about to be
adversely selected?

**Short answer.**
* Quoting around the Kalshi mid does not make money. Spread capture (about 3¢ per contract) is
  more than cancelled by adverse selection (−3.5 to −4.5¢ per contract within minutes).
* In the **T−24h to T−6h window** the model filter is significantly better than the mid
  baseline out of sample: **+$0.67 per event [+0.41, +0.95]**. This holds under every fill
  model and fee assumption we tested. The gain does not come from better spread capture.
  Early Kalshi prices drift toward the model over the next hours (the mid closes about 34% of
  the model–mid gap between T−24h and T), and the filter avoids standing on the wrong side of
  that drift.
* In the **last 6 hours** nothing beats the mid baseline significantly. The filter gives
  +$0.13 [−0.04, +0.32].
* The dollar amounts are small, because the simulator trades about 10 contracts a few times per event.

## Setup

| item | choice |
|---|---|
| events | 3,416 matched `KXATPMATCH` events with a valid pre-match book (same filter as `M3/README.md`), restricted to months that have rolling-stack coefficients (≥600 earlier events) |
| split | **train**: settled before 2026-03-01 (1,071 events, 2025-10 to 2026-02). **test**: settled 2026-03-01 or later (2,345 events). All parameters are chosen on train. Test numbers are reported only for the training-selected strategy of each family. |
| windows | `late` = (T−6h, T]. `early` = (T−24h, T−6h]. T is the pre-match decision time from `M3/README.md`. Each window is simulated separately, starting from zero inventory. |
| quoting | Each minute: bid = ⌊fair − h_bid − skew·inv⌋, ask = ⌈fair + h_ask − skew·inv⌉ on the 1¢ grid. The quotes are post-only, so they are clamped so they never cross the previous minute's Kalshi book. Size 10, \|inventory\| ≤ max_inv, and inventory is held to settlement. |
| information | The quote for minute i uses only the Kalshi book at the close of candle i−1, the trailing 60-minute volume through candle i−1, and the pre-match model probability `p_ensemble` (out-of-sample, monthly walk-forward). Fills in minute i come from candle i's real trades. |

### Strategy families (`mmsim.strategy_grid`, 102 configurations per window)

| family | fair value / rule | grid |
|---|---|---|
| (a) baseline | Kalshi mid, skew 0.05¢/contract, max_inv 100 (as in `M3/results/mm_summary.csv`) | h ∈ {1,2,3}¢ |
| (b) model filter | Kalshi mid. If model − mid > d (model says YES is cheap), widen or pull **our ask**. If mid − model > d, widen or pull **our bid**. | h ∈ {1,2,3}, d ∈ {.02,.04,.06,.08}, action ∈ {+1¢, +2¢, pull} |
| (c) blend | σ(a + b·logit(mid) + c·logit(model)), with coefficients fit only on earlier months | h ∈ {1,2,3}, skew ∈ {0,.05,.1} |
| (d) inventory | Kalshi mid, with varied inventory skew and limit | h × skew ∈ {0,.05,.1,.2}¢ × max_inv ∈ {50,100,200} |
| (e) liquidity-aware | half-width = max(h, α·Kalshi half-spread), plus 1¢ when trailing 60-minute volume < V | h ∈ {1,2}, α ∈ {.5,1,1.5}, V ∈ {off,200,1000} |
| ref | model-centred quotes (as in M3) | h ∈ {1,2,3} |

### Fill model and its limits

Candles only give each minute's lowest and highest trade price. Our bid fills (size
min(10, minute volume)) if:

* **strict**: a trade printed strictly below our bid (a trade-through);
* **base** (headline): strict, or a trade printed *at* our bid while our bid was strictly better
  than Kalshi's best bid, so we would have been first in the queue;
* **lenient**: any trade at or below our bid, which assumes front-of-queue priority even when we
  only join the best price. This is an optimistic upper bound.

The ask side is symmetric. Checks: 0 of 20,416 test fills are priced better than the real tape
(no buy below the minute's low, no sell above its high), and 0 quotes cross the Kalshi book.
`run_grid` reproduces the original `simulate_mm` exactly on 96% of sampled events. The rest
differ only at the window's first candle and through the volume cap.

**Limits.**
* About 98% of base fills are trade-throughs. These are mostly cases where the book moved
  through our one-minute-old quote. Our MM reprices once a minute, while real MMs reprice in
  milliseconds, so adverse selection here is that of a *slow* MM. This is pessimistic for
  spread capture.
* The fill model ignores our market impact and queue position, except as described above.
* Inventory is held through the match to settlement. `pnl_mtm_end` (inventory marked at the
  window-end mid) and `pnl_liq_end` (flattened at the window-end bid/ask with the 7% taker fee)
  remove that exposure.
* Fees are per contract, without Kalshi's per-order rounding to the cent.
* T is estimated from the match duration, so the window edges are approximate.

## Results

### Training grid (`results/train_grid.csv`) and selection (`results/selected_strategies.csv`)

Range of training mean $/event across each family's grid (base fill, no fee):

| window | mid (a,d) | filter (b) | blend (c) | liquidity (e) | model-centred |
|---|---|---|---|---|---|
| late | −0.70 … −0.05 | −0.20 … +0.12 | −0.14 … +0.35 | −0.25 … −0.04 | −0.38 … −0.26 |
| early | −0.90 … −0.27 | −0.45 … +0.37 | −0.68 … −0.17 | +0.01 … +0.11 | −0.52 … −0.16 |

No training-selected strategy has a training CI that excludes zero. Selection bias is small.
In both windows the top-5 training strategies have similar test means (early: train +0.33 to
+0.37, test +0.36 to +0.55; late: train +0.08 to +0.35, test +0.09 to +0.25). In the early
window the "pull" filter wins across neighbouring parameter values (d = .02 to .06, h = 1 to 3).

### Headline: TEST period, base fill, no maker fee, $ per event (size-10 quotes)

Differences are paired per event against the baseline (4,000 bootstrap resamples of events).

| window | strategy | selected params | $/event [95% CI] | Δ vs baseline [95% CI] | contracts/event | \|final inv\| |
|---|---|---|---|---|---|---|
| late | (a) baseline mid | `mid\|h3\|sk0.05\|inv100` | −0.02 [−0.11, +0.06] | — | 6.4 | 1.0 |
| late | (b) model filter | `d0.02-pull, h2` | +0.11 [−0.08, +0.29] | +0.13 [−0.04, +0.32] | 4.0 | 2.3 |
| late | (c) blend | `blend\|h2\|sk0` | +0.22 [−0.24, +0.68] | +0.25 [−0.21, +0.71] | 13.6 | 8.8 |
| late | (d) skew/inventory | `mid\|h3\|sk0.2` | −0.04 [−0.10, +0.02] | −0.02 [−0.07, +0.04] | 7.1 | 0.6 |
| late | (e) liquidity | `h2, α=1, V=200` | −0.04 [−0.14, +0.05] | −0.02 [−0.09, +0.05] | 10.7 | 1.4 |
| late | ref: model-centred | `model\|h3` | +0.91 [+0.09, +1.74] | +0.93 [+0.12, +1.76] | 28.7 | 25.4 |
| early | (a) baseline mid | `mid\|h3\|sk0.05\|inv100` | **−0.24 [−0.46, −0.04]** | — | 13.0 | 3.9 |
| early | (b) model filter | `d0.04-pull, h2` | **+0.43 [+0.16, +0.70]** | **+0.67 [+0.41, +0.95]** | 8.6 | 4.1 |
| early | (c) blend | `blend\|h3\|sk0` | +0.16 [−0.20, +0.51] | +0.40 [+0.10, +0.70] | 11.7 | 6.0 |
| early | (d) skew/inventory | `mid\|h3\|inv50` | −0.24 [−0.43, −0.06] | +0.00 [−0.05, +0.05] | 12.6 | 3.7 |
| early | (e) liquidity | `h2, α=1, V=1000` | +0.00 [−0.09, +0.09] | +0.25 [+0.08, +0.42] | 12.4 | 1.5 |
| early | ref: model-centred | `model\|h3` | +1.39 [+0.60, +2.19] | +1.64 [+0.83, +2.41] | 29.3 | 23.2 |

The model-centred reference is not a market maker. It holds about 25 contracts of
directional inventory per event, and its per-event standard deviation is about $20. Its
gains come from settlement, not from the quoting. In the late window its mark-to-mid PnL at T
is −0.05 [−0.20, +0.08], and flattened at T it is −0.62 [−0.77, −0.48].

### Removing the hold-to-settlement exposure (`results/test_alt_pnl_defs.csv`)

| window | strategy | mark-to-mid at window end | flatten as taker at window end |
|---|---|---|---|
| late | baseline | −0.04 [−0.07, −0.01] | −0.06 [−0.09, −0.03] |
| late | model filter | +0.03 [−0.05, +0.11] (Δ +0.07 [−0.02, +0.16]) | −0.02 [−0.10, +0.06] |
| early | baseline | −0.16 [−0.23, −0.09] | −0.24 [−0.32, −0.17] |
| early | model filter | **+0.33 [+0.23, +0.44]** (Δ +0.49 [+0.37, +0.63]) | **+0.24 [+0.15, +0.35]** |
| early | liquidity | −0.00 [−0.04, +0.04] (Δ +0.16 [+0.11, +0.22]) | −0.03 [−0.07, +0.01] |

The early-window filter result survives when every position is closed at T−6h, paying the
spread plus the taker fee. Its CI is tight because the noise from the match outcome is gone.

### Sensitivity: fill model × maker fee (`results/test_sensitivity_fill_fee.csv`, `test_reselected_per_assumption.csv`)

Test $/event for the strategies selected under base fill / no fee:

| window | strategy | strict, 0 fee | base, 0 fee | base, maker fee | lenient, 0 fee | lenient, maker fee |
|---|---|---|---|---|---|---|
| late | baseline | −0.03 | −0.02 | −0.05 | +0.08 | +0.04 |
| late | model filter | +0.10 | +0.11 | +0.09 | +0.27 | +0.24 |
| early | baseline | −0.25 | −0.24 | −0.29 | −0.15 | −0.22 |
| early | model filter | +0.43 | +0.43 | +0.40 | +0.62 | +0.57 |

* **Strict and base fills are nearly identical**, because almost all base fills are
  trade-throughs. The maker fee (0.0175·P·(1−P)) costs about 2–5¢ per event and flips none of
  the headline conclusions.
* **The lenient fill can flip the sign.** If we re-select on training under lenient fills, the
  plain mid MM in the late window becomes +0.48 [+0.31, +0.65] and the liquidity-aware MM +0.67
  [+0.45, +0.88]. The entire profit comes from assuming that we are filled at the back of the
  queue whenever a trade prints at our price. With the maker fee the mid MM drops back to
  +0.00 [−0.06, +0.06]. **A positive plain-MM PnL here is a queue-priority assumption, not an
  edge.**
* The early-window filter's advantage over the baseline is about +0.67 to +0.79 under all six
  fill × fee combinations.

### Where the PnL comes from (`results/test_decomposition.csv`)

The table shows ¢ per contract, test period, base fill, with 95% CIs clustered by event. For
each fill (s = +1 buy, −1 sell; m0 = Kalshi mid when we quoted):

* spread = s·(m0 − price);
* AS_h = s·(mid at h minutes after the fill − m0), capped at the window end;
* inv risk = s·(settlement − window-end mid);
* total PnL = spread + AS_end + inv risk.

| window | strategy | spread | AS 1m | AS 5m | AS 30m | AS end | inv risk | total |
|---|---|---|---|---|---|---|---|---|
| late | baseline | +3.11 | −3.68 | −3.91 | −3.89 | −3.68 | +0.19 [−1.2, 1.5] | −0.37 [−1.8, 1.0] |
| late | model filter | +2.62 | −3.04 | −3.29 | −2.60 | −1.81 | +1.81 [−2.2, 6.1] | +2.61 [−2.0, 7.1] |
| late | liquidity | +2.18 | −2.67 | −2.74 | −2.85 | −2.70 | +0.12 | −0.40 |
| early | baseline | +3.28 | −3.47 | −3.66 | −4.18 | −4.51 [−5.2, −4.0] | −0.65 | −1.88 [−3.6, −0.3] |
| early | model filter | +2.51 | −2.09 | −1.73 | −0.92 | **+1.28 [+0.4, +2.1]** | +1.16 | **+4.96 [+2.0, +7.8]** |
| early | liquidity | +3.01 | −2.99 | −2.93 | −3.00 | −3.01 | +0.02 | +0.02 |

* **Mid-centred MM.** It earns about 3.1¢ of spread per contract and loses about 3.7¢ to
  adverse selection within one minute. The loss barely changes after that. The fills are
  stale-quote pick-offs: the book moves through our one-minute-old quote. A wider quote (h = 3
  is selected on training in both windows) or a liquidity-aware width lowers both terms
  together, and nothing gets the net above zero.
* **Model filter.** Short-horizon (1-minute) adverse selection is 0.6¢ (late) to 1.4¢ (early)
  smaller per contract than for the baseline. The larger difference comes over hours. In the early window, the baseline's
  fills are worth −4.5¢ by T−6h and the filter's are worth +1.3¢. The trades the model flags
  are the ones on the wrong side of the slow drift of the price toward the model's value. The
  model therefore works as an adverse-selection filter on a time scale of hours, not minutes.
* **Inventory skew and limits (d)** change the tails only: the per-event SD falls from 2.1 to
  1.5 in the late window. The mean does not move (Δ ≈ 0).

### Independent check of the drift (`drift_check.py`, `results/drift_check*.csv`)

We regress the mid's change on (model − mid) with no intercept, using as-of book mids and no
simulator:

| start → end | train slope [95% CI] | test slope [95% CI] |
|---|---|---|
| T−24h → T−6h | 0.60 [0.48, 0.70] (n=442) | **0.34 [0.26, 0.42]** (n=1,410) |
| T−12h → T−6h | 0.35 [0.25, 0.44] | 0.17 [0.12, 0.22] |
| T−12h → T, high-liquidity third | 0.16 [0.03, 0.30] | 0.05 [−0.01, 0.11] |
| T → settlement (y − mid_T) | −0.03 [−0.31, 0.27] | 0.27 [0.06, 0.48] |

* Early Kalshi prices move a third of the way toward the model before the match. The effect
  is weaker in 2026 than in 2025 and in liquid markets.
* The slope is the same for matches where neither player had yet played at the tournament: 0.29
  [0.17, 0.41] on test. So the drift is not explained by in-tournament features (previous-match
  length and similar) that might not be public at T−24h.
* At T the market has absorbed the model. The T→settlement slope has opposite signs in train
  and test, and the M3 stacking test is not significant. This is why the late-window
  model-centred and filter "gains" that rely on settlement should be treated as noise.

### Is the edge decaying? (`decay_check.py`, `results/decay_check.csv`, added 2026-12-09)

Early window, selected filter minus selected baseline, base fill, no fee. CIs come from a
tournament-edition cluster bootstrap (4,000 resamples). The drift slope is the no-intercept OLS of
mid(T−6h) − mid(T−24h) on model − mid(T−24h).

| quarter | period | events | filter − baseline, $/event [95% CI] | drift slope [95% CI] |
|---|---|---|---|---|
| 2025 Q4 | train | 364 | +0.80 [+0.41, +1.29] | 0.86 [0.67, 1.06] (n=65) |
| 2026 Q1 | mixed | 992 | +0.57 [+0.17, +1.10] | 0.50 [0.36, 0.67] |
| 2026 Q2 | test | 1,040 | +0.92 [+0.52, +1.50] | 0.23 [0.12, 0.42] |
| 2026 Q3 | test | 950 | +0.51 [+0.18, +0.91] | 0.39 [0.24, 0.56] |
| 2026 Q4 (Oct–Nov) | test | 489 | +0.21 [−0.08, +0.50] | 0.45 [0.20, 0.72] |

Trend tests use the test period only, because the training months are where the strategies
were selected and are biased upward:

* **Filter − baseline falls by −$0.90/event per year [−1.80, −0.16]** (one-sided p = 0.007).
  Mar–Jul 2026: +0.78 [+0.52, +1.14]. Aug–Nov 2026: +0.34 [+0.09, +0.64]. The edge is still positive
  in the later half, but at less than half the size.
* **The drift slope has no trend within the test period**: +0.11/year [−0.40, +0.70]. Its fall from 0.86 to
  about 0.3–0.45 happened between late 2025 and early 2026.
* So the recent shrinkage is **not** a weaker drift. What changed is how often our slow quotes get filled.
  The baseline trades 15–20 contracts per event in Feb–Jul 2026 and 3–5 in Sep–Nov 2026, so there are fewer
  adverse fills for the filter to avoid. Median spreads (1¢) and liquidity did not change. We could
  not determine whether this is real (fewer trade-throughs of a one-minute-old quote) or comes from the
  candle data after Kalshi's 2026-09-29 API format change. Oct–Nov is also the end of the season
  (Paris, the Finals, small indoor events), so seasonality is a further confound.

**Bottom line for the headline.** The out-of-sample result (+$0.60/event on the test period) holds,
but most of it comes from Mar–Jul 2026. Treat the late-2026 size (+$0.2–0.3/event) as the current
estimate. `M3/ws21_forward/` has a frozen protocol for confirming the edge on 2027 events.

### Segments (`results/test_segments.csv`, `results/test_fill_markouts.csv`)

* **Taker side.** The baseline loses more when takers *sell* YES into our bid (late: −10.4¢
  per contract to settlement, versus +7.6¢ when takers buy). The CIs are wide because these
  numbers include the match outcome.
* **Favourite/underdog.** In the early window the baseline loses on fills where the taker
  bought the **underdog**: −10.1¢ [−16.2, −3.9] per contract to settlement, versus +8.1¢ when
  the taker bought the favourite. This fits a favourite–longshot pattern in which underdog
  buyers early in the day are informed rather than noise. The filter mostly removes this loss.
* **Level and liquidity.** The early-filter gain over the baseline is significant at ATP 250
  (+1.18), ATP 500 (+1.26), Masters (+0.46) and qualifying (+0.63). It is not significant at
  Slams (+0.18 [−0.58, 0.96]). By liquidity tercile it is positive in all three: high +1.10 [0.54, 1.70], which has the
  most fills; low +0.49 [0.20, 0.80]; mid +0.34 [0.00, 0.72]. The baseline is worst
  in the least liquid third of the early window (−0.52 [−0.91, −0.17]).
* **Time to start.** Within the late window no time bucket is significantly positive for any
  strategy. In the early window, filter fills made 12–24h out are +6.2¢ [3.2, 9.1] per
  contract to settlement. Those made 6–12h out are −6.6¢ [−14.8, +1.8]; these are few, and
  the CI includes 0.

## Conclusion

1. **Pure market making on Kalshi ATP pre-match markets is roughly zero-sum before fees, and
   slightly negative with the maker fee.** Spread capture (~3¢) is offset by adverse selection
   (~3.5–4.5¢) for a one-minute-latency quoter. Inventory skew, limits and liquidity-aware
   widths change risk, not the mean. The only setting in which plain MM looks profitable is the
   lenient fill model, which assumes queue priority we would not have.
2. **The model does help as a filter, but only early (T−24h to T−6h), and the edge comes from
   predicting slow price drift, not from spread economics.** The training-selected
   filter (pull the side the model says is mispriced by > 4¢) improves on the baseline by
   +$0.67 [+0.41, +0.95] per event on 2,311 test events. It is still +$0.48 when positions are
   flattened at T−6h as a taker. The result holds under strict, base and lenient fills, with
   and without the maker fee, and the drift appears in a simulator-free regression on matches
   with no in-tournament features. **The edge shrank from 2025 to 2026** (drift slope 0.60 to
   0.34), and per event it is small: about 9 contracts, or about 5¢ per contract. It is also
   partly a directional view expressed passively.
3. **In the last six hours the model adds nothing that survives.** No strategy beats the mid
   baseline with a CI that excludes zero, except the directional model-centred reference,
   which relies on a settlement-period signal that reverses between train and test.

## Files

* `mmsim.py`: data preparation, strategies, event-driven simulator (fill models), PnL
  decomposition.
* `run_grid.py`: all 102 strategies × 2 windows × 3 fill models × 3,416 events (about 1 minute
  on 12 processes). Writes `results/grid_per_event.csv.gz` and `results/strategy_grid.csv`, and
  caches the prepared arrays in `cache/events.pkl` (135 MB, regenerable, do not commit).
* `analyze.py`: training selection, test headline, paired CIs, sensitivity, decomposition,
  fill-level markouts and segments. Writes `results/analyze_log.txt` and the CSVs listed
  above, plus `results/test_fills_selected.csv.gz` (per-fill records).
* `drift_check.py`: simulator-free regression of the drift toward the model.

Reproduce: `python M3/ws3_mm/run_grid.py && python M3/ws3_mm/analyze.py && python M3/ws3_mm/drift_check.py`.

## Robustness: finer time windows (2026-12-06, `run_windows.py`)

The 24–6 h / 6–0 h split was a round-number choice. As a check, both early-window strategies
are fixed in advance and run, with no re-tuning, over five finer windows: plain mid quoting
(`mid|h3|sk0.05|inv100`) and the model filter (`mid|h2|sk0.05|inv100|d0.04-pull`). Base fill
model, no maker fee, inventory held to settlement. Test period = settled 2026-03-01 onward.

| window (hours before T) | test events | filter − baseline, $ per event [95% CI] | drift of Kalshi's mid toward the model (slope) |
|---|---|---|---|
| 48 → 24 | 1,638 | **+0.40 [+0.22, +0.58]** | **0.48 [0.37, 0.56]** |
| 24 → 12 | 2,765 | **+0.65 [+0.43, +0.88]** | **0.35 [0.27, 0.42]** |
| 12 → 6 | 2,782 | −0.00 [−0.05, +0.06] | 0.16 [0.11, 0.21] |
| 6 → 2 | 2,808 | +0.01 [−0.05, +0.06] | 0.01 [−0.00, 0.02] |
| 2 → 0 | 2,821 | +0.13 [−0.02, +0.29] | 0.09 [0.02, 0.17] |

How much the price drifts toward the model falls smoothly as the match approaches, and the
market-making gain follows it: significant from 48 to 12 hours out, gone from 12 hours on. The
earlier "24–6 h" result came almost entirely from its first half (24–12 h). The pattern does
not depend on where the window lines are drawn: Kalshi's price is least complete a day or more
before the match and has absorbed what our model knows by about 12 hours out. Caveat: fewer
markets are open 48–24 h ahead (1,638 test events vs about 2,800 later).
