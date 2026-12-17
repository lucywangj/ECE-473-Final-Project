# WS13: thin markets — our model vs Polymarket on Challenger matches

**Question.** M3 and ws12 found that the liquid ATP markets (Kalshi, Polymarket) are hard to beat.
Edges are more plausible where few sophisticated traders price. Polymarket also lists
**Challenger** matches (the tier below the ATP tour), with less trading and many
lesser-known players. TennisMyLife covers those matches, so our model can price them. Does
it beat Polymarket there?

**Short answer.**
* **Just before the match: no, and the gap is wider than on the ATP tour.** On 5,524 Challenger
  matches, Polymarket beats our ensemble by **0.023 log-loss [0.018, 0.028]** (ATP vs Kalshi:
  0.013). The model adds nothing beyond the price (encompassing weight −0.08, p = 0.35;
  out-of-sample stack +0.0004 [−0.0008, +0.0016]). Trading on the gap loses money at every
  cost assumption.
* **A day before the match: the model ties the market, and the price moves toward it.** At
  D−24h the gap is +0.007 [−0.001, +0.015]. Between D−24h and D, Polymarket's price
  closes **39%** of the gap to the model. That is the same pattern ws3 found on Kalshi (36%).
* **The early edge is real on paper but small, shrinking, and mostly untradable.** Among markets
  whose price was moving 24 h out, buying when the model disagrees by more than 6¢ earns
  +4.8¢ per contract [+1.6, +8.1] at an assumed 1¢ half-spread and no fee. But:
  (1) it decays from +18¢ in Q1 2026 to about +2¢ in Q3–Q4 2026, and the second half alone is
  not significant; (2) a live snapshot shows only **6%** of Challenger books a day before start
  have a spread ≤ 4¢ (median spread 90¢, median volume $0); (3) the filter and threshold were
  chosen after looking at the data.

So the thin markets are not easier to beat at the start of the match. Our model is a worse
Challenger forecaster than the crowd, probably because the crowd has information our data
lacks for lower-ranked players. The early inefficiency mirrors ws3's Kalshi result and appears to
have been arbitraged away as these markets matured during 2026.

## Data

| item | |
|---|---|
| matches | TennisMyLife Challenger (`level == "C"`) main-draw matches since 2025-06: 10,826. |
| joined | 5,540 to a Polymarket singles moneyline (same two players, scheduled start within the tournament week, nearest date; one market per match, highest volume). **Winner agreement 99.8%**; the 11 disagreements are dropped. 5,524 have a Polymarket price at D. |
| Polymarket volume | median $66k per match, but most of it trades in play. Pre-match books are thin (below). The ATP matches in ws12 have a median of $197k. |
| model | the M3 models and monthly walk-forward refits, unchanged (`predict.py`). Challenger matches were already in M3's training data. |
| price | Polymarket 1-minute price history (`fetch_history.py`), used only as known at t−1 min and at most 60 min old. |
| decision time | **D = Polymarket scheduled start − 15 min.** Check: the median absolute price path is 0.01 over the 30 min before D and 0.65 over 15–45 min after the scheduled start, so D is pre-match. |
| live spreads | `results/live_spread_snapshot.csv`: a 2026-12-06 snapshot of every open tennis moneyline starting within 48 h (best bid/ask, volume). Used to set the cost grid. |

ITF events (M15/M25/W15…), the thinnest Polymarket tennis markets, are not in TennisMyLife, so they
could not be tested.

## Results (`results/`)

### 1. Accuracy at D (`scores.csv`)

| forecast | log-loss | Δ vs Polymarket [95% CI] |
|---|---|---|
| Polymarket | 0.6037 | — |
| Elo | 0.6477 | +0.044 [0.037, 0.052] |
| logistic, all features | 0.6272 | +0.024 [0.018, 0.029] |
| GBM / MLP | 0.628 | +0.025 |
| ensemble | 0.6268 | +0.023 [0.018, 0.028] |

By Polymarket volume tercile, the ensemble trails by +0.037 (thin), +0.026 (mid) and +0.006
[−0.004, +0.016] (thick). The model does *best* where the market is most liquid. That's the
opposite of the thin-markets hypothesis: the low-volume markets are the obscure matches where
our data is weakest. By surface: clay +0.015, hard +0.033.

### 2. Horizons (`horizons.csv`) and drift

| price taken at | n | Polymarket log-loss | ensemble − Polymarket [CI] |
|---|---|---|---|
| D−24h | 2,820 | 0.6296 | +0.007 [−0.001, +0.015] |
| D−6h | 5,468 | 0.6059 | +0.021 [0.016, 0.026] |
| D | 5,524 | 0.6037 | +0.023 [0.018, 0.028] |

From D−24h to D the price closes 39% of the gap to the model. Only half the markets have a price a
day out at all.

### 3. Trading (`trading.csv`, `early_active_stability.csv`)

One contract at the Polymarket price plus an assumed half-spread h (0.5–3¢), optionally with a
Kalshi-style fee (7%·P·(1−P)), held to settlement.

* **At D:** the ensemble loses at every threshold and cost (best case −0.8¢ at h = 0.5¢, no fee).
  The out-of-sample stack is ≈ 0 at h ≤ 1¢ (n.s.).
* **At D−24h, all markets with a price:** +1.5¢ to +4.5¢ at h = 0.5¢ with no fee, significant
  only at θ = 0.06 and 0.10. With the fee, nothing is significant.
* **At D−24h, markets whose price changed ≥ 3 times in the preceding 2 h** (filter chosen after
  looking; θ = 0.06, n = 803):

| fee | h | all [CI] | before 2026-07-02 | from 2026-07-02 |
|---|---|---|---|---|
| 0 | 1¢ | +4.8¢ [+1.6, +8.1] | +7.5¢ [+2.9, +12.4] | +2.1¢ [−2.2, +6.7] |
| 0 | 2¢ | +3.8¢ [+0.6, +7.1] | +6.5¢ [+1.9, +11.4] | +1.1¢ [−3.2, +5.7] |
| 7% | 1¢ | +3.2¢ [+0.1, +6.6] | +5.9¢ [+1.3, +10.9] | +0.6¢ [−3.7, +5.2] |

By quarter: Q1 2026 +17.9¢ (n = 108), Q2 +4.1¢, Q3 +1.6¢, Q4 +2.2¢. 68% of these trades back the
underdog.

**How to read it.** Early 2026 Challenger markets on Polymarket were new and mispriced a day
before the match, and a public-data model could pick that up. By mid-2026 the edge was within
noise. It was also never accessible at scale: a day before the start, almost no Challenger
market has a real order book (6% have a spread ≤ 4¢ in our snapshot), so the assumed 1¢
half-spread is optimistic for most of these trades.

## What this adds to M3

* It tests the thin-markets idea directly on 5,500 real markets, and the result is negative at the
  match start: less liquid ≠ less informed.
* It reproduces ws3's main finding on a second venue and tier: the only place a public-data model
  keeps up with the market is early, when the price is still forming, and the market then moves
  toward the model.
* It shows that edge decaying over time, which is what you'd expect if other traders found the
  same thing.

## Reproduce

```bash
python M3/ws13_thin/join.py            # needs M3/cache/features.pkl and data/polymarket/markets.csv (ws12)
python M3/ws13_thin/predict.py         # ~5 min, walk-forward
python M3/ws13_thin/fetch_history.py   # ~15 min, 4 workers, cached
python M3/ws13_thin/evaluate.py        # -> results/*.csv, evaluate_log.txt
```

`early_active_stability.csv` came from a follow-up check run in the session. Its rule is fixed
(≥ 3 price changes in 2 h before D−24h, θ = 0.06, h ∈ {0.5, 1, 2}¢, fee ∈ {0, 7%}).

## Caveats

* No historical Polymarket bid/ask: all trading results depend on the assumed spread. The only
  spread evidence is one live snapshot.
* Polymarket's fee schedule for these markets was not verified. The 7% Kalshi-style fee is a
  conservative alternative, not Polymarket's schedule.
* Depth: pre-match books hold hundreds of dollars, so even a real edge would be worth little per
  match.
* The early-trade filter, threshold and cost were explored on the same data they are reported on.
  The decay by quarter is the most robust part of that result.
* **To settle it properly:** record Challenger order books and model prices live, going forward
  (paper trading), and test the fixed rule on matches that have not happened yet.
