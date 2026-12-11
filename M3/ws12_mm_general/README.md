# WS12: is the ws3 market-making edge tennis-specific?

**Question.** ws3's one positive dollar result (a slow market maker that pulls quotes our model says are
mispriced beats mid-quoting by +$0.60 per event, T−24h → T−6h) rests on one mechanism: early Kalshi
tennis prices **drift toward the model** over the next hours (slope 0.34). Does the same drift appear
in a completely different Kalshi market?

**Step 1 (this folder so far): a simulator-free drift check on Kalshi temperature markets.**
The ws6/ws9 agents' forecasts are made at a fixed decision time T. We regress the mid's later change on
the forecast's gap from the mid at T.

**Short answer: yes, the mechanism isn't tennis-specific.** Weather bucket prices drift toward the
agents' forecasts at about the same rate as tennis prices drift toward the tennis model. The forecast
keeps most of that power after controlling for the price's own mean reversion. **Step 2** (below) shows
that in tennis the quality of the forecast matters for the dollars: our ensemble earns +$0.40 per
event, plain Elo +$0.13, a random-direction filter −$0.06.

## Data

7,803 temperature bucket markets (1,719 events, 39 series, 97 % thin) in the ws6/ws9 test period
(2026-07-01 → 2026-12-06), with a valid quote at T (bid ≥ 1¢, ask ≤ 99¢, mid 0.03–0.97). Prices are
ws6's hourly candles, as-of the last valid quote. Forecasts are each series' primary agent, frozen
before the test period.

## Results (`results/drift_weather.csv`, `results/drift_log.txt`)

`mid(T+h) − mid(T) = slope · (forecast − mid(T))`, no intercept, CIs from a bootstrap over events.

| horizon | ws9 agents (NWP + MOS + live obs) | ws6 agents (NWP only) | price-only placebo | ws9, controlling for placebo |
|---|---|---|---|---|
| +1 h | 0.05 [0.03, 0.06] | 0.05 [0.04, 0.07] | 0.17 [0.13, 0.22] | 0.03 [0.02, 0.04] |
| +3 h | 0.13 [0.10, 0.18] | 0.14 [0.11, 0.18] | 0.33 [0.26, 0.41] | 0.12 [0.08, 0.16] |
| +6 h | **0.24 [0.18, 0.30]** | 0.23 [0.18, 0.28] | 0.43 [0.34, 0.52] | **0.22 [0.16, 0.28]** |
| +12 h | **0.26 [0.18, 0.34]** | 0.25 [0.18, 0.33] | 0.46 [0.30, 0.61] | **0.24 [0.16, 0.32]** |
| tennis (ws3), T−24h → T−6h | 0.34 [0.26, 0.42] | | | |

* The placebo ("forecast" = the mean mid over the previous 6 h) also predicts drift: thin weather
  mids are noisy and partly revert. **But the agents' forecast keeps 90 % of its slope after
  controlling for it** (0.22 vs 0.24 at +6 h). The drift toward the forecast is information, not just
  mean reversion.
* Highs drift more than lows (+6 h: 0.37 vs 0.19). The liquid series are too few (241 markets) to read.

## Caveats

* **Weather reveals its outcome during the window** (temperatures are observed through the day); tennis
  reveals nothing before the match. Some of the weather drift is the truth arriving, and the forecast
  being closer to it.
* **This is the mechanism, not the dollars.** ws3's profit also depends on fills, spread and adverse
  selection, which need 1-minute trade data to simulate. ws6 collected hourly candles only.
* ws3 ran no placebo for tennis. The same control there would show how much of the tennis drift is mean reversion.

# Step 2: does the ws3 filter need our model, or would any forecast do? (`model_swap.py`)

ws3's training-selected early-window filter (pull the side the forecast says is mispriced by > 4¢,
half-width 2¢, T−24h → T−6h, base fills, no fee) is re-run on the same Kalshi ATP tape with the forecast
swapped. ws3's files are imported, never edited (ws13's forward test hashes them).
Test period (2026-03 on), 2,782 events, $ per event, CIs from a bootstrap over events:

| forecast used by the filter | $ / event | vs mid baseline | vs our ensemble | minutes pulled |
|---|---|---|---|---|
| none: mid MM, h3 (ws3 baseline) | −0.22 [−0.40, −0.04] | — | −0.62 | 0 % |
| none: h2 quoting, no filter | −0.31 [−0.50, −0.13] | −0.09 [−0.17, −0.02] | −0.71 | 0 % |
| random direction, same gap sizes (mean of 5 seeds) | −0.06 [−0.29, +0.17] | +0.16 [+0.01, +0.33] | −0.46 | 32 % |
| price-only placebo (mean mid T−30h → T−24h) | −0.06 [−0.28, +0.19] | +0.16 [+0.01, +0.33] | −0.45 | 10 % |
| plain Elo | +0.13 [−0.09, +0.37] | +0.35 [+0.13, +0.59] | **−0.26 [−0.48, −0.04]** | 81 % |
| **our ensemble (ws3)** | **+0.40 [+0.19, +0.61]** | **+0.62 [+0.41, +0.85]** | — | 52 % |

Elo with its own threshold chosen on train (d = 0.02 … 0.15) does no better: at best +0.16 on test, and the
train-selected d = 0.02 gives +0.13 [−0.13, +0.37], still −0.27 [−0.49, −0.04] vs the ensemble
(`results/model_swap_elo_tuned_log.txt`). The training period shows the same order (ensemble +0.36,
Elo +0.02, placebo −0.28, random −0.30).

**Reading.** The ensemble's +$0.62 over the baseline splits into roughly three parts:
* **+0.16 from pulling quotes at all.** Mid-quoting loses money, so trading less helps. A filter
  pointing in a random direction gets this much. The price-only placebo gets the same, so in tennis the
  price's own recent path adds nothing beyond random pulling.
* **+0.19 more from a simple rating (Elo)** pointing the right way.
* **+0.26 more from the full model** over Elo, and the CI excludes 0.

So in tennis **the model matters**. Everything it uses is public, and by match start the market has
priced all of it (every taker test against the closing price failed). Its value is turning that public
data into a probability **a day earlier than Kalshi's thin early book does**, and a more accurate
summary of the data predicts more of where the price is heading. This corrects an earlier reading of
the weather result (ws6 and ws9 agents drift alike), which was about drift, not dollars.

# Step 3: when does volume trade, and what does a taker earn at each time? (`windows.py`)

Kalshi ATP, 3,892 events (test 2,821), 1-minute candles of the event's M3 ticker.

| window (relative to T = start − 15 min) | share of all contracts traded (test) |
|---|---|
| more than 24 h before | 0.4 % |
| **T−24h → T−6h (maker window)** | **3.2 %** |
| T−6h → T | 5.9 % |
| in play | 90.6 % |

The same model as a taker (test period, real ask/bid + fee, held to settlement), ¢ per contract at θ = 0:
T−24h −2.1 [−4.9, +0.6] (1,108 bets), T−6h −1.9 [−3.9, +0.1] (2,051), T −1.2 [−3.1, +0.7] (2,146).
No time and no threshold up to 4¢ gives a CI above zero.

## Next step (not run)

Fetch 1-minute candles for the weather markets for (T, T+12h] and run ws3's simulator on them, to see
whether the dollar result, and not just the drift, carries over outside tennis.

```bash
python M3/ws12_mm_general/drift_weather.py    # ~3 min
python M3/ws12_mm_general/model_swap.py       # ~10 min (first run caches early-window events)
```
