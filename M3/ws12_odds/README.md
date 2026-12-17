# WS12: Kalshi vs Polymarket on the same ATP matches

**Question.** The TA asked us to compete with participants who have more sophisticated models and
broader data. The most direct test is to compare Kalshi with another market pricing the same
matches. Polymarket lists the same ATP matches and publishes a timestamped price history. Is one
venue more accurate? Does one lead the other? Can a Kalshi trader profit from watching
Polymarket?

**Short answer.**
* At the pre-match decision time T, Kalshi and Polymarket are **equally accurate** on 4,108
  shared matches: Δ log-loss (Polymarket − Kalshi) = −0.0006 [−0.0026, +0.0013]. Our model
  trails both by 0.0125.
* In-sample, Polymarket's price carries a bit more information than Kalshi's (weights 0.66 vs
  0.33; dropping Polymarket is significant, p = 0.009, and dropping Kalshi is not, p = 0.15).
  But this does not survive out of sample: a rolling Kalshi+Polymarket stack is +0.0011 [−0.0014,
  +0.0033] log-loss *worse* than Kalshi alone.
* **Kalshi leads.** When the two disagree in the last 24 h, both move toward each other, but
  Polymarket closes about twice as much of the gap (53% vs 23% within 2 hours).
* Trading Kalshi at its real bid/ask when Polymarket disagrees **loses money**. Using all
  markets: −3¢ to −4¢ per contract held to settlement (significant), and −4¢ to −5¢ when
  closed at T. Restricted to the most liquid Polymarket markets: +1¢ to +7¢ per contract held
  to settlement, but every CI includes 0, it is the best of 12 configurations, and the same
  trades lose about 4¢ when closed at T.

So the cross-venue comparison agrees with the rest of M3: Kalshi's pre-match price is as good as
the other big prediction market's, and the small disagreements between them are not tradable
from the Kalshi side after spread and fees.

## Data

| item | |
|---|---|
| source | Polymarket public API: `gamma-api.polymarket.com/events` (metadata, `gameStartTime`), `clob.polymarket.com/prices-history` (1-minute price series). No login. |
| collected | every closed `tennis`-tagged event ending 2025-06-01 → 2026-12-01: 54,018 singles moneyline markets (all tours, incl. Challenger/ITF/WTA). Before ~2025-09 Polymarket labelled match markets differently (surname-only outcomes, no `sportsMarketType`); both formats are parsed. |
| joined | 4,115 of the 4,538 M3 evaluation events (91%): same two players (full name, or surname for the older format), scheduled start within −2/+1 days of Kalshi settlement. **Polymarket and Kalshi agree on the winner in 4,115/4,115.** 4,108 have a Polymarket price at T. |
| liquidity | median Polymarket volume per joined match ≈ $197k; terciles split at roughly $90k / $330k. |
| local only | `data/polymarket/` (git-ignored): `raw/` event pages, `markets.csv`, `history/<token>.json`. |

**Timing.** Polymarket gives each match's scheduled start, which Kalshi does not, so it also
checks M3's decision time `T = settlement − TML duration − 15 min`. T falls a median of **1.7 minutes
before** Polymarket's scheduled start (IQR −7 to +8 min). Scheduled starts are often later in
practice, so T is pre-match, as M3's volatility check found.

**Price definition and leakage guards.** The Polymarket series is the venue's price history (no
historical bid/ask is available). At every minute t we use the Polymarket value **known at t−1**
and require it to be at most 30 minutes old. Kalshi uses the last two-sided book (bid ≥ 1¢,
ask ≤ 99¢), also at most 30 minutes old. A new Polymarket market shows a flat 0.5 placeholder
until its book forms, and that lead-in is dropped. CIs resample tournament-months (clusters)
rather than events.

## Results (`results/`)

### 1. Accuracy at T (`pm_scores.csv`)

| forecast | n | log-loss | Brier | Δ vs Kalshi [95% CI] |
|---|---|---|---|---|
| Kalshi mid | 4,108 | 0.5891 | 0.2027 | — |
| Polymarket | 4,108 | 0.5885 | 0.2026 | −0.0006 [−0.0026, +0.0013] |
| our ensemble | 4,108 | 0.6016 | 0.2077 | +0.0125 [+0.0071, +0.0176] |

By segment, Polymarket vs Kalshi is never significant (Grand Slams −0.004 [−0.013, +0.003];
most liquid Polymarket third −0.003 [−0.009, +0.001]). Our model is closest in the most
liquid Polymarket third (−0.001 [−0.012, +0.009] vs Kalshi): there both venues are hardest to
beat, which makes the model's parity there more meaningful than its +0.024 gap in thin markets.

### 2. Information content (`pm_encompassing.csv`, `pm_stack.csv`)

`y ~ logit(Kalshi) + logit(Polymarket) [+ logit(model)]`, in-sample:

| forecasts | b Kalshi (p if dropped) | b Polymarket (p) | b model (p) |
|---|---|---|---|
| Kalshi + Polymarket | 0.33 (0.15) | 0.66 (0.009) | — |
| + model | 0.23 (0.34) | 0.64 (0.011) | 0.15 (0.12) |

Out of sample (monthly refits on earlier months only, 3,735 events): the stack is
+0.0011 [−0.0014, +0.0033] vs Kalshi, i.e. no better. The in-sample tilt toward Polymarket is too
small and unstable to use.

### 3. Who leads (`pm_leadlag.csv`)

Every 10 minutes in (T−24h, T], with gap = Polymarket − Kalshi mid (|gap| ≥ 1¢), we regress each
venue's change over the next h minutes on the gap:

| h | obs | Kalshi closes this share of the gap [CI] | Polymarket closes [CI] |
|---|---|---|---|
| 5 min | 196,803 | 0.05 [0.04, 0.06] | 0.08 [0.07, 0.10] |
| 30 min | 190,006 | 0.14 [0.11, 0.18] | 0.28 [0.25, 0.32] |
| 120 min | 174,617 | 0.23 [0.18, 0.29] | 0.53 [0.49, 0.58] |

Both prices converge, and Polymarket does most of the moving, so price discovery happens more on
Kalshi. Part of Polymarket's larger correction can be noise in its price series (a thinner book
whose price returns to the consensus), which the regression also counts as "closing the gap".

### 4. Trading Kalshi on Polymarket's signal (`pm_taker.csv`)

For each event, the first minute in the window where Polymarket (seen at t−1) is more than θ
above Kalshi's ask (buy YES) or below its bid (buy NO). One contract with Kalshi's fee, held to
settlement or closed at T at the real bid/ask (second fee).

| window | Polymarket volume | θ | trades | hold to settlement ¢ [CI] | close at T ¢ [CI] |
|---|---|---|---|---|---|
| T−24h → T | all | 0.02 | 2,453 | −3.2 [−5.0, −1.4] | −4.8 [−5.3, −4.3] |
| T−24h → T | all | 0.06 | 1,373 | −3.8 [−6.4, −1.4] | −4.9 [−5.6, −4.2] |
| T−24h → T | ≥ median | 0.02 | 1,055 | +0.7 [−1.6, +3.0] | −4.4 [−5.0, −3.8] |
| T−24h → T | ≥ median | 0.08 | 419 | +2.1 [−2.2, +6.4] | −3.7 [−5.1, −2.2] |
| T−1h → T | ≥ median | 0.08 | 84 | +7.3 [−1.2, +16.7] | −5.8 [−7.9, −3.1] |

Closing at T always loses about the cost of two spreads plus two fees. Kalshi's convergence
toward Polymarket (row 3) is too small to pay for crossing the spread. The positive
hold-to-settlement numbers in liquid markets are not significant and come from a search over 12
configurations. Since Kalshi tends to lead, the natural trade runs the other way (trade
Polymarket on Kalshi's signal). Testing that needs Polymarket's historical bid/ask, which the
public API does not provide; it would have to be recorded live going forward.

## What this adds to M3

* It answers the TA's "Kalshi participants" point head-on with a second large market rather than our
  own model: the two venues agree to within noise, Kalshi leads slightly, and neither offers the
  other a tradable edge at Kalshi's real quotes.
* It validates M3's estimated pre-match time T against an independent schedule.
* It confirms, on a different benchmark, that our public-data model is about 0.013 log-loss behind
  the market consensus.

## Reproduce

```bash
python M3/kalshi_bench/features.py && python M3/scripts/run_models.py   # M3/cache/preds.pkl
python M3/ws12_odds/collect_polymarket.py events    # ~20 min, cached per 3-day window
python M3/ws12_odds/collect_polymarket.py history   # ~30 min, cached per market
python M3/ws12_odds/pm_eval.py                      # -> results/pm_*.csv, pm_eval_log.txt
```

Code: `collect_polymarket.py` (download), `pm.py` (join to Kalshi, price paths), `pm_eval.py`
(analyses). `odds.py` and `run_eval.py` do the same comparison against bookmaker odds
(Pinnacle, Bet365, Betfair) from tennis-data.co.uk. They are tested (`M3/tests/test_m3.py`) but
were not run, because that site blocks our network. Put the yearly files in `data/odds/raw/` and
run `python M3/ws12_odds/run_eval.py`.

## Caveats

* Polymarket's price history is one price per minute, not a bid/ask, so Polymarket-side trading
  costs cannot be measured.
* Price-history points are recorded by the venue roughly once a minute. The 1-minute delay we
  impose may be generous or tight by a few seconds.
* One Kalshi market per event, as in M3. The Polymarket side is oriented to the same player.
* Rebuilding `preds.pkl` used TennisMyLife from 2018 (the local copy) rather than 2015. The
  ensemble's log-loss on the M3 set is 0.6013 vs 0.6010 in `M3/README.md`.
