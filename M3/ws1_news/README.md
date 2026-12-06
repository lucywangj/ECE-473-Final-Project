# WS1: Can pre-match news extracted by an AI beat Kalshi's pre-match price?

**Question.** M3 found that Kalshi's mid beats our best public-data model by 0.013 log-loss. The
model-market gap is smallest a day before the match and widens toward the start, which suggests
the market absorbs late information. Here we test whether timestamped pre-match news (injury,
fatigue, form, coaching, conditions), turned into structured signals by an LLM or by a regex
extractor, explains what the Kalshi mid misses.

**Short answer: no.** Over 4,538 events (1,452 after the extractor's knowledge cutoff), no news
signal explains the market's residual after a Bonferroni correction. Adding the signals to the
market makes out-of-sample log-loss slightly worse, and no taker strategy based on them makes
money at real bid/ask prices with fees. The market had already priced what this news said.
This is a null result, and it is consistent with M3.

## Data source

Feasibility check (2026-12-06), all requests with a generic User-Agent:

| source | outcome |
|---|---|
| Google News RSS search | robots.txt disallows `/rss`; the feed terms are personal-use only. **Not used** (one test request only). |
| GDELT DOC 2.0 API | Every request returned the rate-limit message, even after waiting 60 s. **Not used.** |
| tennishead.net, tennis365.com | WP REST API returned 403/401. **Not used.** |
| ATP site, tennismajors, tennistonic, tennis.com, etc. | robots.txt disallows crawling, or 403. **Not used.** |
| **ubitennis.net (English)**, **tennisnow.com** | robots.txt allows crawling. The public WordPress REST API returns full article text with `date_gmt` (publish time) and `modified_gmt`. **Used.** |

`fetch_news.py` downloaded every post from 2025-05 to 2026-11: **4,678 articles** (tennisnow 2,916,
ubitennis 1,762), at one request every 3 s. The raw JSON is in `data/news/raw/` (git-ignored, as is
all of `data/news/`). Coverage is thin compared with a full news feed. These two outlets mostly
cover tour-level events and the top ~60 players, so Challenger matches rarely get news.

## Linking and time filtering (`link_news.py`)

* Universe: the M3 evaluation set (bid ≥ 1¢, ask ≤ 99¢, 0 < spread ≤ 10¢, quote ≤ 120 min old).
  Decision time T = settle − TML duration − 15 min, as in M3.
* **Oct–Nov 2026 quotes.** `M3/cache/preds.pkl` has no bid/ask from about 2026-09-29 onward
  because Kalshi changed its API fields. The coordinator rebuilt
  `data/kalshi/processed/candles.csv.gz`, so `link_news.refill_quotes` recomputes those quotes
  with the unchanged `kalshi_bench.kalshi.prematch_quotes`. It writes its own cache in
  `data/news/` and does not touch `M3/cache`. This adds 476 valid events, for **4,538 in total**.
  The pre-match check still holds: the mid moves 0.025 in total over the 30 min before T, versus
  0.55 over the 30 min after the estimated start.
* An article is matched to a player by the full name, or by the surname when it has at least 5
  letters and no other player in the markets shares it. We keep the sentences that mention the
  player, plus the next sentence.
* **Time filter:** `T − 7 days ≤ published ≤ T − 60 min`, **and** `modified ≤ T`. The second rule
  drops posts edited after T, which could carry the result. It removes 2,052 of 17,740
  article-side links. Every remaining article has a reliable publish timestamp from WordPress.
* Leakage hunt: we pulled every pre-T sentence that names both players together with a result
  verb (beat, defeated, ...) and read the 25 closest to T. All of them were previews, earlier
  rounds or head-to-head history. We also spot-checked three pilot events where an article came
  close to T. None was published after the match had started.

Coverage (`results/coverage.csv`):

| period | events | with any pre-T news | news on both sides |
|---|---|---|---|
| before 2026-07 | 3,086 | 1,822 | 1,020 |
| 2026-07 to 2026-11 (clean) | 1,452 | 811 | 477 |

## Extraction

**A. LLM pilot (`make_llm_pilot.py`; extractions in `llm_extractions/`).** No `ANTHROPIC_API_KEY`
was set, and no paid API was used. Claude (Opus 5.5, knowledge cutoff June 2026) did the
extraction by hand inside the agent session. Sample design: the **200 most liquid clean-period
events** (by volume in the 24 h before T) with at least one side covered by news, giving
346 player-items. Each item shows the extractor only an opaque hash id, the player's name, and
the player's sentences (up to 400 characters) from the 2 most recent pre-T articles, with their
publish times. **The item never shows the opponent, the price, the outcome or the event date
beyond the publish stamp.**

Rules: use only the provided text, never outside knowledge. Attribute a statement to this player
only (for example, an opponent's injury does not count). The fields are:

* `injury` (0–3): 1 = past or recovering injury or a niggle; 2 = a current issue such as a
  medical timeout, pain or taping; 3 = recently withdrew or retired with injury.
* `withdrawal`, `fatigue`, `coaching`, `travel`, `conditions`: 0/1.
* `form` (−1/0/+1): +1 needs explicit positive language (surging, a streak, a big upset,
  confidence). A plain "won" scores 0.
* `evidence_idx`: the article that supports the signal.

`results/llm_extractions.csv` joins every extraction to its evidence URL and publish time.
140 of the 346 items carry a nonzero signal: form +1 on 105, form −1 on 16, injury on 25,
fatigue on 15.

**B. Regex extractor (`extract_regex.py`).** A deterministic keyword extractor, clearly a fallback
and fully reproducible. It runs on all 4,538 events and produces the same signal families plus
`n_art` (article count, a measure of attention). For each event the signal is the YES player's
value minus the NO player's.

## Results (Δ = log-loss of the forecast minus that of the market; 95% bootstrap CI)

**(a) Does a signal explain the market residual?** Test: y ~ logit(mid) + signal, likelihood
ratio, Bonferroni-corrected.

| extractor / sample | n | strongest signal | coefficient per SD | p | Bonferroni |
|---|---|---|---|---|---|
| regex, clean (2026-07+) | 1,452 | d_neg_form | +0.11 | 0.09 | no (0 of 7) |
| regex, before 2026-07 | 3,086 | d_fatigue | +0.10 | 0.03 | no (0 of 7) |
| regex, all | 4,538 | d_fatigue | +0.07 | 0.05 | no (0 of 7) |
| LLM pilot, clean | 200 | d_score (= form − injury − fatigue − withdrawal, fixed in advance) | −0.27 | 0.13 | no |

The injury signals, which are what the late-news hypothesis targets, are null in every sample:
the regex coefficient is −0.03 (p = 0.61) on the clean set, and the LLM coefficient is +0.15
(p = 0.39). The fatigue signal before 2026-07 has the opposite sign to the hypothesis: a long
previous match goes with a slightly *higher* win rate than the mid implies. It is not significant
on the clean set. The LLM form signal also leans the wrong way for a news edge: players with
glowing press do slightly *worse* than the mid implies (not significant).

**(b) Market + signals, out of sample** (`results/regex_combo_scores.csv`,
`results/llm_combo_scores.csv`):

| combination | n | Δ log-loss vs market |
|---|---|---|
| regex, walk-forward (fit on earlier months), all | 3,892 | **+0.0035 [+0.0011, +0.0059]** (worse) |
| regex, walk-forward, clean | 1,452 | +0.0018 [−0.0005, +0.0041] |
| regex + model, walk-forward, clean | 1,452 | +0.0017 [−0.0008, +0.0041] |
| model only (M3 reference), clean | 1,452 | +0.0006 [−0.0009, +0.0019] |
| LLM signals, leave-one-month-out, pilot | 200 | +0.0094 [−0.0175, +0.0356] |
| LLM d_score, leave-one-month-out, pilot | 200 | +0.0070 [−0.0187, +0.0330] |

Every combination is worse than the market alone. The regex combination on all events is
significantly worse, because the walk-forward fit learns noise.

**(c) Taker backtests** at the real bid/ask, with the Kalshi fee 0.07·P·(1−P) and 1 contract:

* Regex combination, clean set: −3.8¢ per contract [−6.8, −0.7] at θ = 0, and −3.7¢ / −5.1¢
  (CIs include 0) at θ = 0.02 / 0.04.
* Rule fixed in advance, "fade the side with the stronger injury mention" (|d_injury| ≥ 2, all
  events): −0.2¢ [−3.9, +3.5] over 534 trades.
* Rule fixed in advance on the LLM pilot, "back the side with the better news score": **−7.5¢
  [−16.7, +1.5]** over 83 trades.
* The LLM cross-fit combinations show +0.8¢ to +2.9¢ at θ ≤ 0.02, with every CI wide and spanning
  zero (for example +2.9¢ [−4.4, +9.9]). That is the best of several variants on 200 events. Per
  the M3 lesson it is noise, not an edge.

**(d) Had the market already moved on the news?** This compares the mid, oriented to the
flagged player, at the article's publish time with the mid at T, and then checks the outcome
against the mid at T. Only 15–30% of flagged sides had a quote at publish time, because most
markets open after the news appears.

| signal | sides with a quote | mid move news → T in the expected direction | residual after T in the expected direction |
|---|---|---|---|
| regex injury ≥ 2 | 144 | −0.000 [−0.015, +0.015] | +0.009 [−0.019, +0.037] |
| regex fatigue | 86 | +0.013 [−0.006, +0.034] | −0.029 [−0.064, +0.005] |
| LLM injury | 20 | −0.051 [−0.102, −0.008] | +0.003 [−0.150, +0.170] |
| LLM form + | 65 | +0.008 [−0.014, +0.029] | −0.040 [−0.134, +0.048] |

The mid barely moves after these articles. The news was either already priced when the article
appeared or did not matter, and the residual after T is about zero. LLM-flagged "injured"
players actually firmed up. Most of those items are players who had come back from an injury and
were winning (for example Alcaraz after his wrist layoff): an injury *mention* is not an injury
*problem*.

## Leakage controls

1. The cutoff is the publish time, at least 60 min before T, and the article must not have been
   edited after T. Undated items cannot occur, because WordPress dates every post.
2. The extractor saw only blinded items: no opponent, price or outcome, in hash order. The rules
   forbid outside knowledge.
3. The LLM pilot uses only events settled after the extractor's June 2026 knowledge cutoff
   (2026-07-01 to 2026-11-22). Earlier events were evaluated only with the regex extractor.
4. Remaining caveat: the pilot items were read in batches, and an article in one item can mention
   the result of an earlier pilot match (for example an August article recapping a July match).
   The extractor could therefore in principle learn some pilot outcomes while reading. The rules
   score only the item's own text, and the result is null anyway, so this could only have
   inflated a positive result.
5. No positive result appeared, so there was no fake edge to hunt down. The residual tests,
   combinations and rules fixed in advance all agree.

## Limitations

* Only two outlets, both mostly covering top players. Breaking injury news often appears first
  on social media, in press conferences, or on the order of play (withdrawals). We did not
  capture those sources, and they are exactly where a speed edge would come from.
* The pilot is small (200 events, 140 non-null items), so its CIs are wide. A real LLM pass over
  all 811 clean covered events would need an API, which needs the user's approval.
* The regex extractor is noisy. It agrees with the LLM on whether an injury is present on about
  75% of sides (`results/llm_vs_regex_agreement.csv`), and it flags about 5 times as many sides,
  mostly mentions of opponents or of old injuries.
* T comes from TML durations, so individual events can be misdated, as in M3.

## Conclusion

Timestamped articles from two tennis outlets, read by an LLM or by keyword rules, add no
information beyond Kalshi's pre-match mid for ATP singles. By the time such news is written, the
market has already absorbed it. The late information that explains the T−24h → T gap is probably
faster than published articles (in-tournament walkovers, practice reports, social media, informed
order flow), or it is not news at all. To beat the market on information, the next step is a
lower-latency source (official order of play and withdrawals, live practice and injury feeds),
not more article text.

## Reproduce (from the repo root)

```
.venv/bin/python M3/ws1_news/fetch_news.py      # ~3 min; polite rate
.venv/bin/python M3/ws1_news/link_news.py
.venv/bin/python M3/ws1_news/extract_regex.py
.venv/bin/python M3/ws1_news/evaluate_news.py   # regex: residual tests, combo, taker, news moves
.venv/bin/python M3/ws1_news/make_llm_pilot.py  # blinded pilot batches (only items not yet extracted)
.venv/bin/python M3/ws1_news/evaluate_llm.py    # LLM pilot evaluation
```
