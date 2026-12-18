# WS4: Does Bluesky chatter carry information Kalshi hasn't priced?

**Short answer: not with keyword signals.** 96k pre-match posts about the players in 4,538
Kalshi ATP matches add nothing to Kalshi's price, don't come before Kalshi's moves, and don't
help a market maker. A sample shows the injury-keyword posts are mostly not about the player's
current fitness, so an LLM relevance classifier is the obvious next step (run in
[ws8_llm_classify](../ws8_llm_classify/README.md): still no edge).

## Data (`bsky.py`, `collect.py`)
* Bluesky search API (`app.bsky.feed.searchPosts`), logged in with an app password from the
  repo's git-ignored `.env`. Raw results are cached in the git-ignored `data/bluesky/`.
* For each match and each player: search the player's full name between **T − 48 h and
  T − 60 min**, where T is the M3 pre-match decision time. A post is kept only if both its
  server index time and its claimed creation time fall in that window (creation time is set
  by the client and can be backdated), and its text contains the player's surname.
* Result: **96,426 posts on 3,583 of 4,538 matches** (median 5 per match); 9,036 searches,
  about 70 minutes at a polite rate. Search history reaches the whole Kalshi period (Jun 2025 →).
* `filter_strict.py` (stricter relevance): the post must be ≥ 40 characters and mention the
  opponent, the tournament or a tennis term. It keeps 80,255 posts on 3,433 matches. Results
  below are for this set; the unfiltered set gives the same conclusions (`results/`).

## Signals (`analyze.py`)
Per match, YES player minus NO player, on a log scale:
* attention: post counts over the full 48 h and over the last ~6 h;
* injury talk: posts matching a multilingual keyword list (injury, lesión, infortunio,
  blessure, withdraw, physio, medical timeout, pain, blister, wrist, cramp, ...):
  2,326 posts on 667 matches.

## Results (strict filter; 95% bootstrap CIs)

**1. Does Bluesky explain Kalshi's errors at T?** No. y ~ logit(mid) + signal: every p > 0.26,
none significant after Bonferroni correction. Kalshi + Bluesky signals, with weights fit on
earlier months only, is slightly *worse* than Kalshi alone: +0.0016 log-loss [0.0004, 0.0029]
(n = 3,892).

**2. Do posts come before Kalshi's moves?** No. After the first injury-keyword post about a
player, Kalshi's mid moves −0.1¢ [−0.7, 0.4] over 30 min and −0.4¢ [−1.3, 0.4] over 2 h
against that player, no different from placebo times. By T it has moved **1.5¢ in the
player's favour** [0.3, 2.7] (placebo 0.5¢), the opposite of unpriced injury news.

**3. Does it help a market maker?** No. Pulling both quotes for 15, 60 or 180 min after an
injury-keyword post, or after a burst of 3 or 10 posts in 30 min, changes the quotes in under
3% of matches. The variant chosen on training (matches before 2026-03-01) gains
−$0.02 to +$0.01 per match on test, every CI spanning zero and no different from the placebo
with shuffled post times (`results_strict/mm_headline.csv`, `mm_news_effects.csv`).

## Why: the keywords mostly catch the wrong posts
A random sample of injury-keyword posts:
* the *opponent* retired or withdrew ("Medvedev abandonne face à Learner Tien");
* the player is healthy ("Arthur Fils: 'I am 100% fit'"; "Alcaraz ... after wrist recovery");
* other players' injuries, or commentary on the tour schedule;
* only a few are current, match-relevant news ("Alcaraz misses ATP Finals practice session
  and undergoes scan on hamstring injury"; "Draper reveals extent of arm injury before US Open").

That explains the "moves in the player's favour" pattern: many flagged posts are good news
for the flagged player.

## Next step (done in [ws8_llm_classify](../ws8_llm_classify/README.md), with gpt-5.4-mini; still no edge)
An LLM classifier (e.g. Claude Haiku 5.5) over the ~2,300 injury-keyword posts, labelling each
post: is it about this player, is it new, and is it a current fitness problem, a withdrawal,
or a recovery? The cost should be well under $1. Re-run sections 1–3 with only the posts
labelled as current problems, and keep the placebo checks.

## Caveats
* Posts stop at T − 60 min, so the last hour before the match (and the market maker's last
  hour) has no news.
* Bluesky's user base is a subset of tennis Twitter/X; the fastest insiders may not be there.
* Search returns the top matches per query (up to 300); no query hit that cap in the sample.

## Reproduce
```
.venv/bin/python M3/ws4_bluesky/collect.py            # ~70 min; needs BSKY_HANDLE / BSKY_APP_PASSWORD in .env
.venv/bin/python M3/ws4_bluesky/analyze.py            # -> results/
.venv/bin/python M3/ws4_bluesky/filter_strict.py
.venv/bin/python M3/ws4_bluesky/analyze.py data/bluesky/posts_strict.pkl M3/ws4_bluesky/results_strict
```
Needs `M3/cache/preds.pkl`, `M3/cache/candles_by_ticker.pkl` and `M3/ws3_mm/cache/events.pkl`.
