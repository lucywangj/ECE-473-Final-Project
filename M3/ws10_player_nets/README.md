# ws10: Josh's per-player fine-tuned network, replicated for 8 ATP men

Josh's experiment (`origin/josh-attempts`, `tennis-kalshi/`): a serve network pretrained on the whole tour and
fine-tuned on one player (Swiatek, L2-SP), plus beliefs about her, a Markov chain with pressure effects and
Bayesian in-match updating, scored against Kalshi's price after every game of her charted matches, and before
the first point of all her Kalshi matches. This folder runs the same code, ported to ATP, once per player:

Sinner, Alcaraz, Medvedev, de Minaur, Musetti, Djokovic, Zverev, Fritz (the men with the most charted matches).

## What changed from Josh's code (ATP / multi-player only)

| Josh (WTA, Swiatek) | here |
|---|---|
| Sackmann WTA tour-level files 2010–May 2026, then Kalshi live-data results | TennisMyLife ATP tour-level files (`YYYY.csv`, no qualifying or Challenger), 2015–Nov 2026; no Kalshi splice needed (TML covers the whole Kalshi period) |
| pretraining from 2010 | from 2015 (first TML year); weights frozen 2025-06-17, early stopping on Jan–Jun 2025 (unchanged) |
| player list (hand, height, dob) | from TML match rows (dob = date − recorded age, median) |
| TML-style dates | TML's 2026 file gives each match its own date in `tourney_date`; those get no round offset |
| level from WTA name lists | TML's level code (the WTA lists would make Doha/Dubai 1000s) |
| target context: Swiatek's coach eras + first matches back | coach-era columns kept but zero for every man; "first matches back" computed per target at fine-tune time (pretraining sees zeros) |
| one pressure model (tour + Swiatek deviations) | one per player (tour + his deviations), fit on charted points before 2025-06-17 |
| women's charted points | men's charted points, refreshed from GitHub (commit in `data/mcp_refresh/COMMIT.txt`) |
| best of three everywhere | best of five at Slams (charted: from the chart; pre-match: from the TML row), 10-point final-set tiebreak at Slams |
| KXWTAMATCH / KXWTASETWINNER | KXATPMATCH / KXATPSETWINNER, the 8 players' events only (`data/kalshi_atp_events/`) |
| `surface_shift` belief | unchanged: applies on clay only, as in Josh's code |
| alignment, checkpoints, Kalshi price rules, Markov chain, in-match updating, NetSpec/Beliefs, grids, search | unchanged |

## Plan (fixed 2026-12-09, before any test match was scored)

Per player, Josh's "fair test" with a common split:

* **Tuning set:** the player's charted Kalshi matches from 2025-06-18 to 2026-02-28. Josh's three-stage
  coordinate-descent search on them, exactly as `exp_rg2026_history.py`: A (NET_GRID, 1 pass), B (LEARN_GRID,
  3 passes + 1 refine round) → **"speed and sharpness"**, C (LEARN_GRID + FREE_GRID, 2 passes) → **"all beliefs"**.
  Plus **"untuned"**: NetSpec() and Beliefs() defaults (Josh's main-pipeline values, e.g. n0 = 70.85, kappa = 1.15).
* **Test sets (never seen by the search):** (1) charted Kalshi matches from 2026-03-01 on, scored in play exactly
  as Josh (Brier per match = mean over the pre-match checkpoint and every game end but the last; then mean over
  matches); (2) all of the player's Kalshi matches from 2026-03-01 on, pre-match only.
* Beliefs-from-data (momentum, temperament from charted points; serve, return, clay, morning from his Kalshi
  matches against the network) use data before 2026-03-01 only.
* If a player has < 8 charted tuning matches, no search is run for him (untuned only); if < 5 charted test
  matches, his in-play test is reported as insufficient. Pre-match is run for every player.
* **Reported:** per player, the three settings vs Kalshi (in play and pre-match), ours − Kalshi with 95%
  intervals from resampling matches (Josh's `match_boot`); **pooled** over players: mean over players of each
  player's ours − Kalshi, 95% interval from a two-level bootstrap (players, then matches within players).
  No per-player significance claims. Also each player's "data says vs search chose" belief table and the men's
  set-market close lag.

## How to run

Shared steps (done once; their outputs are read-only for the per-player runs):

    # data (public endpoints; no keys)
    #   data/mcp_refresh/      men's charting files at the commit in COMMIT.txt (raw.githubusercontent.com)
    #   data/kalshi_atp_events/markets_KXATPMATCH.jsonl, events/<event>.json   (the 8 players' 675 events)
    .venv/bin/python -I -c "import sys; sys.path.insert(0,'M3/ws10_player_nets/src'); sys.argv=['x','markets']; import runpy; runpy.run_path('M3/ws10_player_nets/scripts/pull_kalshi.py', run_name='__main__')"
    .venv/bin/python -I -c "import sys; sys.path.insert(0,'M3/ws10_player_nets/src'); sys.argv=['x','events','--players','target']; import runpy; runpy.run_path('M3/ws10_player_nets/scripts/pull_kalshi.py', run_name='__main__')"
    # tables, four pretrained networks, the 8 pressure models, the ATP in-match prior
    .venv/bin/python -I M3/ws10_player_nets/scripts/build_shared.py

Per player (safe to run 4 at once; torch capped at 2 threads; writes only to results/players/<slug>/):

    .venv/bin/python -I M3/ws10_player_nets/scripts/run_player.py --player "Jannik Sinner"
    # --smoke: cases + data-says + untuned + stage A only, into results/smoke/<slug>/

After all 8:

    .venv/bin/python -I M3/ws10_player_nets/scripts/pool.py            # results/per_player.csv, pooled.csv, beliefs_all.csv
    .venv/bin/python -I M3/ws10_player_nets/scripts/set_close_lag.py   # results/set_close_lag.csv

**Per-player runs must not touch:** `cache/` (interim tables, networks, pressure models, inmatch_config.json),
`src/`, `data/kalshi_atp_events/`, `data/mcp_refresh/`, other players' folders, or Josh's worktree
(`/Users/lucyj/josh-attempts-wt`). No commits; the main repo's git staging is the user's.

## Results (2026-12-09): all 8 players, pooled (`scripts/pool.py`)

Mean over players of ours − Kalshi (Brier), 95% interval resampling players and matches within players.
Negative = we beat Kalshi.

| setting | in play, tuned on (169) | in play, test (141) | pre-match, test (365) | players better than Kalshi on pre-match test |
|---|---|---|---|---|
| untuned | −0.003 [−0.012, +0.007] | +0.007 [−0.008, +0.024] | +0.006 [−0.005, +0.019] | 3 of 8 |
| speed and sharpness | **−0.015 [−0.026, −0.006]** | +0.016 [−0.004, +0.042] | +0.011 [−0.002, +0.028] | 3 of 8 |
| all beliefs | **−0.023 [−0.039, −0.009]** | +0.017 [−0.007, +0.043] | **+0.022 [+0.006, +0.037]** | 1 of 8 |

* Tuning beats Kalshi on the matches it was tuned on for all 8 players, with both tuned settings.
  On held-out matches it reverses: the more freedom, the worse; "all beliefs" is significantly behind Kalshi
  pre-match, and worse than untuned in play for 6 of the 8.
* The untuned model is level with Kalshi on every test; no setting beats Kalshi pooled, in play or pre-match.
* Per player (`results/players/*/summary.csv`): nobody beats Kalshi on test with an interval excluding zero.
  Closest: Alcaraz untuned in play −0.014 [−0.033, +0.002]; de Minaur all beliefs in play −0.011
  [−0.059, +0.029]. Musetti is behind Kalshi in every setting (intervals exclude zero).
* Same pattern as Josh's Swiatek study, now across 8 players: per-player tuning memorises the tuning matches.
