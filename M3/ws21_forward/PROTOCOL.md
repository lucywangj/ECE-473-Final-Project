# WS21 protocol: forward test of the ws3 model filter
(frozen 2026-12-09, before any event in the test sample existed)

**Question.** ws3 found that a slow maker who pulls the side of the book our model says is
mispriced beats plain mid-quoting in the T−24h → T−6h window (test period +$0.60/event). The
mechanism (Kalshi's early price drifting toward the model) weakened from 2025 to 2026 (drift slope
0.60 → 0.34). Does the filter still beat the baseline on events that did not exist when every
parameter was fixed?

**Why not H1.** The plan was originally to test ws19's "already played at the event" lead (H1) as a
maker filter. The dry run (`results/dryrun_log.txt`) showed that shifting the model by H1's
+0.095 log-odds changes the filter's quotes on only 42 of 3,797 events (−$0.004/event
[−0.029, +0.026]). Even if H1 is real, it has no trading value at this filter threshold. H1 is
kept as a logged secondary statistic and makes no trading claim.

## Sample

* Kalshi `KXATPMATCH` events **settling on or after 2026-12-10 00:00 UTC** that pass the M3 book
  filter at T (bid ≥ 1¢, ask ≤ 99¢, 0 < spread ≤ 10¢, quote ≤ 120 min old), have a walk-forward
  `p_ensemble`, have a month with rolling-stack coefficients (`mmsim.load_events`), match a TML
  match with the "already played" feature, and have an early-window replay (`mmsim.prep_event`).
* Data come from the existing pipeline, refreshed by `refresh.sh`. The model is refit monthly
  by `M3/scripts/run_models.py` exactly as before (7-day guard, training only on earlier matches).
* T = settlement − TML match duration − 15 min, as in M3/ws3. This uses the match duration,
  which is known only afterwards. ws3 accepted the same approximation.

## Primary test (one)

**P1.** Mean per-event PnL of the ws3 filter minus the ws3 baseline, early window
(T−24h, T−6h], base fill model, no maker fee, inventory held to settlement:

| strategy | parameters (ws3's training selection, `M3/ws3_mm/results/selected_strategies.csv`) |
|---|---|
| baseline | quote around the Kalshi mid, half-width 3¢, skew 0.05¢/contract, max inventory 100 |
| filter | quote around the mid, half-width 2¢, skew 0.05, max inventory 100; pull our ask if `p_ensemble − mid > 4¢`, pull our bid if `mid − p_ensemble > 4¢` |

H0: mean difference ≤ 0. One-sided z = estimate / SE, with the SE from an edition-cluster bootstrap
(B = 2,000; edition = tournament + start date).

**Looks (Haybittle–Peto).** Formal decisions only at checkpoints, each using the events settled before it:

| checkpoint | kind | reject H0 if |
|---|---|---|
| 2027-04-01 | interim | z ≥ 3.09 (one-sided p < 0.001) |
| 2027-08-01 | interim | z ≥ 3.09 |
| 2027-12-01 | final | z ≥ 1.96 (one-sided p < 0.025) |

If an interim look rejects, the test stops and the claim is made. Runs between checkpoints are
monitoring only, and their numbers make no claim. There is no futility stop. If the data refresh
breaks for good, the last checkpoint reached is reported as the result.

**Power (dry run, stated in advance).** About 286 replayed events per month of tour play.

| true effect | P(reject by 2027-04-01) | by 2027-08-01 | at 2027-12-01 |
|---|---|---|---|
| +0.64 (dry run, all pre-freeze events) | 0.51 | 0.95 | 1.00 |
| +0.32 (half of that) | 0.06 | 0.24 | 0.83 |

These are per-look probabilities of crossing that look's threshold, not cumulative. With
+0.32, the test probably goes to the final look.

## Secondary (uncorrected, labelled as such)

* S1 P1 on all forward events to date. S2 with the maker fee (0.0175·P·(1−P)). S3 with positions
  flattened as a taker at T−6h (removes the match-outcome noise). S4 the filter's own $/event.
* S5 filter with H1 (model shifted by +0.095·x_played) minus filter. Descriptive only.
* S6 the H1 coefficient on forward Kalshi ATP + WTA events (ws19 stage-2 definition and
  regression), pooled and per tour. S7 the same pooled with the ws19 stage-2 sample. S7 is
  descriptive, because stage 2 is already seen and the decision to keep logging H1 depended on it.
  With about 34 % power after a year (dry run), a null on S6 is expected and uninformative.

## Frozen code

`forward.py` checks these hashes (SHA-256 of the file with LF line endings, first 16 hex
characters) on every run. If any differs, the run is flagged in the log and in the ledger
(`code_matches_protocol = False`). The data pipeline (collectors, `features.py`, `run_models.py`) is
not hashed, because it must change to fetch new data. Any change to its logic must be listed under
Amendments below.

| file | sha256[:16] |
|---|---|
| `M3/ws21_forward/forward.py` | `5df391990fec1dbd` |
| `M3/ws3_mm/mmsim.py` | `342f60de07716e03` |
| `M3/ws19_screen/stage2.py` | `c0ddbf01b06c4a31` |
| `M3/ws19_screen/analyze.py` | `12b60b40f77ab10c` |

Pipeline changes made at freeze, so it can reach 2027 data (no logic change):
`M3/scripts/run_models.py` refits through the current month instead of stopping at 2026-12, and
`M3/ws12_odds/collect_polymarket.py` collects events through today and never caches a window
that is still open.

## Amendments

* **2026-12-17, renumbering only (no logic change).** Emma's workstream folders were renumbered
  ws4–ws13 → ws12–ws21 so they don't clash with ws4–ws11 on `lucy/modifications`. This folder was
  `M3/ws13_forward/`, and `ws11_screen` is now `ws19_screen`. The three frozen files below changed only in
  paths, module labels and docstrings; with every `wsN` masked they are byte-identical to the frozen
  versions. Hashes before → after: `forward.py` 5928aaa6431ff86b → 5df391990fec1dbd, `stage2.py`
  30a42977605d7607 → c0ddbf01b06c4a31, `analyze.py` 0fd6f4d0e100b3c5 → 12b60b40f77ab10c; `mmsim.py`
  unchanged. No forward event had been scored when this was made.
