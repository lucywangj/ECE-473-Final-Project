"""Official comparison: Emma's domain model vs Lucy's baselines, scored on the same points.

Two test sets; every model only sees data from before each match:
  walkforward : hard-court, tour-level, evaluation-eligible matches from --test-start on
                (domain ratings refit monthly; baselines fit once on all eligible matches
                before --test-start, Elo then updates online match by match)
  paris2026   : charted Paris Masters 2026 matches (--paris), all models fit before it starts

Outputs (in --out): metrics_<set>.csv, phase_<set>.csv, bootstrap_<set>.csv and
predictions_<set>.csv.gz (match_id, pt, p1_win per model, for the market simulator).

  python M1/scripts/evaluate_models.py --data data/processed data/web2026 --paris data/paris2026
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore", category=UserWarning)

from backtest_sanity import (apply_k, elo_reference, eval_matches, logloss, match_probs,  # noqa: E402
                             walk_forward_serve_probs)
from evaluation.baselines import BASELINES  # noqa: E402
from evaluation.metrics.forecast import bootstrap_diff, compare_models, metrics_by_phase  # noqa: E402
from evaluation.schema import KEY, check_predictions, from_paris_tables  # noqa: E402
from paris_forecast.data import load_all  # noqa: E402
from paris_forecast.markov import MatchFormat  # noqa: E402
from paris_forecast.model import anchor_serve_probs, inplay_probs  # noqa: E402
from paris_forecast.ratings import RatingConfig  # noqa: E402


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def tune_elo_blend(matches, serve, cfg, k_gap, start="2024-01-01", end="2025-01-01"):
    """Weight a on the domain log-odds in a + (1 - a) Elo, chosen on the validation year."""
    val = eval_matches(matches, start, end).merge(walk_forward_serve_probs(serve, eval_matches(matches, start, end), cfg),
                                                  on="match_id")
    dom, elo, y = logit(match_probs(val, k_gap)), logit(elo_reference(matches, val)), val.p1_wins.to_numpy(float)
    scores = {a: logloss(1 / (1 + np.exp(-(a * dom + (1 - a) * elo))), y) for a in np.round(np.arange(0, 1.01, 0.1), 1)}
    return min(scores, key=scores.get), scores


def domain_predictions(matches, points, test, eval_pts, k_gap, n0, blend=None):
    """In-play domain prices on Lucy's (match_id, pt) keys, with monthly walk-forward refits.

    blend=a anchors each pre-match price to sigmoid(a * domain + (1 - a) * Elo log-odds).
    """
    test = test.copy()  # carries pA_raw/pB_raw from walk_forward_serve_probs
    if blend is not None:
        dom = logit(match_probs(test, k_gap))
        test["target"] = 1 / (1 + np.exp(-(blend * dom + (1 - blend) * logit(elo_reference(matches, test)))))
    by_match = {k: g.sort_values("pt") for k, g in points[points.match_id.isin(test.match_id)].groupby("match_id")}
    keys = {k: g.sort_values("pt")[KEY] for k, g in eval_pts.groupby("match_id")}
    out = []
    for r in test.itertuples(index=False):
        pA, pB = apply_k(np.array([r.pA_raw]), np.array([r.pB_raw]), k_gap)
        fmt = MatchFormat(int(r.best_of), r.final_set_rule)
        pA, pB = (pA[0], pB[0]) if blend is None else anchor_serve_probs(pA[0], pB[0], r.target, fmt)
        p = inplay_probs(pA, pB, by_match[r.match_id], fmt, n0)
        k = keys[r.match_id].copy()
        # A rare RecursionError in the Markov solver yields NaN: hold the previous price.
        k["p1_win"] = pd.Series(p).ffill().fillna(0.5).to_numpy()
        out.append(k)
    return pd.concat(out, ignore_index=True)


def evaluate(name, matches, points, serve, test, train_before, cfg, k_gap, n0, blend, out):
    t0 = time.time()
    eligible = matches[matches.evaluation_eligible]
    train_ids = eligible.loc[eligible.date < train_before, "match_id"]
    selected = matches[matches.match_id.isin(set(train_ids) | set(test.match_id))]
    pts = from_paris_tables(selected, points[points.match_id.isin(selected.match_id)])
    train, ev = pts[pts.match_id.isin(train_ids)], pts[pts.match_id.isin(test.match_id)]
    preds = {n: cls().fit(train).predict(ev) for n, cls in BASELINES.items()}
    scored = test.merge(walk_forward_serve_probs(serve, test, cfg), on="match_id")
    preds["domain"] = domain_predictions(matches, points, scored, ev, k_gap, n0)
    preds["domain_elo"] = domain_predictions(matches, points, scored, ev, k_gap, n0, blend)
    for p in preds.values():
        check_predictions(p, ev)
    metrics = compare_models(preds, ev)
    phases = pd.concat({n: metrics_by_phase(p, ev) for n, p in preds.items()}, names=["model"])
    boot = pd.DataFrame([{"baseline": b, "metric": m, **bootstrap_diff(preds["domain"], preds[b], ev, metric=m)}
                         for b in [*BASELINES, "domain_elo"] for m in ("brier", "log_loss")])
    wide = ev[KEY + ["date", "match_winner"]].copy()
    for n, p in preds.items():
        wide = wide.merge(p.rename(columns={"p1_win": n}), on=KEY)
    metrics.to_csv(out / f"metrics_{name}.csv", index_label="model")
    phases.to_csv(out / f"phase_{name}.csv")
    boot.to_csv(out / f"bootstrap_{name}.csv", index=False)
    wide.to_csv(out / f"predictions_{name}.csv.gz", index=False)
    print(f"\n=== {name}: {ev.match_id.nunique()} matches, {len(ev)} points "
          f"(train {len(train_ids)} matches, {time.time() - t0:.0f}s)")
    print(metrics[["brier", "log_loss", "ece", "accuracy", "prematch_brier", "prematch_log_loss"]]
          .to_string(float_format="%.4f"))
    print("domain minus baseline (negative = domain better), 95% CI over matches:")
    print(boot.to_string(index=False, float_format="%.4f"))
    return metrics


def main():
    project = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", type=Path, default=[project / "data/processed", project / "data/web2026"])
    ap.add_argument("--paris", type=Path, default=project / "data/paris2026")
    ap.add_argument("--config", type=Path, default=project / "M1/results/cleaned_backtest/chosen_config.json")
    ap.add_argument("--test-start", default="2025-01-01")
    ap.add_argument("--out", type=Path, default=project / "M1/results/official")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    c = json.loads(args.config.read_text())
    cfg, k_gap, n0 = RatingConfig(**c["rating"]), c["k_gap"], c["n0"]

    data = [d for d in args.data if d.exists()]
    matches, points, serve = load_all(*data)
    test = eval_matches(matches, args.test_start, "2026-10-31")  # Paris 2026 is scored separately
    blend, scores = tune_elo_blend(matches, serve, cfg, k_gap)
    print(f"Elo blend weight on domain log-odds (2024 validation): {blend}  "
          + " ".join(f"{a}:{v:.4f}" for a, v in scores.items()))
    summary = {"config": str(args.config), "data": [str(d) for d in data], "elo_blend": blend,
               "elo_blend_val_log_loss": scores}
    summary["walkforward"] = evaluate("walkforward", matches, points, serve, test, args.test_start,
                                      cfg, k_gap, n0, blend, args.out).to_dict("index")
    test_in = test[test.indoor]
    summary["walkforward_indoor"] = evaluate("walkforward_indoor", matches, points, serve, test_in,
                                             args.test_start, cfg, k_gap, n0, blend, args.out).to_dict("index")
    if args.paris.exists():
        matches, points, serve = load_all(*data, args.paris)
        paris = matches[matches.tournament.eq("Paris Masters") & (matches.date >= "2026-10-01")
                        & matches.evaluation_eligible].copy()
        paris["month"] = paris.date.min()  # one fit, on everything before the tournament
        summary["paris2026"] = evaluate("paris2026", matches, points, serve, paris, paris.date.min(),
                                        cfg, k_gap, n0, blend, args.out).to_dict("index")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
