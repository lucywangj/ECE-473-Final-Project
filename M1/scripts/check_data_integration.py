"""Small end-to-end compatibility check, NOT a tuned performance backtest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.baselines import BASELINES
from evaluation.metrics.forecast import compare_models
from evaluation.schema import KEY, check_predictions, from_paris_tables
from paris_forecast.data import load_all
from paris_forecast.markov import MatchFormat
from paris_forecast.model import ParisForecaster


def main():
    project = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=project / "data/processed")
    ap.add_argument("--out", type=Path, default=project / "M1/results/data_pipeline_smoke")
    ap.add_argument("--asof", default="2025-01-01")
    ap.add_argument("--train-matches", type=int, default=200)
    ap.add_argument("--test-matches", type=int, default=12)
    args = ap.parse_args()
    if args.train_matches < 1 or args.test_matches < 1:
        ap.error("Match limits must be positive")
    matches, points, serve = load_all(args.data)
    eligible = matches[matches.evaluation_eligible & matches.tour_level & matches.surface.eq("Hard")]
    eligible = eligible.sort_values(["date", "match_id"])
    asof = pd.Timestamp(args.asof)
    train_ids = eligible[eligible.date < asof].tail(args.train_matches).match_id
    test_matches = eligible[eligible.date >= asof].head(args.test_matches)
    if train_ids.empty or test_matches.empty:
        ap.error("No train/test matches for this cutoff")
    selected = matches[matches.match_id.isin(set(train_ids) | set(test_matches.match_id))]
    pts = from_paris_tables(selected, points[points.match_id.isin(selected.match_id)])
    train, test = pts[pts.match_id.isin(train_ids)], pts[pts.match_id.isin(test_matches.match_id)]
    predictions = {name: cls().fit(train).predict(test) for name, cls in BASELINES.items()}
    # Identical selected historical matches for every model; never train on test totals.
    historical = serve[serve.match_id.isin(train_ids) & (serve.date < asof)]
    model = ParisForecaster().fit(historical, asof=asof)
    domain = []
    for m in test_matches.itertuples(index=False):
        raw = points[points.match_id.eq(m.match_id)].sort_values("pt")
        keys = test[test.match_id.eq(m.match_id)][KEY].sort_values("pt").copy()
        keys["p1_win"] = model.inplay_path(m.p1, m.p2, raw,
                                           fmt=MatchFormat(int(m.best_of), m.final_set_rule),
                                           surface=m.surface, indoor=bool(m.indoor))
        domain.append(keys)
    predictions["domain"] = pd.concat(domain, ignore_index=True)
    for pred in predictions.values():
        check_predictions(pred, test)
        if not np.isfinite(pred.p1_win).all():
            raise ValueError("Non-finite predictions")
    metrics = compare_models(predictions, test)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.out / "smoke_metrics.csv", index_label="model")
    combined = pd.concat([v.assign(model=k) for k, v in predictions.items()], ignore_index=True)
    combined.to_csv(args.out / "smoke_predictions.csv", index=False)
    report = {"purpose": "Compatibility smoke test; not official performance evaluation or retuning",
              "asof": str(asof.date()), "train_matches": len(train_ids),
              "test_matches": len(test_matches), "train_points": len(train), "test_points": len(test),
              "models": list(predictions), "all_predictions_valid_and_aligned": True,
              "train_match_ids": train_ids.tolist(), "test_match_ids": test_matches.match_id.tolist()}
    (args.out / "integration_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(metrics.to_string())
    print(f"All five model outputs align with Lucy's (match_id, pt) keys. Saved to {args.out}")


if __name__ == "__main__":
    main()
