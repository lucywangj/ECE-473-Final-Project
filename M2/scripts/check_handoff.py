"""Check every saved prediction and replay a quote/result/settlement stream."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M1"))
import pandas as pd
from evaluation.pipeline import MODELS, file_hash, replay_events
from evaluation.schema import check_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["historical", "paris"], default="paris")
    args = parser.parse_args()
    root = ROOT / "M2/results" / args.dataset
    manifest = json.loads((root / "run_manifest.json").read_text())
    for name, digest in manifest["outputs"].items():
        if file_hash(root / name) != digest:
            raise ValueError("Output changed after run: " + name)
    points = pd.read_csv(root / "evaluation_points.csv.gz")
    for name in MODELS:
        check_predictions(pd.read_csv(root / f"predictions_{name}.csv.gz"), points)
    frames = [pd.read_csv(root / name) for name in [
        "features.csv.gz", "forecast_panel.csv.gz", "point_outcomes.csv.gz", "settlements.csv"]]
    counts = {"quote": 0, "point_result": 0, "settlement": 0}
    for event in replay_events(*frames):
        counts[event["type"]] += 1
    assert counts["quote"] == counts["point_result"] == manifest["n_test_points"]
    assert counts["settlement"] == manifest["n_test_matches"]
    print(args.dataset, counts)
    print("All five predictions align; replay events contain no outcomes at quote time.")


if __name__ == "__main__":
    main()
