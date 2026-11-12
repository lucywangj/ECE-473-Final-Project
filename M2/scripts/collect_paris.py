"""Collect public Paris 2026 main-draw score sequences and validate every match."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M1"))
import pandas as pd
from paris_forecast.paris_2026 import build, collect


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh", action="store_true", help="Download current source pages; default rebuilds bundled snapshots offline")
    ap.add_argument("--raw", type=Path, default=ROOT / "data/paris_2026/raw")
    ap.add_argument("--out", type=Path, default=ROOT / "data/paris_2026/processed")
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache/paris_html")
    ap.add_argument("--history", type=Path, default=ROOT / "data/processed/matches.csv")
    args = ap.parse_args()
    if args.refresh:
        collect(args.raw, args.cache)
    history = pd.read_csv(args.history)
    report = build(args.raw, args.out, history)
    print(json.dumps({k: report[k] for k in ["validated_matches", "validated_points", "statuses"]}, indent=2))
    if report["statuses"].get("unavailable", 0) or report["statuses"].get("quarantined", 0):
        print("Incomplete coverage: inspect coverage.csv; no missing points have been synthesized.")


if __name__ == "__main__":
    main()
