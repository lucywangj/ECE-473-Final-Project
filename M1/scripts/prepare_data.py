"""Clean the MCP once; reuse the resulting directory in Emma and Lucy's code."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paris_forecast.mcp_pipeline import build_dataset, save_dataset


def main():
    project = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mcp", type=Path, default=project / "data/tennis_MatchChartingProject")
    ap.add_argument("--out", type=Path, default=project / "data/processed")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing processed build")
    args = ap.parse_args()
    start = time.monotonic()
    # Full coursework builds require both aggregate sources; the Python loader
    # can also handle smaller point-only extracts with an explicit audit entry.
    for name in ["charting-m-matches.csv", "charting-m-stats-Overview.csv", "charting-m-stats-ServeBasics.csv"]:
        if not (args.mcp / name).is_file():
            ap.error(f"Missing {args.mcp / name}; point --mcp at the MCP repository root")
    data = build_dataset(args.mcp)
    report = save_dataset(data, args.out, overwrite=args.overwrite)
    print(json.dumps(report["counts"], indent=2))
    print(f"Saved cleaned data to {args.out} in {time.monotonic() - start:.1f}s")
    print("Inspect audit.csv and quality_report.json for exclusions and source checksums.")


if __name__ == "__main__":
    main()
