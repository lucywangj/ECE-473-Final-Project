"""Build the TennisMyLife serve supplement used by the domain model.

Raw TML CSVs may not be redistributed, so they live in the git-ignored
data/tennismylife/ directory and are rebuilt here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from paris_forecast.tml import LEVEL_FILES, build_supplement, download, save_supplement


def main():
    project = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=project / "data/tennismylife/raw")
    ap.add_argument("--out", type=Path, default=project / "data/tennismylife/processed")
    ap.add_argument("--first-year", type=int, default=2018)
    ap.add_argument("--last-year", type=int, default=2026)
    ap.add_argument("--levels", nargs="+", choices=list(LEVEL_FILES), default=list(LEVEL_FILES))
    ap.add_argument("--download", action="store_true", help="fetch the yearly CSVs first")
    ap.add_argument("--mcp", type=Path, default=project / "data/processed",
                    help="processed MCP directory whose player spellings TML names are mapped onto")
    ap.add_argument("--paris", type=Path, default=project / "data/paris_2026/processed")
    args = ap.parse_args()
    years = range(args.first_year, args.last_year + 1)
    if args.download:
        download(args.raw, years, args.levels)
    names = set(pd.read_csv(args.mcp / "serve.csv", usecols=["server"]).server)
    if (args.paris / "matches.csv").exists():
        paris = pd.read_csv(args.paris / "matches.csv", usecols=["p1", "p2"])
        names |= set(paris.p1) | set(paris.p2)
    serve, results, audit = build_supplement(args.raw, years, args.levels, canonical_names=names)
    report = save_supplement(serve, results, audit, args.raw, args.out, years, args.levels)
    print(json.dumps({k: report[k] for k in ["audit", "date_range", "rows_by_level"]}, indent=2))
    print(f"Saved TML supplement to {args.out}")


if __name__ == "__main__":
    main()
