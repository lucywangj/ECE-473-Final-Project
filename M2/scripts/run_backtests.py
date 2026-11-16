"""Run all five existing models on the cleaned historical or Paris holdout."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M1"))
from threadpoolctl import threadpool_limits
from evaluation.pipeline import file_hash, load_config, run_backtest
from paris_forecast.data import load_all
from paris_forecast.tml import load_results, load_supplement


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["historical", "paris"], default="historical")
    ap.add_argument("--history", type=Path, default=ROOT / "data/processed")
    ap.add_argument("--paris", type=Path, default=ROOT / "data/paris_2026/processed")
    ap.add_argument("--config", type=Path, default=ROOT / "M1/results/chosen_config.json")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default="2026-06-01", help="Exclusive historical holdout end")
    ap.add_argument("--tml", type=Path, help="TennisMyLife supplement dir (M1/scripts/prepare_tml.py)")
    ap.add_argument("--tml-levels", nargs="+", default=["tour", "challenger", "qualifying"])
    ap.add_argument("--tml-domain-only", action="store_true",
                    help="ablation: TML serve rows for the domain model, no TML results for baselines")
    ap.add_argument("--refit", choices=["monthly", "daily"], default="monthly",
                    help="daily: every model refits before each test day on earlier results")
    ap.add_argument("--smoke", action="store_true", help="Three-match check; never official results")
    args = ap.parse_args()
    out = args.out or ROOT / "M2/results" / (args.dataset + ("_smoke" if args.smoke else ""))
    provenance = {"config_sha256": file_hash(args.config),
                  "history_manifest_sha256": file_hash(args.history / "quality_report.json"),
                  "code_hashes": {str(p.relative_to(ROOT)): file_hash(p) for base in [ROOT / "M1", ROOT / "M2"]
                                  for p in sorted(base.rglob("*.py"))}}
    for name in ["matches.csv", "points.csv.gz", "serve.csv"]:
        provenance["history_" + name] = file_hash(args.history / name)
    history = load_all(args.history)
    supplement = results = None
    if args.tml:
        supplement = load_supplement(args.tml, args.tml_levels)
        if not args.tml_domain_only:
            results = load_results(args.tml, args.tml_levels)
            provenance["tml_results_sha256"] = file_hash(args.tml / "results.csv")
        provenance["tml_manifest_sha256"] = file_hash(args.tml / "quality_report.json")
        provenance["tml_serve_sha256"] = file_hash(args.tml / "serve.csv")
    event = None
    if args.dataset == "paris":
        event = load_all(args.paris)
        provenance["paris_manifest_sha256"] = file_hash(args.paris / "quality_report.json")
    with threadpool_limits(limits=1):
        result = run_backtest(history, event, out, load_config(args.config),
                              start=args.start, end=args.end, smoke=args.smoke, provenance=provenance,
                              supplement=supplement, results=results, refit=args.refit)
    print(result.to_string(index=False))
    print("Saved:", out)


if __name__ == "__main__":
    main()
