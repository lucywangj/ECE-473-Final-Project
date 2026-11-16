"""Build a local results dashboard from M2/results into M2/site/index.html.

    python M2/site/build.py            # write index.html, open it in a browser
    python M2/site/build.py --serve    # also serve it at http://127.0.0.1:8473

The page is a single self-contained file (no CDN, no network), so it can be
opened straight from disk. index.html is generated and git-ignored.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import webbrowser
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
MODELS = ["domain", "logistic", "point_share", "elo", "constant"]

# (id, label, description, folder prefix)
RUNS = [
    ("m2", "Milestone II (MCP only)",
     "Committed Milestone II results: Match Charting Project history only, monthly refits.", ""),
    ("tml_monthly", "TML, monthly refits",
     "TennisMyLife history for every model (serve totals for the domain model, results for every Elo); "
     "models refit on the 1st of each month, Paris frozen before the event.", "tml_monthly/"),
    ("tml_daily", "TML, daily refits",
     "TennisMyLife history for every model; every model refits before each test day on all earlier "
     "results (Paris: earlier rounds join the history).", "tml_daily/"),
]
DATASETS = [("holdout", "Holdout 2025-01 to 2026-05", "historical", "mm_historical"),
            ("paris", "Paris Masters 2026", "paris", "mm_paris")]


def records(df: pd.DataFrame, digits: int = 6) -> list[dict]:
    return json.loads(df.round(digits).to_json(orient="records"))


def load_dataset(folder: Path) -> dict:
    """Match list and per-point score/outcome, shared by every run of this dataset."""
    m = pd.read_csv(folder / "matches.csv", parse_dates=["date"])
    ev = pd.read_csv(folder / "evaluation_points.csv.gz").sort_values(["match_id", "pt"])
    winners = ev.groupby("match_id").match_winner.first()
    matches = [{"id": r.match_id, "date": f"{r.date:%Y-%m-%d}", "tournament": r.tournament,
                "round": r.round, "p1": r.p1, "p2": r.p2, "best_of": int(r.best_of),
                "winner": int(winners.get(r.match_id, 0))}
               for r in m.sort_values(["date", "match_id"]).itertuples()]
    cols = ["set1", "set2", "games1", "games2", "pts1", "pts2", "server", "point_winner"]
    points = {mid: g[cols].astype(int).to_numpy().T.tolist() for mid, g in ev.groupby("match_id", sort=False)}
    return {"matches": matches, "points": points}


def load_run(prefix: str, bundle: str, mm: str) -> dict | None:
    b, s = RESULTS / (prefix + bundle), RESULTS / (prefix + mm)
    if not (b / "forecast_metrics.csv").exists() or not (s / "mm_summary.csv").exists():
        return None
    sub = lambda df: df[df.subset.eq("all_hard")].drop(columns="subset")
    panel = pd.read_csv(b / "forecast_panel.csv.gz").sort_values(["match_id", "pt"])
    summary = pd.read_csv(s / "mm_summary.csv", index_col=0).rename_axis("model").reset_index()
    pnl = pd.read_csv(s / "mm_pnl_per_match.csv").set_index("match_id")
    cp = pd.read_csv(s / "mm_pnl_by_counterparty.csv", index_col=0).rename_axis("model").reset_index()
    folds = pd.read_csv(b / "folds.csv")
    manifest = json.loads((b / "run_manifest.json").read_text(encoding="utf-8"))
    return {
        "forecast": records(sub(pd.read_csv(b / "forecast_metrics.csv"))),
        "boot": records(sub(pd.read_csv(b / "bootstrap_domain_minus_baseline.csv"))),
        "calibration": records(sub(pd.read_csv(b / "calibration.csv"))),
        "phase": records(sub(pd.read_csv(b / "metrics_by_phase.csv"))),
        "mm": records(summary[["model", "jump_mult", "base_half_spread", "mean_pnl", "std_pnl",
                               "sharpe_per_match", "hit_rate", "var_0.05", "cvar_0.05", "worst_match",
                               "max_drawdown", "mean_spread", "volume", "prematch_pnl", "inplay_pnl"]]),
        "diffs": records(pd.read_csv(s / "mm_paired_diffs.csv")),
        "counterparty": records(cp[["model", "informed", "latency", "noise", "total"]]),
        "pnl": {mid: [round(float(row[m]), 3) for m in MODELS] for mid, row in pnl.iterrows()},
        "panel": {mid: [g[m].round(4).tolist() for m in MODELS] for mid, g in panel.groupby("match_id", sort=False)},
        "info": {"protocol": manifest.get("protocol"), "n_folds": len(folds),
                 "n_train_first": int(folds.n_train_matches.iloc[0]),
                 "n_train_last": int(folds.n_train_matches.iloc[-1]),
                 "n_tml_serve_last": int(folds.get("n_domain_supplement_matches", pd.Series([0])).iloc[-1]),
                 "n_tml_results_last": int(folds.get("n_baseline_history_matches", pd.Series([0])).iloc[-1])},
    }


def build() -> Path:
    data = {"models": MODELS, "runs": [], "datasets": {}, "results": {}}
    for ds, label, bundle, _ in DATASETS:
        source = next(RESULTS / (p + bundle) for *_, p in RUNS if (RESULTS / (p + bundle) / "matches.csv").exists())
        data["datasets"][ds] = {"label": label, **load_dataset(source)}
    for rid, label, desc, prefix in RUNS:
        runs = {ds: load_run(prefix, bundle, mm) for ds, _, bundle, mm in DATASETS}
        if all(v is None for v in runs.values()):
            continue
        data["runs"].append({"id": rid, "label": label, "description": desc})
        data["results"][rid] = runs
        print(f"loaded {rid}: " + ", ".join(ds for ds, v in runs.items() if v))
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = (HERE / "template.html").read_text(encoding="utf-8").replace("/*__DATA__*/null", payload)
    out = HERE / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serve", action="store_true", help="serve on 127.0.0.1 instead of opening the file")
    ap.add_argument("--port", type=int, default=8473)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    out = build()
    if args.serve:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(HERE))
        with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            url = f"http://127.0.0.1:{args.port}/index.html"
            print(f"serving {url} (Ctrl+C to stop)")
            if not args.no_open:
                webbrowser.open(url)
            server.serve_forever()
    elif not args.no_open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
