"""Fetch charted matches from tennisabstract.com and clean them like the MCP CSVs.

Use this for matches charted on the website but not yet in the GitHub repository
(e.g. Paris Masters 2026). Pages are cached, so reruns make no requests unless
--refresh is given.

Examples (from the project root)
  python M1/scripts/fetch_tennisabstract.py                      # Paris Masters 2026
  python M1/scripts/fetch_tennisabstract.py --pattern "^2025\\d{4}-M-Basel-" --out data/basel2025
  python M1/scripts/fetch_tennisabstract.py --pattern "^2026(052[2-9]|053|0[6-9]|10)" --out data/web2026
  python M1/scripts/fetch_tennisabstract.py --ids 20261107-M-Paris_Masters-SF-Casper_Ruud-Carlos_Alcaraz
"""
from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paris_forecast.mcp_pipeline import build_dataset, save_dataset  # noqa: E402
from paris_forecast.tennisabstract import (INDEX_URL, PAGE_URL, match_ids, parse_page,  # noqa: E402
                                           to_raw_frames)

USER_AGENT = "ECE-473 course project (tennis forecasting; cached, rate-limited)"
# Men's Slams since 2022: best of 5, 10-point tiebreak at 6-6 in the fifth set.
SLAMS = {"Australian_Open", "Roland_Garros", "Wimbledon", "US_Open"}


def match_format(mid: str, best_of: str, final_tb: str) -> tuple[int, str]:
    if best_of != "auto":
        return int(best_of), final_tb
    return (5, "A") if mid.split("-")[2] in SLAMS else (3, "1")


def fetch(url: str, path: Path, refresh: bool, delay: float) -> str:
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    time.sleep(delay)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        text = r.read().decode("utf-8", errors="replace")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def main():
    project = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pattern", default=r"^2026\d{4}-M-Paris_Masters-",
                    help="regex selecting match ids from the charting index")
    ap.add_argument("--ids", nargs="*", help="explicit match ids (skips the index)")
    ap.add_argument("--cache", type=Path, default=project / "data/tennisabstract_cache")
    ap.add_argument("--raw-out", type=Path, default=project / "data/tennisabstract_raw",
                    help="raw MCP-shaped CSVs, kept for inspection")
    ap.add_argument("--out", type=Path, default=project / "data/paris2026")
    ap.add_argument("--best-of", default="auto",
                    help="3 or 5; 'auto' = Slams best of 5 with final 10-pt tiebreak, else best of 3")
    ap.add_argument("--final-tb", default="1", help="MCP 'Final TB?' code (1, A or 0) when --best-of is set")
    ap.add_argument("--surface", default="Hard", help="fallback when the page does not state it")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between uncached requests")
    ap.add_argument("--refresh", action="store_true", help="re-download cached pages")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing --out build")
    args = ap.parse_args()

    ids = args.ids
    if not ids:
        # The index changes as matches are charted, so refetch it unless pages are pinned by --ids.
        index = fetch(INDEX_URL, args.cache / "meta.html", True, 0)
        ids = match_ids(index, args.pattern)
    if not ids:
        ap.error(f"No charted matches match {args.pattern!r}")
    parsed = []
    for mid in ids:
        page = fetch(PAGE_URL.format(mid), args.cache / f"{mid}.html", args.refresh, args.delay)
        try:
            best_of, final_tb = match_format(mid, args.best_of, args.final_tb)
            parsed.append(parse_page(mid, page, best_of=best_of, final_tb=final_tb,
                                     surface=args.surface))
        except (ValueError, KeyError) as e:
            print(f"skipped {mid}: {e}")
    if not parsed:
        ap.error("No pages could be parsed")

    matches, points, serve = to_raw_frames(parsed)
    raw = args.raw_out
    raw.mkdir(parents=True, exist_ok=True)
    matches.to_csv(raw / "charting-m-matches.csv", index=False)
    points.to_csv(raw / "charting-m-points-tennisabstract.csv", index=False)
    serve.to_csv(raw / "charting-m-stats-ServeBasics.csv", index=False)
    (raw / "source_revision.json").write_text(json.dumps(
        {"commit": None, "source": "https://www.tennisabstract.com/charting/",
         "fetched": date.today().isoformat(), "match_ids": ids}, indent=2) + "\n")

    data = build_dataset(raw)
    report = save_dataset(data, args.out, overwrite=args.overwrite)
    with (args.out / "ATTRIBUTION.md").open("a", encoding="utf-8") as f:
        f.write("\nThese matches were read from the charting pages at "
                "https://www.tennisabstract.com/charting/ (same project and licence) before\n"
                "their release in the GitHub repository. Point winners are inferred from the\n"
                "score sequence; see M1/paris_forecast/tennisabstract.py.\n")
    m = data.matches
    print(m[["match_id", "point_status", "p1_wins", "evaluation_eligible"]].to_string(index=False))
    print(json.dumps(report["counts"], indent=2))
    print(f"Saved cleaned data to {args.out}; see audit.csv for any exclusions.")


if __name__ == "__main__":
    main()
