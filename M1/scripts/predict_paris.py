"""Pre-match prices for Paris Masters 2026 match-ups.

Examples
  python scripts/predict_paris.py "Jannik Sinner" "Alexander Zverev"
  python scripts/predict_paris.py --pairs draw_r1.csv        # columns: player_a, player_b
  python scripts/predict_paris.py --list-players | head      # names as they appear in the MCP

Uses the hyper-parameters saved by backtest_sanity.py (results/chosen_config.json) and
fits on every charted point before --asof (default: tournament start, 2026-10-31).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paris_forecast.data import load_all  # noqa: E402
from paris_forecast.model import ForecasterConfig, ParisForecaster  # noqa: E402
from paris_forecast.ratings import RatingConfig  # noqa: E402
from paris_forecast.tml import drop_mcp_overlap, load_supplement  # noqa: E402


def load_forecaster(serve, asof, config_path):
    cfg = ForecasterConfig()
    p = Path(config_path)
    if p.exists():
        c = json.loads(p.read_text())
        cfg = ForecasterConfig(rating=RatingConfig(**c["rating"]), k_gap=c["k_gap"], n0=c["n0"])
    return ParisForecaster(cfg).fit(serve, asof)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("players", nargs="*")
    ap.add_argument("--pairs")
    ap.add_argument("--mcp", default="../data/tennis_MatchChartingProject")
    ap.add_argument("--asof", default="2026-10-31")
    ap.add_argument("--config", default="results/chosen_config.json")
    ap.add_argument("--tml", help="TennisMyLife supplement dir (scripts/prepare_tml.py)")
    ap.add_argument("--list-players", action="store_true")
    args = ap.parse_args()

    _, _, serve = load_all(args.mcp)
    if args.tml:
        extra = load_supplement(args.tml)
        extra = drop_mcp_overlap(extra[extra.date < pd.Timestamp(args.asof)], serve)
        serve = pd.concat([serve, extra[serve.columns.intersection(extra.columns)]], ignore_index=True)
    f = load_forecaster(serve, args.asof, args.config)
    if args.list_players:
        print(f.ratings.player_table().to_string(index=False))
        return
    if args.pairs:
        pairs = pd.read_csv(args.pairs)[["player_a", "player_b"]].values.tolist()
    elif len(args.players) == 2:
        pairs = [args.players]
    else:
        ap.error("give two player names or --pairs")
    rows = [f.quote(a, b) for a, b in pairs]
    out = pd.DataFrame(rows)
    out["warning"] = out["known_players"].map(
        lambda d: "" if all(d.values()) else "unknown: " + ", ".join(k for k, v in d.items() if not v))
    print(out.drop(columns="known_players").to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
