"""Compatible loader for the Match Charting Project (men's) used by the forecasting model.

Josh's mcp_pipeline.py is the source of truth for cleaning.
The public three-table interface is preserved for Emma and Lucy:

  matches : one row per match
      match_id, date (Timestamp), tournament, surface, indoor (bool), best_of,
      final_set_rule ("tb7" | "tb10" | "adv"), p1, p2, tour_level (bool)
  serve   : one row per (match, server)
      match_id, date, server, returner, surface, indoor, n (points served), won
  points  : one row per point, with the pre-point score from p1's perspective
      match_id, pt, sets1, sets2, games1, games2, pts1, pts2, p1_serving,
      in_tiebreak, p1_won
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# Indoor events (hard courts). The MCP "Surface" column does not record indoor/outdoor.
INDOOR_EVENTS = {
    "Paris Masters", "Paris", "Tour Finals", "Masters Cup", "Masters", "Rotterdam", "Basel",
    "Vienna", "Davis Cup Finals", "Marseille", "Stockholm", "Stockholm Masters", "Montpellier",
    "Antwerp", "Metz", "Moscow", "NextGen Finals", "Young Masters", "St Petersburg",
    "Grand Slam Cup", "Sofia", "Astana", "Memphis", "Dallas", "New York", "Long Island",
    "Madrid Masters",  # Madrid was indoor hard 2002-2008 (later rows are clay)
    "Stuttgart Masters", "Essen Masters", "Tokyo Indoor", "Stuttgart Indoor", "Lyon", "Milan",
    "Brussels", "Belgrade", "Zagreb", "Laver Cup", "Philadelphia", "Cologne", "Wembley",
    "Sydney Indoor", "Dallas WCT", "Gijon", "Florence", "San Jose", "Six Kings Slam",
    "Stuttgart Classic", "Chicago", "Suntory Cup", "Almaty",
}

NON_TOUR_PATTERNS = re.compile(r"(?: CH$|^ITF|Juniors|EXH|NCAA|^USA F|Six Kings|Laver Cup|"
                               r"Kooyong|Hopman|French Club|Suntory|Stratton)", re.I)

POINT_MAP = {"0": 0, "15": 1, "30": 2, "40": 3, "AD": 4}

FINAL_SET_RULE = {"1": "tb7", "A": "tb10", "0": "adv"}


def load_matches(mcp_dir: str | Path) -> pd.DataFrame:
    """Clean supported men's singles metadata using Josh's pipeline."""
    from .mcp_pipeline import clean_matches
    return clean_matches(mcp_dir)


def load_points(mcp_dir: str | Path, matches: pd.DataFrame) -> pd.DataFrame:
    """Return replay-validated complete histories and valid unfinished prefixes."""
    from .mcp_pipeline import clean_points
    return clean_points(mcp_dir, matches)[0]


def serve_table(matches: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """Aggregate charted serve points; omit outcome-only rows and penalties."""
    if "point_kind" in points:
        points = points[points["point_kind"].eq("charted")]
    g = points.groupby(["match_id", "p1_serving"]).agg(
        n=("p1_won", "size"), p1_won=("p1_won", "sum")).reset_index()
    g = g.merge(matches[["match_id", "date", "surface", "indoor", "p1", "p2", "tour_level"]],
                on="match_id", validate="many_to_one")
    g["server"] = np.where(g["p1_serving"], g["p1"], g["p2"])
    g["returner"] = np.where(g["p1_serving"], g["p2"], g["p1"])
    g["won"] = np.where(g["p1_serving"], g["p1_won"], g["n"] - g["p1_won"])
    return g[["match_id", "date", "surface", "indoor", "tour_level", "server", "returner",
              "n", "won"]]


def match_winners(points: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Only contiguous, fully validated matches receive winner labels."""
    from .mcp_pipeline import clean_winners
    return clean_winners(points, matches)


def load_all(mcp_dir: str | Path, *extra_dirs: str | Path):
    """Josh's cleaned matches, points, serve; accepts raw or processed data.

    Extra directories are appended (earlier directories win on duplicate match ids)."""
    from .mcp_pipeline import load_all as load_clean
    return load_clean(mcp_dir, *extra_dirs)
