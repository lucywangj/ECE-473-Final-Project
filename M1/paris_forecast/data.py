"""Thin loader for the Match Charting Project (men's) used by the forecasting model.

This is deliberately minimal: Josh's pipeline is the source of truth for cleaning.
The model only needs two tables, and any pipeline that produces them can be swapped in:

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
    "Stuttgart Classic", "Chicago", "Suntory Cup",
}

NON_TOUR_PATTERNS = re.compile(r"(?: CH$|^ITF|Juniors|EXH|NCAA|^USA F|Six Kings|Laver Cup|"
                               r"Kooyong|Hopman|French Club|Suntory|Stratton)", re.I)

POINT_MAP = {"0": 0, "15": 1, "30": 2, "40": 3, "AD": 4}

FINAL_SET_RULE = {"1": "tb7", "A": "tb10", "0": "adv"}


def _clean_tourney(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).replace("_", " ")).strip()


def load_matches(mcp_dir: str | Path) -> pd.DataFrame:
    mcp_dir = Path(mcp_dir)
    m = pd.read_csv(mcp_dir / "charting-m-matches.csv", encoding="latin-1", dtype=str)
    m = m.rename(columns={"Player 1": "p1", "Player 2": "p2", "Tournament": "tournament",
                          "Surface": "surface", "Best of": "best_of", "Final TB?": "final_tb",
                          "Round": "round"})
    m["date"] = pd.to_datetime(m["Date"], format="%Y%m%d", errors="coerce")
    m["tournament"] = m["tournament"].map(_clean_tourney)
    m["p1"] = m["p1"].str.strip()
    m["p2"] = m["p2"].str.strip()
    m["best_of"] = pd.to_numeric(m["best_of"], errors="coerce")
    m["final_tb"] = m["final_tb"].fillna("").str.strip()
    m["final_set_rule"] = m["final_tb"].map(FINAL_SET_RULE).fillna("tb7")
    m = m[m["date"].notna() & m["best_of"].isin([3, 5])
          & m["surface"].isin(["Hard", "Clay", "Grass"])].copy()
    m["best_of"] = m["best_of"].astype(int)
    m["indoor"] = (m["surface"] == "Hard") & m["tournament"].isin(INDOOR_EVENTS)
    # Madrid moved to clay in 2009 - rows are already labelled Clay, so the Hard filter handles it
    m["tour_level"] = ~m["tournament"].str.contains(NON_TOUR_PATTERNS)
    return m[["match_id", "date", "tournament", "round", "surface", "indoor", "best_of",
              "final_set_rule", "final_tb", "p1", "p2", "tour_level"]].reset_index(drop=True)


def _parse_pts(pts: str, in_tb: bool):
    """Return (server points, returner points) or None."""
    if not isinstance(pts, str) or "-" not in pts:
        return None
    a, b = pts.split("-", 1)
    if in_tb:
        try:
            return int(a), int(b)
        except ValueError:
            return None
    if a not in POINT_MAP or b not in POINT_MAP:
        return None
    return POINT_MAP[a], POINT_MAP[b]


def load_points(mcp_dir: str | Path, matches: pd.DataFrame) -> pd.DataFrame:
    mcp_dir = Path(mcp_dir)
    files = sorted(mcp_dir.glob("charting-m-points*.csv"))
    use = ["match_id", "Pt", "Set1", "Set2", "Gm1", "Gm2", "Pts", "Svr", "PtWinner"]
    pts = pd.concat([pd.read_csv(f, encoding="latin-1", usecols=use, dtype=str) for f in files],
                    ignore_index=True)
    pts = pts[pts["match_id"].isin(matches["match_id"])]
    for c in ["Pt", "Set1", "Set2", "Gm1", "Gm2", "Svr", "PtWinner"]:
        pts[c] = pd.to_numeric(pts[c], errors="coerce")
    pts = pts.dropna(subset=["Pt", "Set1", "Set2", "Gm1", "Gm2", "Svr", "PtWinner"])
    pts = pts[pts["Svr"].isin([1, 2]) & pts["PtWinner"].isin([1, 2])]
    pts = pts.drop_duplicates(["match_id", "Pt"]).sort_values(["match_id", "Pt"])

    rule = matches.set_index("match_id")["final_set_rule"]
    bo = matches.set_index("match_id")["best_of"]
    final_set = (pts["Set1"] + pts["Set2"]) == (pts["match_id"].map(bo) - 1)
    adv_final = final_set & (pts["match_id"].map(rule) == "adv")
    in_tb = (pts["Gm1"] == 6) & (pts["Gm2"] == 6) & ~adv_final

    parsed = [_parse_pts(p, t) for p, t in zip(pts["Pts"].values, in_tb.values)]
    ok = np.array([x is not None for x in parsed])
    srv_pts = np.array([x[0] if x else -1 for x in parsed])
    ret_pts = np.array([x[1] if x else -1 for x in parsed])
    p1_serving = (pts["Svr"].values == 1)

    out = pd.DataFrame({
        "match_id": pts["match_id"].values,
        "pt": pts["Pt"].values.astype(int),
        "sets1": pts["Set1"].values.astype(int),
        "sets2": pts["Set2"].values.astype(int),
        "games1": pts["Gm1"].values.astype(int),
        "games2": pts["Gm2"].values.astype(int),
        "pts1": np.where(p1_serving, srv_pts, ret_pts),
        "pts2": np.where(p1_serving, ret_pts, srv_pts),
        "p1_serving": p1_serving,
        "in_tiebreak": in_tb.values,
        "p1_won": pts["PtWinner"].values == 1,
        "state_ok": ok,
    })
    return out


def serve_table(matches: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to points served / won per (match, server)."""
    g = points.groupby(["match_id", "p1_serving"]).agg(
        n=("p1_won", "size"), p1_won=("p1_won", "sum")).reset_index()
    g = g.merge(matches[["match_id", "date", "surface", "indoor", "p1", "p2", "tour_level"]],
                on="match_id")
    g["server"] = np.where(g["p1_serving"], g["p1"], g["p2"])
    g["returner"] = np.where(g["p1_serving"], g["p2"], g["p1"])
    g["won"] = np.where(g["p1_serving"], g["p1_won"], g["n"] - g["p1_won"])
    return g[["match_id", "date", "surface", "indoor", "tour_level", "server", "returner",
              "n", "won"]]


def match_winners(points: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Infer the winner of each fully charted match from the final recorded point.

    A match is kept only if the last point completes the match (so retirements and
    partially charted matches are dropped from outcome-based evaluation).
    """
    last = points.sort_values("pt").groupby("match_id").tail(1).merge(
        matches[["match_id", "best_of", "final_set_rule"]], on="match_id")
    from .markov import MatchFormat, ScoreState, win_prob_at_state  # local import
    rows = []
    for r in last.itertuples(index=False):
        if not r.state_ok:
            continue
        fmt = MatchFormat(int(r.best_of), r.final_set_rule)
        st = ScoreState(r.sets1, r.sets2, r.games1, r.games2, r.pts1, r.pts2,
                        bool(r.p1_serving), bool(r.in_tiebreak))
        # With p=1 for the eventual point winner, the match must be decided by this point.
        # Probability of p1 winning given p1 wins this point, with "certain" serve values
        # is not what we want; instead check the score itself:
        p_if_p1 = _after_point_decided(st, True, fmt)
        p_if_p2 = _after_point_decided(st, False, fmt)
        if r.p1_won and p_if_p1:
            rows.append((r.match_id, 1))
        elif (not r.p1_won) and p_if_p2:
            rows.append((r.match_id, 0))
    return pd.DataFrame(rows, columns=["match_id", "p1_wins"])


def _after_point_decided(st, p1_wins_point: bool, fmt) -> bool:
    """Does winning this point end the match for the point winner?"""
    a, b = st.points_A, st.points_B
    if p1_wins_point:
        a += 1
    else:
        b += 1
    rule = fmt.rule_for_set(st.sets_A, st.sets_B)
    if st.in_tiebreak:
        target = 10 if rule == "tb10" else 7
        if not ((max(a, b) >= target) and abs(a - b) >= 2):
            return False
        set_to_p1 = a > b
    else:
        if not ((max(a, b) >= 4) and abs(a - b) >= 2):
            return False
        gA = st.games_A + (1 if a > b else 0)
        gB = st.games_B + (0 if a > b else 1)
        if rule == "adv":
            done = max(gA, gB) >= 6 and abs(gA - gB) >= 2
        else:
            done = (max(gA, gB) >= 6 and abs(gA - gB) >= 2) or max(gA, gB) == 7
        if not done:
            return False
        set_to_p1 = gA > gB
    if set_to_p1 != p1_wins_point:
        return False
    sA = st.sets_A + (1 if set_to_p1 else 0)
    sB = st.sets_B + (0 if set_to_p1 else 1)
    return max(sA, sB) >= fmt.sets_to_win


def load_all(mcp_dir: str | Path):
    matches = load_matches(mcp_dir)
    points = load_points(mcp_dir, matches)
    serve = serve_table(matches, points)
    winners = match_winners(points, matches)
    matches = matches.merge(winners, on="match_id", how="left")
    return matches, points, serve
