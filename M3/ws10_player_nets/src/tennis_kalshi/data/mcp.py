"""Match Charting Project, women's files: every point of ~4,300 charted matches.

``point_table()`` replays each match through our own scoring code, so every
point carries the exact score and ``PointContext`` the Markov chain uses, plus
extras for the Swiatek profile (ball age, streaks, rally length, ...).
Points have no timestamps.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from ..config import INTERIM, MCP_DIR
from ..names import norm_name
from ..tennis.markov import context_for
from ..tennis.scoring import A, B, MatchFormat, Score, advance

MDIR = MCP_DIR
PT_VAL = {"0": 0, "15": 1, "30": 2, "40": 3, "AD": 4, "A": 4}
SHOT_LETTERS = set("fbrsvzopuylmhijktq")


@lru_cache(maxsize=1)
def load_mcp_matches() -> pd.DataFrame:
    m = pd.read_csv(MDIR / "charting-m-matches.csv", encoding="latin-1", low_memory=False)
    m["date"] = pd.to_datetime(m["Date"].astype(str), format="%Y%m%d", errors="coerce").dt.tz_localize("UTC")
    m["p1_key"] = m["Player 1"].map(norm_name)
    m["p2_key"] = m["Player 2"].map(norm_name)
    m["best_of"] = pd.to_numeric(m["Best of"], errors="coerce").fillna(3).astype(int)
    m["final_tb"] = m["Final TB?"].astype(str).str.strip()
    return m


@lru_cache(maxsize=1)
def load_mcp_points() -> pd.DataFrame:
    frames = []
    for f in ("charting-m-points-2010s.csv", "charting-m-points-2020s.csv"):
        frames.append(pd.read_csv(MDIR / f, encoding="latin-1", low_memory=False,
                                  usecols=["match_id", "Pt", "Set1", "Set2", "Gm1", "Gm2", "Pts", "Svr",
                                           "1st", "2nd", "PtWinner"]))
    p = pd.concat(frames, ignore_index=True)
    for c in ("Pt", "Set1", "Set2", "Gm1", "Gm2", "Svr", "PtWinner"):
        p[c] = pd.to_numeric(p[c], errors="coerce")
    return p.dropna(subset=["Pt", "Svr", "PtWinner"]).sort_values(["match_id", "Pt"])


def match_format(final_tb: str, best_of: int) -> MatchFormat | None:
    """None for advantage final sets (no tiebreak at 6-6), which our scoring code does not model."""
    if final_tb == "A":
        return MatchFormat(best_of, 7, 10)
    if final_tb == "1":
        return MatchFormat(best_of, 7, 7)
    return None


def rally_length(first: str, second: str) -> int:
    shots = second if isinstance(second, str) and second.strip() else first
    if not isinstance(shots, str):
        return 0
    return 1 + sum(ch in SHOT_LETTERS for ch in shots)


def _row_score(row, first_tb_server: int | None) -> Score | None:
    """The score as the chart writes it (used to resync if a replay drifts)."""
    try:
        a, b = str(row.Pts).split("-")
        srv = int(row.Svr) - 1
        games = (int(row.Gm1), int(row.Gm2))
        sets = (int(row.Set1), int(row.Set2))
    except (ValueError, TypeError):
        return None
    if games == (6, 6):  # tiebreak points are plain integers, server first
        try:
            ps, pr = int(a), int(b)
        except ValueError:
            return None
        pa, pb = (ps, pr) if srv == A else (pr, ps)
        k = pa + pb
        first = srv if ((k + 1) // 2) % 2 == 0 else 1 - srv
        return Score(sets, games, (pa, pb), first)
    if a not in PT_VAL or b not in PT_VAL:
        return None
    ps, pr = PT_VAL[a], PT_VAL[b]
    pa, pb = (ps, pr) if srv == A else (pr, ps)
    return Score(sets, games, (pa, pb), srv)


def replay_match(points: pd.DataFrame, fmt: MatchFormat) -> list[dict]:
    """Per-point records (score before the point, context, winner) for one match; A = Player 1."""
    rows = []
    state: Score | None = None
    games_played = 0
    prev_game_break = False       # was the previous game won by its receiver?
    streak_player, streak_len = None, 0
    resyncs = 0
    for r in points.itertuples(index=False):
        rs = _row_score(r, None)
        if rs is None:
            continue
        if state is None or state.is_over(fmt) or state.sets != rs.sets or state.games != rs.games or \
                (not state.in_tiebreak and state.server != rs.server):
            if state is not None:
                resyncs += 1
            state = rs
        winner = int(r.PtWinner) - 1
        ctx = context_for(state, fmt)
        srv = ctx.server
        ball_age = games_played + 2 if games_played < 7 else (games_played - 7) % 9
        rows.append({
            "server": srv, "winner": winner, "server_won": int(winner == srv),
            "sets_a": state.sets[A], "sets_b": state.sets[B], "games_a": state.games[A], "games_b": state.games[B],
            "pts_a": state.points[A], "pts_b": state.points[B], "game_server": state.server,
            "kind": ctx.kind, "set_point_server": ctx.set_point_server, "set_point_receiver": ctx.set_point_receiver,
            "serving_for_set": ctx.serving_for_set, "serving_to_stay": ctx.serving_to_stay,
            "deciding_set": ctx.deciding_set, "server_sets_diff": ctx.server_sets_diff,
            "server_games_lead": state.games[srv] - state.games[1 - srv],
            "ball_age": ball_age, "consolidation_game": prev_game_break and not state.in_tiebreak,
            "server_streak": streak_len if streak_player == srv else -streak_len,
            "rally_len": rally_length(r._8, r._9), "first_in": int(not (isinstance(r._9, str) and r._9.strip())),
        })
        before = state
        state = advance(state, winner, fmt)
        if streak_player == winner:
            streak_len += 1
        else:
            streak_player, streak_len = winner, 1
        if state.games != before.games or state.sets != before.sets:  # a game (or set) ended
            games_played += 1
            game_winner = winner
            prev_game_break = (not before.in_tiebreak) and game_winner != before.server
        if state.is_over(fmt):
            break
    for row in rows:
        row["resyncs"] = resyncs
    return rows


def point_table(rebuild: bool = False) -> pd.DataFrame:
    """Every charted men's point since 2010 (ATP port) with its context; cached as parquet."""
    out = INTERIM / "mcp_points.parquet"
    if out.exists() and not rebuild:
        return pd.read_parquet(out)
    matches = load_mcp_matches().set_index("match_id")
    pts = load_mcp_points()
    recs = []
    for mid, g in pts.groupby("match_id", sort=False):
        if mid not in matches.index:
            continue
        m = matches.loc[mid]
        if isinstance(m, pd.DataFrame):
            m = m.iloc[0]
        fmt = match_format(m["final_tb"], int(m["best_of"]))
        if fmt is None or m["date"] is pd.NaT or m["date"].year < 2010:
            continue
        rows = replay_match(g, fmt)
        for k, row in enumerate(rows):
            row.update(match_id=mid, pt=k, p1_key=m["p1_key"], p2_key=m["p2_key"], date=m["date"],
                       surface=m["Surface"], tournament=m["Tournament"], round=m["Round"],
                       final_tb=m["final_tb"], best_of=int(m["best_of"]))   # ATP port: best_of
        recs.extend(rows)
    df = pd.DataFrame(recs)
    df["server_key"] = np.where(df["server"] == A, df["p1_key"], df["p2_key"])
    df["returner_key"] = np.where(df["server"] == A, df["p2_key"], df["p1_key"])
    df.to_parquet(out, index=False)
    return df


def match_serve_totals(points: pd.DataFrame) -> pd.DataFrame:
    """Serve points played/won per (match, server) from charted points."""
    g = points.groupby(["match_id", "server_key", "returner_key", "date"], as_index=False).agg(
        svpt=("server_won", "size"), sv_won=("server_won", "sum"))
    return g
