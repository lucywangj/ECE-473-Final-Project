"""Jeff Sackmann's WTA match files: tour-level results and serve statistics, 2010 to May 2026."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from ..config import POWER_SAMPLE_RANK_DATE, RAW, SACKMANN_YEARS
from ..names import norm_name

SDIR = RAW / "sackmann_wta"

# Days from a tournament's start date to each round, by event length.
ROUND_ORDER = ["Q1", "Q2", "Q3", "R128", "R64", "R32", "R16", "QF", "SF", "BR", "F"]


def _round_offsets(level: str, draw_size: int, round_: str) -> int:
    if round_ == "RR":
        return 3
    main = [r for r in ROUND_ORDER if r.startswith("R1") or r in ("R64", "R32", "R16", "QF", "SF", "F")]
    n_rounds = max(1, int(np.ceil(np.log2(max(draw_size, 2)))))
    rounds = main[-n_rounds:] if n_rounds <= len(main) else main
    length = 13 if level == "G" else (11 if draw_size > 64 else (7 if draw_size > 32 else 6))
    if round_ == "BR":
        round_ = "F"
    if round_ not in rounds:
        return 0
    i = rounds.index(round_)
    return int(round(i / max(1, len(rounds) - 1) * length))


@lru_cache(maxsize=1)
def load_matches() -> pd.DataFrame:
    """All tour-level main-draw matches with an estimated match date (``date``)."""
    frames = []
    for y in SACKMANN_YEARS:
        f = SDIR / f"wta_matches_{y}.csv"
        if f.exists():
            frames.append(pd.read_csv(f, low_memory=False))
    df = pd.concat(frames, ignore_index=True)
    df["tourney_date"] = pd.to_datetime(df["tourney_date"].astype(str), format="%Y%m%d")
    df["draw_size"] = pd.to_numeric(df["draw_size"], errors="coerce").fillna(32).astype(int)
    off = [_round_offsets(str(l), int(d), str(r)) for l, d, r in zip(df["tourney_level"], df["draw_size"], df["round"])]
    df["date"] = (df["tourney_date"] + pd.to_timedelta(off, unit="D")).dt.tz_localize("UTC")
    df["round_idx"] = df["round"].map({r: i for i, r in enumerate(ROUND_ORDER)}).fillna(5)
    df["winner_key"] = df["winner_name"].map(norm_name)
    df["loser_key"] = df["loser_name"].map(norm_name)
    df["surface"] = df["surface"].fillna("Hard")
    df = df.sort_values(["date", "tourney_id", "round_idx", "match_num"]).reset_index(drop=True)
    df["match_key"] = df["tourney_id"].astype(str) + "-" + df["match_num"].astype(str)
    return df


def serve_rows(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per (match, server): serve points played and won, with both players' names."""
    keep = ["match_key", "date", "tourney_name", "tourney_level", "surface", "round", "best_of", "minutes"]
    out = []
    for srv, ret in (("w", "l"), ("l", "w")):
        side = "winner" if srv == "w" else "loser"
        other = "loser" if srv == "w" else "winner"
        d = matches[keep].copy()
        d["server_key"] = matches[f"{side}_key"]
        d["returner_key"] = matches[f"{other}_key"]
        d["server_won_match"] = srv == "w"
        d["svpt"] = pd.to_numeric(matches[f"{srv}_svpt"], errors="coerce")
        d["sv_won"] = pd.to_numeric(matches[f"{srv}_1stWon"], errors="coerce") + pd.to_numeric(matches[f"{srv}_2ndWon"], errors="coerce")
        d["aces"] = pd.to_numeric(matches[f"{srv}_ace"], errors="coerce")
        d["dfs"] = pd.to_numeric(matches[f"{srv}_df"], errors="coerce")
        d["first_in"] = pd.to_numeric(matches[f"{srv}_1stIn"], errors="coerce")
        d["bp_faced"] = pd.to_numeric(matches[f"{srv}_bpFaced"], errors="coerce")
        d["bp_saved"] = pd.to_numeric(matches[f"{srv}_bpSaved"], errors="coerce")
        out.append(d)
    rows = pd.concat(out, ignore_index=True)
    ok = rows["svpt"].gt(10) & rows["sv_won"].between(0, rows["svpt"])
    rows.loc[~ok, ["svpt", "sv_won"]] = np.nan
    return rows.sort_values(["date", "match_key", "server_won_match"], ascending=[True, True, False]).reset_index(drop=True)


@lru_cache(maxsize=1)
def load_players() -> pd.DataFrame:
    p = pd.read_csv(SDIR / "wta_players.csv", low_memory=False)
    p["name"] = (p["name_first"].fillna("") + " " + p["name_last"].fillna("")).str.strip()
    p["key"] = p["name"].map(norm_name)
    p["height"] = pd.to_numeric(p["height"], errors="coerce")
    return p


def player_attributes() -> pd.DataFrame:
    """hand ('R'/'L'/'U') and height (cm) per player key, from the player list and match rows."""
    p = load_players()[["key", "hand", "height"]].drop_duplicates("key")
    return p.set_index("key")


def power_sample_names(n: int = 20, date: pd.Timestamp = POWER_SAMPLE_RANK_DATE) -> list[str]:
    """The top ``n`` players in the last ranking list on or before ``date``."""
    r = pd.read_csv(SDIR / "wta_rankings_20s.csv")
    r["ranking_date"] = pd.to_datetime(r["ranking_date"].astype(str), format="%Y%m%d")
    r = r[r["ranking_date"] <= date]
    last = r["ranking_date"].max()
    top = r[(r["ranking_date"] == last) & (r["rank"] <= n)].sort_values("rank")
    players = load_players().set_index("player_id")["name"]
    return [players.get(pid, str(pid)) for pid in top["player"]]
