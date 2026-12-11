"""ATP tour-level results and serve statistics from TennisMyLife (Sackmann-format columns), 2015 to Nov 2026.

ATP port of Josh's WTA reader: the same columns and inclusion rules (tour-level main draws: the
``YYYY.csv`` files; qualifying and Challenger files are left out, as Sackmann's WTA tour-level
files leave out qualifying and ITF events). TennisMyLife has no player list, so hand, height and
date of birth come from the match rows (dob = match date minus the recorded age, median per player).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from ..config import TML_DIR, TML_YEARS
from ..names import norm_name

SDIR = TML_DIR

# Days from a tournament's start date to each round, by event length.
ROUND_ORDER = ["Q1", "Q2", "Q3", "R128", "R64", "R32", "R16", "QF", "SF", "BR", "F"]


def _round_offsets(level: str, draw_size: int, round_: str) -> int:
    if round_ == "RR":
        return 3
    main = [r for r in ROUND_ORDER if r.startswith("R1") or r in ("R64", "R32", "R16", "QF", "SF", "F")]
    n_rounds = max(1, int(np.ceil(np.log2(max(draw_size, 2)))))
    rounds = main[-n_rounds:] if n_rounds <= len(main) else main
    length = 13 if level == "G" else (11 if draw_size > 64 else (7 if draw_size > 32 else 6))
    if round_ in ("BR", "3rd/4th"):
        round_ = "F"
    if round_ not in rounds:
        return 0
    i = rounds.index(round_)
    return int(round(i / max(1, len(rounds) - 1) * length))


@lru_cache(maxsize=1)
def load_matches() -> pd.DataFrame:
    """All tour-level main-draw matches with an estimated match date (``date``)."""
    frames = []
    for y in TML_YEARS:
        f = SDIR / f"{y}.csv"
        if f.exists():
            frames.append(pd.read_csv(f, low_memory=False))
    df = pd.concat(frames, ignore_index=True)
    df["round"] = df["round"].replace({"3rd/4th": "BR"})
    df["tourney_date"] = pd.to_datetime(df["tourney_date"].astype(str), format="%Y%m%d")
    df["draw_size"] = pd.to_numeric(df["draw_size"], errors="coerce").fillna(32).astype(int)
    off = [_round_offsets(str(l), int(d), str(r)) for l, d, r in zip(df["tourney_level"], df["draw_size"], df["round"])]
    # TennisMyLife's 2026 file mostly gives each match its own date in tourney_date (earlier years give the
    # tournament's start); where a tournament has more than one date, it is the match date: no offset
    per_match = df.groupby("tourney_id")["tourney_date"].transform("nunique") > 1
    off = [0 if pm else o for pm, o in zip(per_match, off)]
    df["date"] = (df["tourney_date"] + pd.to_timedelta(off, unit="D")).dt.tz_localize("UTC")
    df["round_idx"] = df["round"].map({r: i for i, r in enumerate(ROUND_ORDER)}).fillna(5)
    df["winner_key"] = df["winner_name"].map(norm_name)
    df["loser_key"] = df["loser_name"].map(norm_name)
    df["surface"] = df["surface"].fillna("Hard")
    df = df.sort_values(["date", "tourney_id", "round_idx", "match_num"]).reset_index(drop=True)
    df["match_key"] = df["tourney_id"].astype(str) + "-" + df["match_num"].astype(str)
    return df


@lru_cache(maxsize=1)
def load_players() -> pd.DataFrame:
    """key, name, hand, height, dob (estimated), ioc from the match rows."""
    m = load_matches()
    parts = []
    for s in ("winner", "loser"):
        x = pd.DataFrame({"key": m[f"{s}_key"], "name": m[f"{s}_name"], "hand": m[f"{s}_hand"],
                          "height": pd.to_numeric(m[f"{s}_ht"], errors="coerce"), "ioc": m[f"{s}_ioc"],
                          "dob": m["tourney_date"] - pd.to_timedelta(
                              pd.to_numeric(m[f"{s}_age"], errors="coerce") * 365.25, unit="D")})
        parts.append(x)
    x = pd.concat(parts, ignore_index=True)
    g = x.groupby("key")
    out = pd.DataFrame({"name": g["name"].first(),
                        "hand": g["hand"].agg(lambda s: s.mode().iloc[0] if s.notna().any() else "U"),
                        "height": g["height"].median(), "ioc": g["ioc"].last(), "dob": g["dob"].median()})
    return out.reset_index()


def player_attributes() -> pd.DataFrame:
    p = load_players()[["key", "hand", "height"]].drop_duplicates("key")
    return p.set_index("key")
