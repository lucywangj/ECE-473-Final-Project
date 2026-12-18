"""One results stream for every rating and feature.

ATP port: TennisMyLife's tour-level files run to 30 Nov 2026, past the end of the Kalshi period, so the
Kalshi live-data splice Josh needed after Sackmann's WTA files ended (May 2026) is not used
(``results_stream`` no longer calls ``_kalshi``). TennisMyLife's own indoor flag is used where given.
Original docstring follows.

Sackmann's files, then Kalshi.

Sackmann's tour-level files run to early May 2026. After that, results and
serve statistics come from Kalshi's live-data records, which cover every WTA
match Kalshi listed. Those records carry serve statistics for about 95% of
matches from May 2026 on, but almost none before April 2026. Qualifying rounds and
walkovers are left out, as in Sackmann's main-draw files. One row per match,
winner first.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from ..config import INTERIM
from ..features.tournaments import (altitude_for, canonical, indoor_for, level_for, surface_for,
                                    utc_offset_for)
from .kalshi_parse import kalshi_results
from .sackmann import ROUND_ORDER, load_matches, load_players

ITF_LEVELS = {"50+H", "35+H", "15", "25", "35", "50", "60", "75", "80", "100"}
STAT_COLS = ["svpt", "sv_won", "ace", "df", "first_in", "bp_faced", "bp_saved"]


def parse_score(score: str) -> tuple[list[tuple[int, int]], bool, bool]:
    """'6-3 4-6 7-6(5) RET' -> ([(6,3),(4,6),(7,6)], retired, walkover); winner's games first."""
    s = str(score or "")
    walkover = bool(re.search(r"W/?O|walkover", s, re.I))
    retired = bool(re.search(r"RET|DEF|ABD|ABN|unfinished", s, re.I))
    sets = []
    for a, b in re.findall(r"(\d+)-(\d+)", re.sub(r"\(\d+\)", "", s)):
        sets.append((int(a), int(b)))
    return sets, retired, walkover


def _sackmann() -> pd.DataFrame:
    m = load_matches()
    m = m[~m["tourney_level"].astype(str).isin(ITF_LEVELS)].copy()
    out = pd.DataFrame({
        "match_id": "S" + m["match_key"].astype(str), "source": "sackmann", "date": m["date"],
        "tournament": m["tourney_name"], "surface_raw": m["surface"], "level_raw": m["tourney_level"].astype(str),
        "round": m["round"].astype(str), "best_of": pd.to_numeric(m["best_of"], errors="coerce").fillna(3).astype(int),
        "winner_key": m["winner_key"], "loser_key": m["loser_key"],
        "winner_name": m["winner_name"], "loser_name": m["loser_name"], "score": m["score"].astype(str),
        "minutes": pd.to_numeric(m["minutes"], errors="coerce"), "event_ticker": None,
        "winner_rank": pd.to_numeric(m["winner_rank"], errors="coerce"),
        "loser_rank": pd.to_numeric(m["loser_rank"], errors="coerce"),
        "indoor_raw": m["indoor"].map({"I": True, "O": False}),
    })
    for side, p in (("w", "w"), ("l", "l")):
        out[f"{side}_svpt"] = pd.to_numeric(m[f"{p}_svpt"], errors="coerce")
        out[f"{side}_sv_won"] = pd.to_numeric(m[f"{p}_1stWon"], errors="coerce") + pd.to_numeric(m[f"{p}_2ndWon"], errors="coerce")
        out[f"{side}_ace"] = pd.to_numeric(m[f"{p}_ace"], errors="coerce")
        out[f"{side}_df"] = pd.to_numeric(m[f"{p}_df"], errors="coerce")
        out[f"{side}_first_in"] = pd.to_numeric(m[f"{p}_1stIn"], errors="coerce")
        out[f"{side}_first_won"] = pd.to_numeric(m[f"{p}_1stWon"], errors="coerce")
        out[f"{side}_second_won"] = pd.to_numeric(m[f"{p}_2ndWon"], errors="coerce")
        out[f"{side}_bp_faced"] = pd.to_numeric(m[f"{p}_bpFaced"], errors="coerce")
        out[f"{side}_bp_saved"] = pd.to_numeric(m[f"{p}_bpSaved"], errors="coerce")
    parsed = out["score"].map(parse_score)
    out["sets"] = [json.dumps(p[0]) for p in parsed]
    out["retired"] = [p[1] for p in parsed]
    out["walkover"] = [p[2] for p in parsed]
    return out[~out["walkover"]]


def _kalshi(after: pd.Timestamp, sack: pd.DataFrame) -> pd.DataFrame:
    k = kalshi_results()
    k = k[k["result_a"].notna() & (k["round"] != "Q") & (k["round"] != "")].copy()
    k["date"] = pd.to_datetime(k["sched_start"], utc=True).fillna(pd.to_datetime(k["end"], utc=True))
    k = k[k["date"] >= after - pd.Timedelta(days=21)]
    # drop matches Sackmann already has: the same pair at the same event (Sackmann's dates are estimated
    # from the round, so allow some slack), or the same pair within two days under a different event name.
    # The same pair meeting again at a later event is a new match.
    recent = sack[sack["date"] >= after - pd.Timedelta(days=45)]
    seen: dict[frozenset, list] = {}
    for w, l, d, t in zip(recent["winner_key"], recent["loser_key"], recent["date"], recent["tournament"]):
        seen.setdefault(frozenset((w, l)), []).append((d, canonical(t)))

    def already(a, b, d, t) -> bool:
        c = canonical(t)
        return any(abs((d - sd).days) <= 2 or (sc == c and abs((d - sd).days) <= 16)
                   for sd, sc in seen.get(frozenset((a, b)), []))

    k = k[[not already(a, b, d, t) for a, b, d, t in zip(k["key_a"], k["key_b"], k["date"], k["tournament"])]]
    rows = []
    for r in k.itertuples(index=False):
        a_won = r.result_a == 1
        w, l = ("a", "b") if a_won else ("b", "a")
        sets = json.loads(r.set_scores) if isinstance(r.set_scores, str) else []
        sets_w = [(x, y) if a_won else (y, x) for x, y in sets]
        row = {"match_id": "K" + r.event_ticker, "source": "kalshi", "date": r.date, "tournament": r.tournament,
               "surface_raw": None, "level_raw": None, "round": r.round, "best_of": int(r.best_of),
               "winner_key": getattr(r, f"key_{w}"), "loser_key": getattr(r, f"key_{l}"),
               "winner_name": getattr(r, f"name_{w}"), "loser_name": getattr(r, f"name_{l}"),
               "score": " ".join(f"{x}-{y}" for x, y in sets_w), "minutes": np.nan, "event_ticker": r.event_ticker,
               "winner_rank": np.nan, "loser_rank": np.nan, "sets": json.dumps(sets_w),
               "retired": not bool(r.completed), "walkover": False}
        for side, src in (("w", w), ("l", l)):
            g = lambda c: getattr(r, f"{src}_{c}", np.nan)
            row.update({f"{side}_svpt": g("svpt"), f"{side}_sv_won": g("sv_won"), f"{side}_ace": g("ace"),
                        f"{side}_df": g("df"), f"{side}_first_in": g("first_in"), f"{side}_first_won": g("first_won"),
                        f"{side}_second_won": g("second_won"),
                        # Kalshi gives break points won on return; the opponent faced them
                        f"{side}_bp_faced": getattr(r, f"{l if side == 'w' else w}_bp_total", np.nan),
                        f"{side}_bp_saved": (getattr(r, f"{l if side == 'w' else w}_bp_total", np.nan)
                                             - getattr(r, f"{l if side == 'w' else w}_bp_won", np.nan))})
        rows.append(row)
    return pd.DataFrame(rows)


def results_stream(rebuild: bool = False) -> pd.DataFrame:
    out = INTERIM / "results_stream.parquet"
    if out.exists() and not rebuild:
        return pd.read_parquet(out)
    sack = _sackmann()
    df = sack.copy()                                   # no Kalshi splice for ATP (see module docstring)
    df["canon"] = df["tournament"].map(canonical)
    # surface: Sackmann's own where given; else the surface Sackmann last recorded for this event; else our table
    last_surface = (sack.assign(canon=sack["tournament"].map(canonical)).sort_values("date")
                    .groupby("canon")["surface_raw"].last())
    df["surface"] = [s if isinstance(s, str) and s in ("Hard", "Clay", "Grass", "Carpet")
                     else (last_surface.get(c) if c in last_surface.index else surface_for(c))
                     for s, c in zip(df["surface_raw"], df["canon"])]
    df["surface"] = df["surface"].replace({"Carpet": "Hard"}).fillna("Hard").str.capitalize()
    df["level"] = [level_for(c, l) for c, l in zip(df["canon"], df["level_raw"])]
    df["indoor"] = [bool(r) if isinstance(r, (bool, np.bool_)) else indoor_for(c)
                    for r, c in zip(df["indoor_raw"], df["canon"])]
    df["altitude_km"] = df["canon"].map(altitude_for)
    df["utc_offset"] = df["canon"].map(utc_offset_for)
    df["round_idx"] = df["round"].map({r: i for i, r in enumerate(ROUND_ORDER)}).fillna(5)
    sets = df["sets"].map(json.loads)
    df["n_sets"] = sets.map(len)
    df["games_w"] = sets.map(lambda s: sum(a for a, b in s))
    df["games_l"] = sets.map(lambda s: sum(b for a, b in s))
    df["year"] = df["date"].dt.year
    df = df.sort_values(["date", "round_idx", "match_id"], kind="stable").reset_index(drop=True)
    df.to_parquet(out, index=False)
    return df


def player_table() -> pd.DataFrame:
    """hand, height and date of birth by player key (Sackmann's list)."""
    p = load_players()
    return p.drop_duplicates("key").set_index("key")[["hand", "height", "dob", "ioc"]]
