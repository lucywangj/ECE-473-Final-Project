from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["match_id", "pt"]
SCORE_COLS = ["set1", "set2", "games1", "games2", "pts1", "pts2", "server"]
MATCH_COLS = ["match_id", "date", "surface", "round", "player1", "player2", "match_winner"]
POINTS_COLS = KEY + SCORE_COLS + ["point_winner"] + MATCH_COLS[1:]
PREDICTION_COLS = KEY + ["p1_win"]

ROUND_ORDER = {
    "Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3, "RR": 9, "R128": 10, "R64": 11, "R32": 12,
    "R16": 13, "QF": 14, "SF": 15, "BR": 16, "F": 17,
}


def require(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


def check_predictions(preds: pd.DataFrame, points: pd.DataFrame) -> None:
    require(preds, PREDICTION_COLS, "predictions")
    if preds.duplicated(KEY).any():
        raise ValueError("predictions have duplicate (match_id, pt) rows")
    p = preds["p1_win"]
    if p.isna().any() or ((p < 0) | (p > 1)).any():
        raise ValueError("p1_win must be a probability in [0, 1] with no NaNs")
    merged = points[KEY].merge(preds[KEY], on=KEY, how="outer", indicator=True)
    n_missing = int((merged["_merge"] == "left_only").sum())
    n_extra = int((merged["_merge"] == "right_only").sum())
    if n_missing or n_extra:
        raise ValueError(f"predictions misaligned with points: {n_missing} missing, {n_extra} extra rows")


def from_paris_tables(matches: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    eligible = matches["p1_wins"].notna()
    if "evaluation_eligible" in matches:
        eligible &= matches["evaluation_eligible"]
    if "point_kind" in points:
        coarse_ids = points.loc[~points["point_kind"].isin(["charted", "recorded"]), "match_id"]
        eligible &= ~matches["match_id"].isin(coarse_ids)
    m = matches[eligible].rename(columns={"p1": "player1", "p2": "player2"})
    m["match_winner"] = np.where(m["p1_wins"] == 1, 1, 2)
    candidate = points[points["match_id"].isin(m["match_id"])].sort_values(KEY)
    if candidate.duplicated(KEY).any() or not candidate["state_ok"].all():
        raise ValueError("Evaluation requires unique points with valid pre-point states")
    expected = candidate.groupby("match_id").cumcount() + 1
    if not candidate["pt"].eq(expected).all():
        raise ValueError("Evaluation requires complete 1-based point sequences; rebuild the cleaned data")
    out = candidate.merge(m[MATCH_COLS], on="match_id", validate="many_to_one")
    out = out.rename(columns={"sets1": "set1", "sets2": "set2"}).sort_values(KEY)
    out["pt"] = out.groupby("match_id").cumcount()
    out["server"] = np.where(out["p1_serving"], 1, 2)
    out["point_winner"] = np.where(out["p1_won"], 1, 2)
    return out[POINTS_COLS].reset_index(drop=True)


def match_table(points: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in MATCH_COLS if c in points.columns]
    m = points.drop_duplicates("match_id")[cols].copy()
    m["_round"] = m["round"].map(ROUND_ORDER).fillna(50) if "round" in m else 0
    return m.sort_values(["date", "_round", "match_id"]).drop(columns="_round").reset_index(drop=True)
