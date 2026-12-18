"""Serve rows: one per (match, server), with everything known before the match.

The target is serve points won out of serve points played. Two kinds of inputs:

* tour-wide features (``FEATURES``), defined for every player, used in pretraining;
* target-player context (``TARGET_CONTEXT``), non-zero only on rows where the
  target player (Swiatek) serves or returns. They are zero throughout pretraining
  and get weights only when fine-tuning on her: coach era, and her first matches
  back after a long break.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import INTERIM, TARGET_PLAYER
from ..names import norm_name
from ..data.results import player_table, results_stream
from .ratings import match_states

TARGET_KEY = norm_name(TARGET_PLAYER)

# Swiatek's coaches (see the plan's sources): Wiktorowski to Oct 2024, Wim Fissette from
# Oct 2024, Francisco Roig after Miami 2026. Earlier eras are the baseline.
COACH_ERAS = [("fissette", pd.Timestamp("2024-10-15", tz="UTC")), ("roig", pd.Timestamp("2026-04-01", tz="UTC"))]

FEATURES = [
    "kal_s_srv", "kal_r_ret", "kal_r_srv", "kal_s_ret", "kal_P_srv", "kal_P_ret",
    "elo_diff", "elo_surf_diff", "log_n_srv", "log_n_ret",
    "clay", "grass", "indoor", "altitude", "pace",
    "lvl_G", "lvl_1000", "lvl_F", "lvl_team", "round",
    "rest_srv", "rest_ret", "layoff_srv", "layoff_ret", "busy14_srv", "busy14_ret", "games7_srv", "games7_ret",
    "h2h", "defending_srv", "defending_ret", "lastyear_srv", "lastyear_ret", "prevtitle_srv", "prevtitle_ret",
    "tz_srv", "tz_ret", "lefty_srv", "lefty_ret", "height_srv", "height_ret", "age_srv", "age_ret",
]
TARGET_CONTEXT = ["t_srv_fissette", "t_srv_roig", "t_ret_fissette", "t_ret_roig", "t_srv_back", "t_ret_back"]


def _era(date) -> str | None:
    era = None
    for name, start in COACH_ERAS:
        if date >= start:
            era = name
    return era


def serve_table(rebuild: bool = False) -> pd.DataFrame:
    out = INTERIM / "serve_rows.parquet"
    if out.exists() and not rebuild:
        return pd.read_parquet(out)
    r = results_stream()
    st = match_states(r)
    d = r.merge(st, on="match_id", how="inner")
    pl = player_table()
    rows = []
    for srv, ret in (("w", "l"), ("l", "w")):
        x = pd.DataFrame({"match_id": d["match_id"], "date": d["date"], "source": d["source"],
                          "event_ticker": d["event_ticker"], "surface": d["surface"], "canon": d["canon"],
                          "server_key": d[f"{'winner' if srv == 'w' else 'loser'}_key"],
                          "returner_key": d[f"{'winner' if ret == 'w' else 'loser'}_key"],
                          "server_won_match": srv == "w", "svpt": d[f"{srv}_svpt"], "sv_won": d[f"{srv}_sv_won"],
                          "first_in": d[f"{srv}_first_in"], "first_won": d[f"{srv}_first_won"],
                          "second_won": d[f"{srv}_second_won"], "ace": d[f"{srv}_ace"], "df": d[f"{srv}_df"],
                          "base_logit": d[f"{srv}_serve_pred"], "retired": d["retired"],
                          "p_elo_server": np.where(srv == "w", d["p_elo_winner"], 1 - d["p_elo_winner"]),
                          "best_of": d["best_of"], "round_code": d["round"], "tournament": d["tournament"]})
        x["kal_s_srv"], x["kal_r_ret"] = d[f"{srv}_s"], d[f"{ret}_r"]
        x["kal_r_srv"], x["kal_s_ret"] = d[f"{srv}_r"], d[f"{ret}_s"]
        x["kal_P_srv"], x["kal_P_ret"] = np.sqrt(d[f"{srv}_Ps"]), np.sqrt(d[f"{ret}_Pr"])
        x["elo_diff"] = (d[f"{srv}_elo"] - d[f"{ret}_elo"]) / 400
        x["elo_surf_diff"] = (d[f"{srv}_elo_surf"] - d[f"{ret}_elo_surf"]) / 400
        x["log_n_srv"], x["log_n_ret"] = np.log1p(d[f"{srv}_n"]) / 5, np.log1p(d[f"{ret}_n"]) / 5
        x["clay"], x["grass"] = (d["surface"] == "Clay").astype(float), (d["surface"] == "Grass").astype(float)
        x["indoor"], x["altitude"] = d["indoor"].astype(float), d["altitude_km"].astype(float)
        x["pace"] = d["pace"] * 2
        for lv, col in (("G", "lvl_G"), ("1000", "lvl_1000"), ("F", "lvl_F"), ("team_other", "lvl_team")):
            x[col] = (d["level"] == lv).astype(float)
        x["round"] = d["round_idx"] / 10
        for tag, p in (("srv", srv), ("ret", ret)):
            days = d[f"{p}_days_since"]
            x[f"rest_{tag}"] = np.log1p(days.fillna(90).clip(upper=90)) / 4
            x[f"layoff_{tag}"] = (days.fillna(999) > 45).astype(float)
            x[f"busy14_{tag}"] = d[f"{p}_n_last14"] / 5
            x[f"games7_{tag}"] = d[f"{p}_games_last7"] / 50
            x[f"defending_{tag}"] = d[f"{p}_defending"].astype(float)
            x[f"lastyear_{tag}"] = (d[f"{p}_last_year_round"] + 1) / 10
            x[f"prevtitle_{tag}"] = d[f"{p}_prev_title"].astype(float)
            x[f"tz_{tag}"] = d[f"{p}_tz_shift"].fillna(0) / 12
        w, l = d[f"{srv}_h2h_w"], d[f"{srv}_h2h_l"]
        x["h2h"] = (w - l) / (w + l + 4)
        for tag, keycol in (("srv", "server_key"), ("ret", "returner_key")):
            info = pl.reindex(x[keycol])
            x[f"lefty_{tag}"] = (info["hand"].values == "L").astype(float)
            h = info["height"].values.astype(float)
            x[f"height_{tag}"] = np.where(np.isnan(h), 0.0, (h - 173) / 7)
            age = (x["date"].dt.tz_localize(None) - pd.to_datetime(info["dob"].values)).dt.days / 365.25
            x[f"age_{tag}"] = ((age - 25) / 5).fillna(0).values
        x["year"] = (d["date"].dt.year - 2018) / 8
        rows.append(x)
    t = pd.concat(rows, ignore_index=True)
    # ---- target-player context: zero here (pretraining is tour-wide); see with_target_context ----
    for c in TARGET_CONTEXT:
        t[c] = 0.0
    ok = t["svpt"].gt(10) & t["sv_won"].between(0, t["svpt"])
    t.loc[~ok, ["svpt", "sv_won"]] = np.nan
    t = t.sort_values(["date", "match_id", "server_won_match"], ascending=[True, True, False]).reset_index(drop=True)
    t.to_parquet(out, index=False)
    return t


def with_target_context(t: pd.DataFrame, target_key: str) -> pd.DataFrame:
    """ATP port: the serve rows with one target player's context filled in.

    Josh's context was Swiatek's coach eras (Fissette, Roig) plus her first matches back after a break.
    Coach eras are hers alone, so those four columns stay zero for every man; "first matches back" is
    generic and is computed for the given target. Done per target at fine-tune time, so pretraining sees
    zeros throughout (Josh's pretraining saw Swiatek's context on her rows)."""
    t = t.copy()
    is_s, is_r = t["server_key"].eq(target_key), t["returner_key"].eq(target_key)
    back = _first_matches_back(t, target_key)
    for c in TARGET_CONTEXT:
        t[c] = 0.0
    t["t_srv_back"] = (is_s & back).astype(float)
    t["t_ret_back"] = (is_r & back).astype(float)
    return t


def _first_matches_back(t: pd.DataFrame, target_key: str = TARGET_KEY, gap_days: int = 28,
                        n_matches: int = 3) -> pd.Series:
    """True for the target player's first ``n_matches`` after a gap of ``gap_days`` or more."""
    m = t[(t["server_key"] == target_key) | (t["returner_key"] == target_key)]
    dates = m.drop_duplicates("match_id")[["match_id", "date"]].sort_values("date")
    flag, last, count = {}, None, n_matches
    for mid, dt in zip(dates["match_id"], dates["date"]):
        if last is not None and (dt - last).days >= gap_days:
            count = 0
        flag[mid] = count < n_matches and last is not None
        count += 1
        last = dt
    return t["match_id"].map(flag).fillna(False).astype(bool)
