"""Pre-match feature table for every ATP tour / Challenger / qualifying match in TennisMyLife.

One chronological pass. Every feature for a match uses only matches that were already
finished before it (earlier tournaments, or earlier rounds of the same tournament), so
a row is a legitimate forecast-time input.

Feature families (A = player1, B = player2; most enter as A - B differences):
  strength   : overall Elo, surface Elo, Elo-implied probability, ATP rank / points
  serve/ret  : opponent-adjusted serve and return ratings (overall and surface-specific),
               and the Markov match probability they imply for this match format
  workload   : days since last match, matches in last 14 / 30 days, minutes in the
               last 3 / 7 days, minutes and length of the previous match this event
  form       : exponentially weighted recent win rate, Elo change over the last 60 days
  health     : last match ended in this player's retirement; days since a retirement
  context    : surface, level, round, best-of, indoor, age, height, handedness, H2H,
               career match count (rating reliability)
"""
from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
import glob
import math
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M1"))
from paris_forecast.markov import MatchFormat, match_win_prob  # noqa: E402
from paris_forecast.tml import name_key  # noqa: E402

ROUND_ORDER = {"Q1": 0, "Q2": 1, "Q3": 2, "RR": 3, "R128": 4, "R64": 5, "R32": 6,
               "R16": 7, "QF": 8, "SF": 9, "F": 10, "BR": 10}
LEVEL_MAP = {"G": "G", "M": "M", "500": "500", "250": "250", "A": "250", "F": "F",
             "D": "D", "C": "C", "O": "250"}
SURFACES = ["Hard", "Clay", "Grass", "Carpet"]
MU_SERVE = 0.62
# Rating hyperparameters. Defaults = the original hand-set values (M3 results); tuned values
# come from M3/scripts/tune_2024.py (validation on 2024, before any Kalshi data).
DEFAULT_PARAMS = dict(k_scale=250.0, k_exp=0.4, surf_blend=15.0, sr_blend=30.0, mu_serve=0.62,
                      eta=0.12, eta_pts=70.0, surf_eta=0.5, form_w=0.15)


def _day_offset(rnd: str, draw: float, is_quali: bool) -> int:
    """Approximate days from tournament start to the match (only for rest features)."""
    if is_quali or rnd in ("Q1", "Q2", "Q3", "Q4"):  # NB: not startswith("Q") -- "QF"
        return {"Q1": -3, "Q2": -2, "Q3": -1}.get(rnd, -2)
    big = draw >= 96
    table = ({"R128": 1, "R64": 3, "R32": 5, "R16": 7, "QF": 9, "SF": 11, "F": 13, "BR": 13} if big else
             {"R128": 0, "R64": 1, "R32": 2, "R16": 4, "QF": 5, "SF": 6, "F": 7, "BR": 7, "RR": 2})
    return table.get(rnd, 3)


def load_tml(raw_dir=ROOT / "data/tennismylife/raw", first_year=2015) -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(str(Path(raw_dir) / "*.csv"))):
        m = re.match(r"(\d{4})", Path(f).name)
        if m is None or int(m.group(1)) < first_year:  # e.g. ongoing_tourneys.csv
            continue
        d = pd.read_csv(f, low_memory=False)
        d["is_quali"] = "quali" in Path(f).name
        d["src"] = Path(f).name
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d = d[d.winner_name.notna() & d.loser_name.notna()].copy()
    d["score"] = d.score.fillna("").astype(str)
    d = d[~d.score.str.contains("W/O|Walkover|unfinished|NA", case=False)]
    d["start"] = pd.to_datetime(d.tourney_date.astype(int).astype(str), format="%Y%m%d")
    # a few events list different start dates on different rows: use one per event
    d["start"] = d.groupby(["tourney_id", "is_quali"]).start.transform("min")
    d["round"] = d["round"].fillna("R32")
    d["draw_size"] = pd.to_numeric(d.draw_size, errors="coerce").fillna(32)
    d["level"] = np.where(d.is_quali, "Q", d.tourney_level.astype(str).map(LEVEL_MAP).fillna("250"))
    d["est_date"] = d.start + pd.to_timedelta(
        [_day_offset(r, ds, q) for r, ds, q in zip(d["round"], d.draw_size, d.is_quali)], unit="D")
    d["rord"] = d["round"].map(ROUND_ORDER).fillna(5)
    d["surface"] = d.surface.where(d.surface.isin(SURFACES), "Hard")
    d["retired"] = d.score.str.contains("RET|DEF|Def", regex=True)
    d = d.sort_values(["est_date", "start", "rord", "match_num"], kind="stable").reset_index(drop=True)
    check_round_order(d)
    return d


def check_round_order(d: pd.DataFrame):
    """Leakage guard: within an event, a player's matches must be processed in round order
    (a later-round match carries the result of the earlier one)."""
    long = pd.concat([d[["tourney_id", "src", "rord"]].assign(p=d.winner_name, i=d.index),
                      d[["tourney_id", "src", "rord"]].assign(p=d.loser_name, i=d.index)])
    long = long[~long.src.str.contains("quali")].sort_values("i")
    bad = long.groupby(["tourney_id", "p"]).rord.apply(lambda s: (s.diff() < 0).any())
    if bad.any():
        raise ValueError(f"{int(bad.sum())} player-events processed out of round order, {bad[bad].index.tolist()}")


class _Player:
    __slots__ = ("elo", "selo", "n", "sn", "srv", "ret", "ssrv", "sret", "hist", "last_date",
                 "last_ret_date", "last_was_ret", "form", "elo_hist", "last_event",
                 "last_minutes", "last_sets", "event_matches")

    def __init__(self):
        self.elo, self.n = 1500.0, 0
        self.selo = defaultdict(lambda: 1500.0)
        self.sn = defaultdict(int)
        self.srv, self.ret = 0.0, 0.0
        self.ssrv = defaultdict(float)
        self.sret = defaultdict(float)
        self.hist = deque(maxlen=60)          # (date, minutes)
        self.last_date = None
        self.last_ret_date = None
        self.last_was_ret = False
        self.form = 0.5
        self.elo_hist = deque(maxlen=80)      # (date, elo)
        self.last_event = None
        self.last_minutes = np.nan
        self.last_sets = np.nan
        self.event_matches = 0


def _k(n, level, P=DEFAULT_PARAMS):
    mult = {"G": 1.1, "F": 1.05, "Q": 0.85, "C": 0.9}.get(level, 1.0)
    return P["k_scale"] / (n + 5) ** P["k_exp"] * mult


def _nsets(score):
    return sum(1 for s in score.split() if re.match(r"^\d+-\d+", s))


def build_features(d: pd.DataFrame, seed: int = 473, params: dict | None = None) -> pd.DataFrame:
    HP = {**DEFAULT_PARAMS, **(params or {})}
    MU = HP["mu_serve"]
    rng = np.random.default_rng(seed)
    P: dict[str, _Player] = defaultdict(_Player)
    h2h: dict[tuple, int] = defaultdict(int)
    rows = []
    fmt3, fmt5 = MatchFormat(3, "tb7"), MatchFormat(5, "tb7")
    for r in d.itertuples(index=False):
        w, l = name_key(r.winner_name), name_key(r.loser_name)
        flip = rng.random() < 0.5
        a, b = (l, w) if flip else (w, l)
        A, B = P[a], P[b]
        date, surf, lvl = r.est_date, r.surface, r.level
        ev = r.tourney_id
        feats = {"match_key": f"{r.tourney_id}|{r.match_num}|{r.src}", "date": date,
                 "tourney_start": r.start, "tourney": r.tourney_name, "round": r.round,
                 "surface": surf, "level": lvl, "best_of": r.best_of, "indoor": r.indoor == "I",
                 "p1": r.loser_name if flip else r.winner_name,
                 "p2": r.winner_name if flip else r.loser_name, "y": int(not flip),
                 "minutes": r.minutes, "retired_match": bool(r.retired)}
        info = {}
        for tag, X, nm, side in (("1", A, a, "l" if flip else "w"), ("2", B, b, "w" if flip else "l")):
            rank = getattr(r, f"{'loser' if side == 'l' else 'winner'}_rank")
            pts = getattr(r, f"{'loser' if side == 'l' else 'winner'}_rank_points")
            age = getattr(r, f"{'loser' if side == 'l' else 'winner'}_age")
            ht = getattr(r, f"{'loser' if side == 'l' else 'winner'}_ht")
            hand = getattr(r, f"{'loser' if side == 'l' else 'winner'}_hand")
            recent = [(dt_, m) for dt_, m in X.hist]
            days = [(date - dt_).days for dt_, _ in recent]
            mins = [0 if (m is None or np.isnan(m)) else m for _, m in recent]
            old_elo = next((e for dt_, e in X.elo_hist if (date - dt_).days <= 60), X.elo)
            info[tag] = dict(
                elo=X.elo, selo=X.selo[surf], n=X.n, sn=X.sn[surf],
                srv=X.srv, ret=X.ret, ssrv=X.ssrv[surf], sret=X.sret[surf],
                rank=rank, pts=pts, age=age, ht=ht, lefty=float(hand == "L"),
                rest=(date - X.last_date).days if X.last_date is not None else 60,
                m14=sum(1 for x in days if 0 <= x <= 14), m30=sum(1 for x in days if 0 <= x <= 30),
                min3=sum(m for x, m in zip(days, mins) if 0 <= x <= 3),
                min7=sum(m for x, m in zip(days, mins) if 0 <= x <= 7),
                prev_min=X.last_minutes if X.last_event == ev else 0.0,
                prev_sets=X.last_sets if X.last_event == ev else 0.0,
                ev_matches=X.event_matches if X.last_event == ev else 0,
                last_ret=float(X.last_was_ret),
                since_ret=min((date - X.last_ret_date).days, 365) if X.last_ret_date is not None else 365,
                form=X.form, elo_mom=X.elo - old_elo)
        i1, i2 = info["1"], info["2"]
        # blended surface Elo (weight on surface Elo grows with surface experience)
        def blend(i):
            w_ = i["sn"] / (i["sn"] + HP["surf_blend"])
            return (1 - w_) * i["elo"] + w_ * i["selo"]
        e1, e2 = blend(i1), blend(i2)
        feats["p_elo"] = 1 / (1 + 10 ** ((e2 - e1) / 400))
        def sr(i, which):
            w_ = i["sn"] / (i["sn"] + HP["sr_blend"])
            return (1 - w_) * i[which] + w_ * (i[which] + i["s" + which])
        s1, r1, s2, r2 = sr(i1, "srv"), sr(i1, "ret"), sr(i2, "srv"), sr(i2, "ret")
        pA = float(np.clip(MU + s1 - r2, 0.4, 0.85))
        pB = float(np.clip(MU + s2 - r1, 0.4, 0.85))
        fmt = fmt5 if r.best_of == 5 else fmt3
        feats["p_markov"] = match_win_prob(round(pA, 3), round(pB, 3), fmt)
        feats["pA_serve"], feats["pB_serve"] = pA, pB
        for k in i1:
            feats[f"{k}_1"], feats[f"{k}_2"] = i1[k], i2[k]
        feats["h2h_n"] = h2h[(a, b)] + h2h[(b, a)]
        feats["h2h_diff"] = h2h[(a, b)] - h2h[(b, a)]
        rows.append(feats)

        # ---------------- update state with the result ----------------
        W, L = P[w], P[l]
        pw = 1 / (1 + 10 ** ((L.elo - W.elo) / 400))
        W.elo, L.elo = W.elo + _k(W.n, lvl, HP) * (1 - pw), L.elo - _k(L.n, lvl, HP) * (1 - pw)
        psw = 1 / (1 + 10 ** ((L.selo[surf] - W.selo[surf]) / 400))
        ws, ls_ = W.selo[surf], L.selo[surf]
        W.selo[surf] = ws + _k(W.sn[surf], lvl, HP) * (1 - psw)
        L.selo[surf] = ls_ - _k(L.sn[surf], lvl, HP) * (1 - psw)
        # serve / return: SPW_x = mu + srv_x - ret_y; one SGD step per side
        for X, Y, sv, w1, w2 in ((W, L, r.w_svpt, r.w_1stWon, r.w_2ndWon), (L, W, r.l_svpt, r.l_1stWon, r.l_2ndWon)):
            if pd.notna(sv) and sv and sv > 10 and pd.notna(w1) and pd.notna(w2):
                obs = (w1 + w2) / sv
                eta = HP["eta"] * min(1.0, sv / HP["eta_pts"])
                err = obs - (MU + X.srv - Y.ret)
                X.srv += eta * err
                Y.ret -= eta * err
                serr = obs - (MU + X.srv + X.ssrv[surf] - Y.ret - Y.sret[surf])
                X.ssrv[surf] += HP["surf_eta"] * eta * serr
                Y.sret[surf] -= HP["surf_eta"] * eta * serr
        mins = r.minutes if pd.notna(r.minutes) else np.nan
        nset = _nsets(r.score)
        for X, won, nm in ((W, 1, w), (L, 0, l)):
            X.n += 1
            X.sn[surf] += 1
            X.hist.append((date, mins))
            X.last_date = date
            X.form = (1 - HP["form_w"]) * X.form + HP["form_w"] * won
            X.elo_hist.append((date, X.elo))
            X.event_matches = (X.event_matches + 1) if X.last_event == ev else 1
            X.last_event = ev
            X.last_minutes = mins
            X.last_sets = nset
            X.last_was_ret = False
        if r.retired:
            L.last_was_ret = True
            L.last_ret_date = date
        h2h[(w, l)] += 1
    return pd.DataFrame(rows)


def add_model_columns(f: pd.DataFrame) -> pd.DataFrame:
    """Differences and transforms the learners consume."""
    f = f.copy()
    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    f["logit_elo"], f["logit_markov"] = lg(f.p_elo), lg(f.p_markov)
    for c in ["elo", "selo", "srv", "ret", "ssrv", "sret", "age", "ht", "lefty", "rest", "m14", "m30",
              "min3", "min7", "prev_min", "prev_sets", "ev_matches", "last_ret", "since_ret",
              "form", "elo_mom"]:
        f[f"d_{c}"] = f[f"{c}_1"].astype(float) - f[f"{c}_2"].astype(float)
    for t in ("1", "2"):
        f[f"lrank_{t}"] = np.log(f[f"rank_{t}"].fillna(1500).clip(1, 1500))
        f[f"lpts_{t}"] = np.log1p(f[f"pts_{t}"].fillna(0))
        f[f"ln_{t}"] = np.log1p(f[f"n_{t}"])
    f["d_lrank"] = f.lrank_1 - f.lrank_2
    f["d_lpts"] = f.lpts_1 - f.lpts_2
    f["d_ln"] = f.ln_1 - f.ln_2
    f["min_ln"] = np.minimum(f.ln_1, f.ln_2)
    f["bo5"] = (f.best_of == 5).astype(float)
    for s in SURFACES[:3]:
        f[f"surf_{s}"] = (f.surface == s).astype(float)
    for lv in ["G", "M", "500", "250", "C", "Q"]:
        f[f"lvl_{lv}"] = (f.level == lv).astype(float)
    f["indoor"] = f.indoor.astype(float)
    return f


# antisymmetric features flip sign when the players are swapped; symmetric ones do not
ANTI = ["logit_elo", "logit_markov", "d_elo", "d_selo", "d_srv", "d_ret", "d_ssrv", "d_sret",
        "d_age", "d_ht", "d_lefty", "d_rest", "d_m14", "d_m30", "d_min3", "d_min7", "d_prev_min",
        "d_prev_sets", "d_ev_matches", "d_last_ret", "d_since_ret", "d_form", "d_elo_mom",
        "d_lrank", "d_lpts", "d_ln", "h2h_diff"]
SYM = ["min_ln", "bo5", "surf_Hard", "surf_Clay", "surf_Grass", "indoor", "h2h_n",
       "lvl_G", "lvl_M", "lvl_500", "lvl_250", "lvl_C", "lvl_Q"]
FEATURES = ANTI + SYM


if __name__ == "__main__":
    out = ROOT / "M3/cache/features.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    d = load_tml()
    f = add_model_columns(build_features(d))
    f.to_pickle(out.with_suffix(".pkl"))
    print(f.shape, f.date.min(), f.date.max())
