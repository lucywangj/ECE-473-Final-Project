"""How much "clutch" appears by chance: the selection null for the pressure model.

The pressure model measures every point against the server's own serve rate in
that match. With that yardstick a player who wins most of her deciding sets
shows a positive "deciding set" effect even if every point were an independent
coin flip at one fixed rate: the sets she went on to win are, by construction,
her better sets. "After losing a set" has the same problem for everyone, since
the set just lost was, by selection, a below-average set.

This module measures that artefact directly. It replays each charted match with
independent points at the match's realised serve rates (same format, same first
server), refits the same regression on the simulated points, and returns the
effects that selection alone produces: for the tour, for Swiatek serving and for
Swiatek returning. ``fit_pressure_debiased`` then refits the real data with those
effects as a fixed offset, so the coefficients that remain are the part the
selection null cannot explain, shrunk toward zero as before.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from ..data.mcp import match_format
from ..tennis.markov import context_for
from ..tennis.scoring import A, MatchFormat, Score, advance
from .pressure import FEATURES, PressureModel, features_from_ctx, features_from_frame, fit_logistic, match_offsets


@lru_cache(maxsize=None)
def _ctx(s: Score, fmt: MatchFormat) -> tuple[int, np.ndarray]:
    c = context_for(s, fmt)
    return c.server, features_from_ctx(c)


@lru_cache(maxsize=None)
def _adv(s: Score, winner: int, fmt: MatchFormat) -> Score:
    return advance(s, winner, fmt)


def simulate_match(pA: float, pB: float, fmt: MatchFormat, first_server: int, rng,
                   shift_a: np.ndarray | None = None) -> tuple[list, list, list]:
    """One match of independent points: pA, pB = each player's chance of winning a point on serve.

    ``shift_a`` (tests only) plants a real pressure effect: log-odds shifts per feature when A serves."""
    s = Score(server=first_server)
    srv_l, x_l, won_l = [], [], []
    la = np.log(pA / (1 - pA))
    while not s.is_over(fmt):
        srv, x = _ctx(s, fmt)
        p = pA if srv == A else pB
        if shift_a is not None and srv == A:
            p = 1 / (1 + np.exp(-(la + float(x @ shift_a))))
        won = rng.random() < p
        srv_l.append(srv)
        x_l.append(x)
        won_l.append(int(won))
        s = _adv(s, srv if won else 1 - srv, fmt)
        if len(srv_l) > 1000:          # safety: cannot happen with sane rates
            break
    return srv_l, x_l, won_l


def _match_inputs(points: pd.DataFrame) -> pd.DataFrame:
    """Per charted match: realised serve rates of player 1 (A) and player 2 (B), first server, format."""
    g = points.groupby(["match_id", "server"])["server_won"].mean().unstack()
    first = points.sort_values("pt").groupby("match_id")["server"].first()
    meta = points.drop_duplicates("match_id").set_index("match_id")[["p1_key", "p2_key", "final_tb", "date"]]
    m = meta.join(g.rename(columns={0: "pA", 1: "pB"})).join(first.rename("first"))
    return m.dropna(subset=["pA", "pB"])


def simulate(matches: pd.DataFrame, reps: int, seed: int = 0) -> pd.DataFrame:
    """Simulated points for every match in ``matches`` (from ``_match_inputs``), ``reps`` times each."""
    rng = np.random.default_rng(seed)
    recs_srv, recs_x, recs_won, recs_mid, recs_p1 = [], [], [], [], []
    for mid, r in matches.iterrows():
        fmt = match_format(r["final_tb"], 3)
        if fmt is None:
            continue
        pA = float(np.clip(r["pA"], 0.2, 0.9))
        pB = float(np.clip(r["pB"], 0.2, 0.9))
        for k in range(reps):
            srv, x, won = simulate_match(pA, pB, fmt, int(r["first"]), rng)
            recs_srv += srv
            recs_x += x
            recs_won += won
            recs_mid += [f"{mid}#{k}"] * len(srv)
            recs_p1 += [mid] * len(srv)
    X = np.vstack(recs_x)
    df = pd.DataFrame(X, columns=FEATURES)
    df["server"] = recs_srv
    df["server_won"] = recs_won
    df["match_id"] = recs_mid
    df["orig_match"] = recs_p1
    return df


def _fit_plain(sim: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    """Unpenalised fit of the pressure features with the usual within-match offset."""
    off = match_offsets(sim)
    X = sim[FEATURES].to_numpy(float)
    w, _ = fit_logistic(X[rows], sim["server_won"].to_numpy(float)[rows], off[rows], np.full(X.shape[1], 1e-6))
    return w


@dataclass
class SelectionNull:
    tour: pd.Series            # selection effect for a typical server
    target_srv: pd.Series      # for the target player serving
    target_ret: pd.Series      # for servers facing the target player
    n_tour_matches: int
    n_target_matches: int
    reps_tour: int
    reps_target: int

    @property
    def delta(self) -> pd.Series:      # what selection adds to the target's deviation as server
        return self.target_srv - self.tour

    @property
    def gamma(self) -> pd.Series:      # ... and as returner (shift to the server's log-odds)
        return self.target_ret - self.tour

    def table(self) -> pd.DataFrame:
        return pd.DataFrame({"null_tour": self.tour, "null_target_srv_dev": self.delta,
                             "null_target_ret_dev": self.gamma})


def selection_null(points: pd.DataFrame, target_key: str, before: pd.Timestamp,
                   n_tour: int = 1500, reps_tour: int = 2, reps_target: int = 40, seed: int = 0) -> SelectionNull:
    pts = points[points["date"] < before]
    m = _match_inputs(pts)
    is_t = (m["p1_key"] == target_key) | (m["p2_key"] == target_key)
    tour_m = m.sample(min(n_tour, len(m)), random_state=seed)
    sim_t = simulate(tour_m, reps_tour, seed)
    beta0 = _fit_plain(sim_t, np.ones(len(sim_t), bool))
    tm = m[is_t]
    sim_s = simulate(tm, reps_target, seed + 1)
    side_of = pd.Series(np.where(tm["p1_key"] == target_key, A, 1 - A), index=tm.index)
    srv_rows = sim_s["server"].to_numpy() == sim_s["orig_match"].map(side_of).to_numpy()
    d0 = _fit_plain(sim_s, srv_rows)
    g0 = _fit_plain(sim_s, ~srv_rows)
    idx = pd.Index(FEATURES)
    return SelectionNull(pd.Series(beta0, idx), pd.Series(d0, idx), pd.Series(g0, idx),
                         len(tour_m), len(tm), reps_tour, reps_target)


def add_momentum(sim: pd.DataFrame) -> pd.DataFrame:
    """Streak features on simulated points, defined as in the charted data: did the server win the
    previous point; has the server won (lost) the last 3+ points in a row."""
    sim = sim.copy()
    srv = sim["server"].to_numpy()
    winner = np.where(sim["server_won"].to_numpy() == 1, srv, 1 - srv)
    mid = sim["match_id"].to_numpy()
    won_prev = np.zeros(len(sim))
    streak = np.zeros(len(sim))
    holder, run = -1, 0
    for i in range(len(sim)):
        if i == 0 or mid[i] != mid[i - 1]:
            holder, run = -1, 0
        else:
            won_prev[i] = float(winner[i - 1] == srv[i])
        streak[i] = run if holder == srv[i] else -run
        if winner[i] == holder:
            run += 1
        else:
            holder, run = winner[i], 1
    sim["won_prev"] = won_prev
    sim["hot3"] = (streak >= 3).astype(float)
    sim["cold3"] = (streak <= -3).astype(float)
    return sim


MOMENTUM = ["won_prev", "hot3", "cold3"]


def momentum_null(points: pd.DataFrame, target_key: str, before: pd.Timestamp, n_tour: int = 1500,
                  reps_tour: int = 2, reps_target: int = 40, seed: int = 0) -> pd.DataFrame:
    """What independent points produce for the streak signals of the point-signal regression
    (the hot-hand bias of finite sequences): tour, and Swiatek's deviations as server and returner."""
    pts = points[points["date"] < before]
    m = _match_inputs(pts)
    is_t = (m["p1_key"] == target_key) | (m["p2_key"] == target_key)

    def fit(sim, rows):
        off = match_offsets(sim)
        X = np.hstack([sim[FEATURES].to_numpy(float), sim[MOMENTUM].to_numpy(float)])
        w, _ = fit_logistic(X[rows], sim["server_won"].to_numpy(float)[rows], off[rows], np.full(X.shape[1], 1e-6))
        return w[len(FEATURES):]
    sim_t = add_momentum(simulate(m.sample(min(n_tour, len(m)), random_state=seed), reps_tour, seed))
    tour = fit(sim_t, np.ones(len(sim_t), bool))
    tm = m[is_t]
    sim_s = add_momentum(simulate(tm, reps_target, seed + 1))
    side_of = pd.Series(np.where(tm["p1_key"] == target_key, A, 1 - A), index=tm.index)
    srv_rows = sim_s["server"].to_numpy() == sim_s["orig_match"].map(side_of).to_numpy()
    return pd.DataFrame({"null_tour": tour, "null_target_srv_dev": fit(sim_s, srv_rows) - tour,
                         "null_target_ret_dev": fit(sim_s, ~srv_rows) - tour}, index=pd.Index(MOMENTUM))


def fit_pressure_debiased(points: pd.DataFrame, target_key: str, null: SelectionNull, sigma: float = 0.2,
                          before: pd.Timestamp | None = None) -> PressureModel:
    """The pressure model refitted with the selection null as a fixed offset: only the excess remains."""
    df = points if before is None else points[points["date"] < before]
    X = features_from_frame(df)
    y = df["server_won"].to_numpy(dtype=float)
    is_srv = (df["server_key"] == target_key).to_numpy(dtype=float)
    is_ret = (df["returner_key"] == target_key).to_numpy(dtype=float)
    off = match_offsets(df) + X @ null.tour.to_numpy() + is_srv * (X @ null.delta.to_numpy()) \
        + is_ret * (X @ null.gamma.to_numpy())
    Xf = np.hstack([X, X * is_srv[:, None], X * is_ret[:, None]])
    k = X.shape[1]
    lam = 1.0 / (2 * sigma ** 2)
    penalty = np.r_[np.full(k, 1e-6), np.full(2 * k, lam)]
    w, cov = fit_logistic(Xf, y, off, penalty)
    se = np.sqrt(np.diag(cov))
    beta, delta, gamma = w[:k], w[k:2 * k], w[2 * k:]
    idx = pd.Index(FEATURES)
    se_df = pd.DataFrame({"tour": se[:k], "target_as_server": se[k:2 * k], "target_as_returner": se[2 * k:]}, index=idx)
    return PressureModel(pd.Series(beta, idx), pd.Series(delta, idx), pd.Series(gamma, idx), se_df,
                         float(np.mean(X @ beta)),
                         float(np.mean(X[is_srv > 0] @ delta)) if is_srv.any() else 0.0,
                         float(np.mean(X[is_ret > 0] @ gamma)) if is_ret.any() else 0.0,
                         target_key, len(df), int(is_srv.sum() + is_ret.sum()))
