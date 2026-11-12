from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

M2 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(M2.parent / "M1"), str(M2)]

from paris_forecast.markov import MatchFormat, ScoreState, win_prob_at_state  # noqa: E402
from mm.scoring import next_state  # noqa: E402

KEY = ["match_id", "pt"]
PARIS = MatchFormat(3, "tb7")
REAL_CACHE = M2 / "results" / "cache" / "test_2025-01-01_latest.pkl"


def sample_serve_probs(n: int, rng: np.random.Generator) -> np.ndarray:
    if REAL_CACHE.exists():
        _, _, dom = pickle.loads(REAL_CACHE.read_bytes())
        pairs = dom.drop_duplicates("match_id")[["pA0", "pB0"]].to_numpy(float)
        return pairs[rng.integers(0, len(pairs), n)]
    return np.clip(rng.normal(0.64, 0.04, (n, 2)), 0.5, 0.78)


def play_match(pA: float, pB: float, rng: np.random.Generator, fmt: MatchFormat = PARIS):
    st = ScoreState(0, 0, 0, 0, 0, 0, bool(rng.random() < 0.5), False)
    states, won = [], []
    while st is not None:
        q = pA if st.A_serving else 1 - pB
        w = bool(rng.random() < q)
        states.append(st)
        won.append(w)
        st = next_state(st, w, fmt)
    return states, won


def generate(n_matches: int = 463, seed: int = 0, fmt: MatchFormat = PARIS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    probs = sample_serve_probs(n_matches, rng)
    rows = []
    for m, (pA, pB) in enumerate(probs):
        states, won = play_match(pA, pB, rng, fmt)
        winner = 1 if won[-1] else 2
        mid = f"syn{m:04d}"
        date = pd.Timestamp("2030-01-01") + pd.Timedelta(hours=m)
        for t, (s, w) in enumerate(zip(states, won)):
            rows.append((mid, t, s.sets_A, s.sets_B, s.games_A, s.games_B, s.points_A, s.points_B,
                         1 if s.A_serving else 2, s.in_tiebreak, 1 if w else 2, winner, date, "R32",
                         pA, pB, win_prob_at_state(pA, pB, s, fmt)))
    return pd.DataFrame(rows, columns=KEY + ["set1", "set2", "games1", "games2", "pts1", "pts2",
                                             "server", "in_tb", "point_winner", "match_winner", "date",
                                             "round", "pA", "pB", "p_true"])


def _states(g: pd.DataFrame):
    return [ScoreState(r.set1, r.set2, r.games1, r.games2, r.pts1, r.pts2, r.server == 1,
                       bool(r.in_tb)) for r in g.itertuples(index=False)]


def forecasters(points: pd.DataFrame, sigmas=(0.01, 0.02, 0.03, 0.05), seed: int = 1,
                fmt: MatchFormat = PARIS) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    out = {"truth": points["p_true"].to_numpy()}
    groups = list(points.groupby("match_id", sort=False))
    eps = {s: rng.normal(0, s, (len(groups), 2)) for s in sigmas}
    for s in sigmas:
        vals = []
        for k, (_, g) in enumerate(groups):
            pA = float(np.clip(g["pA"].iat[0] + eps[s][k, 0], 0.3, 0.95))
            pB = float(np.clip(g["pB"].iat[0] + eps[s][k, 1], 0.3, 0.95))
            vals.extend(win_prob_at_state(pA, pB, st, fmt) for st in _states(g))
        out[f"serve_noise_{s:g}"] = np.asarray(vals)
    by = points.groupby("match_id", sort=False)["p_true"]
    out["lag1"] = by.shift(1).fillna(points["p_true"]).to_numpy()
    out["lag2"] = by.shift(2).fillna(by.shift(1)).fillna(points["p_true"]).to_numpy()
    out["prematch_held"] = by.transform("first").to_numpy()
    noisy = pd.Series(out["serve_noise_0.02"], index=points.index)
    out["noisy_held"] = noisy.groupby(points["match_id"]).transform("first").to_numpy()
    out["constant"] = np.full(len(points), 0.5)
    return {name: points[KEY].assign(p1_win=np.clip(p, 0.0, 1.0)) for name, p in out.items()}
