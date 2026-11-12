"""Strawman and general-purpose forecasting models:
  ConstantBaseline     Always predicts `p1_win = p`.
  EloBaseline          Pre-match skill rating; held constant for the whole match.
  PointShareBaseline   Elo prior plus the share of points won so far.
  LogisticBaseline     L2-regularised logistic regression on raw score features + Elo log-odds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import KEY, SCORE_COLS, match_table, require


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


class ConstantBaseline:
    def __init__(self, p: float = 0.5):
        self.p = p

    def fit(self, points: pd.DataFrame) -> "ConstantBaseline":
        return self

    def predict(self, points: pd.DataFrame) -> pd.DataFrame:
        out = points[KEY].copy()
        out["p1_win"] = self.p
        return out


class EloBaseline:
    def __init__(self, k_scale: float = 250.0, k_offset: float = 5.0, k_shape: float = 0.4,
                 surface_weight: float = 0.5, init: float = 1500.0,
                 update_on_predict: bool = True):
        self.k_scale, self.k_offset, self.k_shape = k_scale, k_offset, k_shape
        self.surface_weight = surface_weight
        self.init = init
        self.update_on_predict = update_on_predict
        self.ratings: dict = {}
        self.counts: dict = {}

    def fit(self, points: pd.DataFrame) -> "EloBaseline":
        self.ratings, self.counts = {}, {}
        self._run(match_table(points), self.ratings, self.counts)
        return self

    def prematch(self, points: pd.DataFrame) -> dict[str, float]:
        return self._run(match_table(points), dict(self.ratings), dict(self.counts),
                         update=self.update_on_predict)

    def predict(self, points: pd.DataFrame) -> pd.DataFrame:
        out = points[KEY].copy()
        out["p1_win"] = points["match_id"].map(self.prematch(points)).to_numpy()
        return out

    def _run(self, matches: pd.DataFrame, ratings: dict, counts: dict,
             update: bool = True) -> dict[str, float]:
        use_surface = self.surface_weight > 0 and "surface" in matches
        probs = {}
        # Dates do not establish within-day availability. Quote every match on a
        # date from the same snapshot, then apply that day's updates together.
        for _, day in matches.groupby("date", sort=True):
            deltas, increments = {}, {}
            for m in day.to_dict("records"):
                keys1, keys2 = [m["player1"]], [m["player2"]]
                if use_surface:
                    keys1.append((m["player1"], m["surface"]))
                    keys2.append((m["player2"], m["surface"]))
                probs[m["match_id"]] = self._expected(self._rating(ratings, keys1), self._rating(ratings, keys2))
                if not update:
                    continue
                if m["match_winner"] not in (1, 2):
                    raise ValueError("Elo updates require a completed match outcome")
                y = float(m["match_winner"] == 1)
                for k1, k2 in zip(keys1, keys2):
                    e = self._expected(ratings.get(k1, self.init), ratings.get(k2, self.init))
                    for key, sign in ((k1, 1), (k2, -1)):
                        deltas[key] = deltas.get(key, 0.0) + sign * self._k(counts.get(key, 0)) * (y - e)
                        increments[key] = increments.get(key, 0) + 1
            for key, delta in deltas.items():
                ratings[key] = ratings.get(key, self.init) + delta
                counts[key] = counts.get(key, 0) + increments[key]
        return probs

    def _rating(self, ratings: dict, keys: list) -> float:
        if len(keys) == 1:
            return ratings.get(keys[0], self.init)
        w = self.surface_weight
        return (1 - w) * ratings.get(keys[0], self.init) + w * ratings.get(keys[1], self.init)

    @staticmethod
    def _expected(r1: float, r2: float) -> float:
        return 1.0 / (1.0 + 10 ** ((r2 - r1) / 400.0))

    def _k(self, n: int) -> float:
        return self.k_scale / (n + self.k_offset) ** self.k_shape


class PointShareBaseline:
    def __init__(self, tau: float = 20.0):
        self.tau = tau
        self.elo = EloBaseline()
        self.beta = 0.0

    def _signal(self, points: pd.DataFrame) -> np.ndarray:
        require(points, KEY + ["point_winner"], "points")
        pts = points.sort_values(KEY)
        won = np.where(pts["point_winner"] == 1, 1.0, -1.0)
        diff = pd.Series(won, index=pts.index).groupby(pts["match_id"]).cumsum() - won
        n = pts["pt"].to_numpy(float)
        return (diff / np.sqrt(n + self.tau)).reindex(points.index).to_numpy()

    def fit(self, points: pd.DataFrame) -> "PointShareBaseline":
        prior = _logit(points["match_id"].map(EloBaseline().prematch(points)))
        x = self._signal(points)
        y = (points["match_winner"] == 1).to_numpy(float)
        beta = 0.0
        for _ in range(50):
            p = _sigmoid(prior + beta * x)
            step = np.sum((p - y) * x) / max(np.sum(p * (1 - p) * x * x), 1e-12)
            beta -= step
            if abs(step) < 1e-8:
                break
        self.beta = float(beta)
        self.elo.fit(points)
        return self

    def predict(self, points: pd.DataFrame) -> pd.DataFrame:
        prior = _logit(points["match_id"].map(self.elo.prematch(points)))
        out = points[KEY].copy()
        out["p1_win"] = _sigmoid(prior + self.beta * self._signal(points))
        return out


class LogisticBaseline:
    def __init__(self, use_elo: bool = True, l2: float = 1e-3, n_iter: int = 50):
        self.use_elo, self.l2, self.n_iter = use_elo, l2, n_iter
        self.elo = EloBaseline()
        self.coef_: np.ndarray | None = None

    def _features(self, points: pd.DataFrame, elo_probs: dict | None) -> np.ndarray:
        require(points, SCORE_COLS, "points")
        cols = [
            np.ones(len(points)),
            (points["set1"] - points["set2"]).to_numpy(float),
            (points["games1"] - points["games2"]).to_numpy(float),
            (points["pts1"] - points["pts2"]).to_numpy(float),
            np.where(points["server"] == 1, 1.0, -1.0),
        ]
        if elo_probs is not None:
            cols.append(_logit(points["match_id"].map(elo_probs)))
        return np.column_stack(cols)

    def fit(self, points: pd.DataFrame) -> "LogisticBaseline":
        elo_probs = EloBaseline().prematch(points) if self.use_elo else None
        self.elo.fit(points)
        X = self._features(points, elo_probs)
        y = (points["match_winner"] == 1).to_numpy(float)
        reg = self.l2 * len(y) * np.eye(X.shape[1])
        reg[0, 0] = 0.0
        w = np.zeros(X.shape[1])
        for _ in range(self.n_iter):
            p = _sigmoid(X @ w)
            grad = X.T @ (p - y) + reg @ w
            hess = (X * (p * (1 - p))[:, None]).T @ X + reg
            step = np.linalg.solve(hess, grad)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        self.coef_ = w
        return self

    def predict(self, points: pd.DataFrame) -> pd.DataFrame:
        elo_probs = self.elo.prematch(points) if self.use_elo else None
        out = points[KEY].copy()
        out["p1_win"] = _sigmoid(self._features(points, elo_probs) @ self.coef_)
        return out


BASELINES = {
    "constant": ConstantBaseline,
    "elo": EloBaseline,
    "point_share": PointShareBaseline,
    "logistic": LogisticBaseline,
}
