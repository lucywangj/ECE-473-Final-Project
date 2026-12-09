"""The point model: how the score context shifts the server's chance of winning a point.

Fitted on charted points (pretraining: every charted player) with the server's
own serve-point rate in that match as an offset, so coefficients are
*within-match* shifts: "on a break point, servers win x log-odds fewer points
than they do on average in the same match".

On top of the tour-wide effects (beta), the target player gets her own
deviations as server (delta) and as returner (gamma), shrunk toward zero with
a Gaussian prior of standard deviation ``sigma``: the point-level version of
"pretrain on everyone, fine-tune on Swiatek".

Effects are centred so that, over a typical mix of points, they average to
zero: the match model sets each player's average serve rate and this model
only redistributes it across the score.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from ..tennis.markov import PointContext
from ..tennis.scoring import A, B

FEATURES = ["game_point", "break_point", "deuce", "tiebreak", "set_point_server", "set_point_receiver",
            "serving_for_set", "serving_to_stay", "deciding_set", "after_losing_set", "after_winning_set"]


def features_from_frame(df: pd.DataFrame) -> np.ndarray:
    cols = {
        "game_point": df["kind"].eq("game_point"),
        "break_point": df["kind"].eq("break_point"),
        "deuce": df["kind"].eq("deuce"),
        "tiebreak": df["kind"].eq("tiebreak"),
        "set_point_server": df["set_point_server"],
        "set_point_receiver": df["set_point_receiver"],
        "serving_for_set": df["serving_for_set"],
        "serving_to_stay": df["serving_to_stay"],
        "deciding_set": df["deciding_set"],
        "after_losing_set": df["server_sets_diff"] < 0,
        "after_winning_set": df["server_sets_diff"] > 0,
    }
    return np.column_stack([np.asarray(cols[f], dtype=float) for f in FEATURES])


def features_from_ctx(ctx: PointContext) -> np.ndarray:
    return np.array([ctx.kind == "game_point", ctx.kind == "break_point", ctx.kind == "deuce",
                     ctx.kind == "tiebreak", ctx.set_point_server, ctx.set_point_receiver,
                     ctx.serving_for_set, ctx.serving_to_stay, ctx.deciding_set,
                     ctx.server_sets_diff < 0, ctx.server_sets_diff > 0], dtype=float)


def match_offsets(df: pd.DataFrame, prior_n: float = 10.0) -> np.ndarray:
    """logit of each server's (lightly smoothed) serve-point rate in that match."""
    g = df.groupby(["match_id", "server"])["server_won"]
    won, n = g.transform("sum"), g.transform("size")
    tour = df["server_won"].mean()
    rate = (won + prior_n * tour) / (n + prior_n)
    return np.log(rate / (1 - rate)).to_numpy()


def fit_logistic(X, y, offset, penalty):
    """Penalised logistic regression with offset; returns coefficients and their covariance."""
    def f(w):
        z = offset + X @ w
        nll = np.sum(np.logaddexp(0.0, z) - y * z) + np.sum(penalty * w * w)
        grad = X.T @ (expit(z) - y) + 2 * penalty * w
        return nll, grad
    res = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    p = expit(offset + X @ res.x)
    H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(2 * penalty)
    return res.x, np.linalg.inv(H)


@dataclass
class PressureModel:
    beta: pd.Series
    delta: pd.Series      # target player as server
    gamma: pd.Series      # target player as returner (shift to the *server's* log-odds)
    se: pd.DataFrame
    center_all: float
    center_srv: float
    center_ret: float
    target: str
    n_points: int
    n_target_points: int

    def shift(self, ctx: PointContext, target_side: int | None) -> float:
        x = features_from_ctx(ctx)
        s = float(x @ self.beta.to_numpy()) - self.center_all
        if target_side is not None:
            if ctx.server == target_side:
                s += float(x @ self.delta.to_numpy()) - self.center_srv
            else:
                s += float(x @ self.gamma.to_numpy()) - self.center_ret
        return s

    def pressure_fn(self, target_side: int | None = None, include_tour: bool = True):
        """A function for MarkovSolver: target_side is A or B if the target player is in the match."""
        def fn(ctx: PointContext) -> float:
            if include_tour:
                return self.shift(ctx, target_side)
            x = features_from_ctx(ctx)
            if target_side is None:
                return 0.0
            if ctx.server == target_side:
                return float(x @ self.delta.to_numpy()) - self.center_srv
            return float(x @ self.gamma.to_numpy()) - self.center_ret
        return fn

    def summary(self) -> pd.DataFrame:
        out = pd.DataFrame({"tour": self.beta, "target_as_server": self.delta, "target_as_returner": self.gamma})
        return out.join(self.se.add_suffix("_se"))


def fit_pressure(points: pd.DataFrame, target_key: str, sigma: float = 0.2,
                 before: pd.Timestamp | None = None) -> PressureModel:
    df = points if before is None else points[points["date"] < before]
    X = features_from_frame(df)
    y = df["server_won"].to_numpy(dtype=float)
    off = match_offsets(df)
    is_srv = (df["server_key"] == target_key).to_numpy(dtype=float)
    is_ret = (df["returner_key"] == target_key).to_numpy(dtype=float)
    Xf = np.hstack([X, X * is_srv[:, None], X * is_ret[:, None]])
    k = X.shape[1]
    lam = 1.0 / (2 * sigma ** 2)
    penalty = np.r_[np.full(k, 1e-6), np.full(2 * k, lam)]
    w, cov = fit_logistic(Xf, y, off, penalty)
    se = np.sqrt(np.diag(cov))
    beta, delta, gamma = w[:k], w[k:2 * k], w[2 * k:]
    center_all = float(np.mean(X @ beta))
    center_srv = float(np.mean(X[is_srv > 0] @ delta)) if is_srv.any() else 0.0
    center_ret = float(np.mean(X[is_ret > 0] @ gamma)) if is_ret.any() else 0.0
    idx = pd.Index(FEATURES)
    se_df = pd.DataFrame({"tour": se[:k], "target_as_server": se[k:2 * k], "target_as_returner": se[2 * k:]}, index=idx)
    return PressureModel(pd.Series(beta, idx), pd.Series(delta, idx), pd.Series(gamma, idx), se_df,
                         center_all, center_srv, center_ret, target_key, len(df), int(is_srv.sum() + is_ret.sum()))
