"""Point-level serve/return ratings.

Model (per point served):
    logit P(server wins point) = b0 + surface/indoor terms
                                 + serve_i - return_j
                                 + indoor_serve_i - indoor_return_j      (indoor points only)
                                 + experience terms (log #charted matches of each player)

Fitted as a weighted, L2-regularised binomial regression on every charted point before
the forecast date. Weights decay exponentially with age (half-life) and down-weight
surfaces that differ from the target (Paris = indoor hard).

The L2 penalty shrinks rarely seen players toward the average. Because the Match
Charting Project over-samples famous players, a rarely charted player is usually
WEAKER than the charted average; the experience terms let the model learn that.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

SURFACES = ("Hard", "Clay", "Grass")


@dataclass
class RatingConfig:
    half_life_days: float = 90.0
    w_outdoor_hard: float = 1.0   # weight of outdoor hard points when target is indoor hard
    w_clay: float = 0.2
    w_grass: float = 0.5
    C: float = 0.005              # inverse L2 strength (per unit of total weight)
    indoor_effects: bool = False  # player-specific indoor serve/return deviations
    indoor_scale: float = 0.5     # <1 => indoor deviations shrunk harder than main skills
    lookback_years: float = 8.0
    min_weight: float = 1e-3
    w_lower_level: float = 1.0    # Challenger/qualifying rows (tour_level False); 1.0 = unchanged


@dataclass
class ServeReturnRatings:
    cfg: RatingConfig = field(default_factory=RatingConfig)

    # ----------------------------------------------------------------- weights
    def _weights(self, df: pd.DataFrame, asof: pd.Timestamp, target_surface: str,
                 target_indoor: bool) -> np.ndarray:
        age = (asof - df["date"]).dt.days.values.astype(float)
        w = 0.5 ** (age / self.cfg.half_life_days)
        surf = df["surface"].values
        indoor = df["indoor"].values
        sw = np.ones(len(df))
        if target_surface == "Hard":
            if target_indoor:
                sw = np.where((surf == "Hard") & ~indoor, self.cfg.w_outdoor_hard, sw)
            sw = np.where(surf == "Clay", self.cfg.w_clay, sw)
            sw = np.where(surf == "Grass", self.cfg.w_grass, sw)
        else:  # simple symmetric fallback for other target surfaces
            sw = np.where(surf != target_surface, 0.5, sw)
        if self.cfg.w_lower_level != 1.0 and "tour_level" in df:
            sw = sw * np.where(df["tour_level"].values.astype(bool), 1.0, self.cfg.w_lower_level)
        return w * sw

    # --------------------------------------------------------------------- fit
    def fit(self, serve: pd.DataFrame, asof, target_surface: str = "Hard",
            target_indoor: bool = True) -> "ServeReturnRatings":
        asof = pd.Timestamp(asof)
        lo = asof - pd.Timedelta(days=365.25 * self.cfg.lookback_years)
        df = serve[(serve["date"] < asof) & (serve["date"] >= lo) & (serve["n"] > 0)].copy()
        w = self._weights(df, asof, target_surface, target_indoor)
        # Normalise so the most recent data has weight ~1. The objective is invariant to
        # this (C is scaled by total weight below), but without it a long data gap
        # (e.g. MCP lagging months behind the forecast date) shrinks every weight toward
        # 0 and the optimiser stops before moving off zero.
        w = w / w.max()
        keep = w >= self.cfg.min_weight
        df, w = df[keep], w[keep]
        self.asof_ = asof

        players = pd.Index(sorted(set(df["server"]) | set(df["returner"])))
        self.players_ = players
        P = len(players)
        si = players.get_indexer(df["server"])
        ri = players.get_indexer(df["returner"])

        # experience: decayed count of charted matches per player (as server rows)
        exp_w = pd.Series(w, index=df["server"].values).groupby(level=0).sum()
        self.experience_ = exp_w
        e_s = np.log1p(exp_w.reindex(df["server"]).fillna(0).values)
        e_r = np.log1p(exp_w.reindex(df["returner"]).fillna(0).values)

        X = self._design(si, ri, df["surface"].values, df["indoor"].values, e_s, e_r, P)
        n = df["n"].values.astype(float)
        won = df["won"].values.astype(float)
        X2 = sp.vstack([X, X]).tocsr()
        y2 = np.r_[np.ones(len(df)), np.zeros(len(df))]
        w2 = np.r_[w * won, w * (n - won)]
        # scale C by total weight so regularisation strength is data-size invariant
        C = self.cfg.C * w2.sum() / 1e4
        lr = LogisticRegression(C=C, max_iter=5000, tol=1e-7)
        lr.fit(X2, y2, sample_weight=w2)
        self.lr_ = lr
        self.coef_ = lr.coef_.ravel()
        self.b0_ = lr.intercept_[0]
        self.P_ = P
        return self

    def _design(self, si, ri, surf, indoor, e_s, e_r, P):
        m = len(si)
        rows = np.arange(m)
        blocks = [
            sp.csr_matrix((np.ones(m), (rows, si)), shape=(m, P)),          # serve skill
            sp.csr_matrix((-np.ones(m), (rows, ri)), shape=(m, P)),         # return skill
        ]
        if self.cfg.indoor_effects:
            ind = indoor.astype(float) * self.cfg.indoor_scale
            blocks.append(sp.csr_matrix((ind, (rows, si)), shape=(m, P)))
            blocks.append(sp.csr_matrix((-ind, (rows, ri)), shape=(m, P)))
        # fixed effects, scaled up so the L2 penalty barely touches them
        big = 10.0
        fixed = np.c_[
            (surf == "Clay") * big,
            (surf == "Grass") * big,
            ((surf == "Hard") & indoor) * big,
            e_s, -e_r,
        ].astype(float)
        blocks.append(sp.csr_matrix(fixed))
        return sp.hstack(blocks).tocsr()

    # ----------------------------------------------------------------- predict
    def serve_prob(self, server: str, returner: str, surface: str = "Hard",
                   indoor: bool = True) -> float:
        P = self.P_
        c = self.coef_
        k = self.players_.get_indexer([server, returner])
        s, r = k
        z = self.b0_
        if s >= 0:
            z += c[s]
        if r >= 0:
            z -= c[P + r]
        off = 2 * P
        if self.cfg.indoor_effects:
            if indoor and surface == "Hard":
                if s >= 0:
                    z += c[off + s] * self.cfg.indoor_scale
                if r >= 0:
                    z -= c[off + P + r] * self.cfg.indoor_scale
            off += 2 * P
        big = 10.0
        z += c[off] * big * (surface == "Clay")
        z += c[off + 1] * big * (surface == "Grass")
        z += c[off + 2] * big * (surface == "Hard" and indoor)
        es = np.log1p(self.experience_.get(server, 0.0))
        er = np.log1p(self.experience_.get(returner, 0.0))
        z += c[off + 3] * es - c[off + 4] * er
        return float(1 / (1 + np.exp(-z)))

    def player_table(self, surface="Hard", indoor=True) -> pd.DataFrame:
        """Serve/return ratings for every player vs an average opponent (for inspection)."""
        P = self.P_
        c = self.coef_
        rows = []
        for i, name in enumerate(self.players_):
            rows.append((name, c[i], c[P + i], self.experience_.get(name, 0.0)))
        t = pd.DataFrame(rows, columns=["player", "serve", "return", "exp_weight"])
        if self.cfg.indoor_effects:
            t["indoor_serve"] = c[2 * P:3 * P] * self.cfg.indoor_scale
            t["indoor_return"] = c[3 * P:4 * P] * self.cfg.indoor_scale
        return t.sort_values("exp_weight", ascending=False)
