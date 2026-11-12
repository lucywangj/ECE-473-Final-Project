"""Domain-specific forecaster for men's singles at the Rolex Paris Masters.

Pipeline
--------
1. ServeReturnRatings (point level, time-decayed, indoor-hard weighted) gives
   pA = P(A wins a point on serve vs B) and pB likewise.
2. A single calibration factor k scales the serve gap around its mean
   (k < 1 tempers the well-known over-confidence of point-based Markov models).
3. The exact Markov chain (markov.py) turns (pA, pB) into P(A wins match) from
   any score state -> pre-match AND in-play prices from the same model.
4. In play, each player's serve probability is updated with a Beta prior worth
   `n0` points centred on the pre-match estimate (conjugate update with the
   serve points observed so far in the match).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .markov import MatchFormat, PARIS_FORMAT, ScoreState, match_win_prob, win_prob_at_state
from .ratings import RatingConfig, ServeReturnRatings

EPS = 1e-4


@dataclass
class ForecasterConfig:
    rating: RatingConfig = field(default_factory=RatingConfig)
    k_gap: float = 0.7        # calibration on the serve-probability gap
    n0: float = 200.0         # in-play prior strength, in serve points
    surface: str = "Hard"
    indoor: bool = True
    fmt: MatchFormat = PARIS_FORMAT


class ParisForecaster:
    def __init__(self, cfg: ForecasterConfig | None = None):
        self.cfg = cfg or ForecasterConfig()

    # ------------------------------------------------------------------ fit
    def fit(self, serve: pd.DataFrame, asof) -> "ParisForecaster":
        self.ratings = ServeReturnRatings(self.cfg.rating).fit(
            serve, asof, self.cfg.surface, self.cfg.indoor)
        return self

    # ------------------------------------------------------------ pre-match
    def serve_probs(self, a: str, b: str, surface=None, indoor=None):
        surface = surface or self.cfg.surface
        indoor = self.cfg.indoor if indoor is None else indoor
        pA = self.ratings.serve_prob(a, b, surface, indoor)
        pB = self.ratings.serve_prob(b, a, surface, indoor)
        m = 0.5 * (pA + pB)
        h = 0.5 * (pA - pB) * self.cfg.k_gap
        return float(np.clip(m + h, EPS, 1 - EPS)), float(np.clip(m - h, EPS, 1 - EPS))

    def prematch(self, a: str, b: str, fmt: MatchFormat | None = None,
                 surface=None, indoor=None, A_serves_first=None) -> float:
        pA, pB = self.serve_probs(a, b, surface, indoor)
        return match_win_prob(pA, pB, fmt or self.cfg.fmt, A_serves_first)

    # -------------------------------------------------------------- in-play
    def updated_serve_probs(self, pA0, pB0, srv_A, won_A, srv_B, won_B):
        n0 = self.cfg.n0
        pA = (n0 * pA0 + won_A) / (n0 + srv_A)
        pB = (n0 * pB0 + won_B) / (n0 + srv_B)
        return float(np.clip(pA, EPS, 1 - EPS)), float(np.clip(pB, EPS, 1 - EPS))

    def inplay_path(self, a: str, b: str, points: pd.DataFrame,
                    fmt: MatchFormat | None = None, surface=None, indoor=None,
                    update: bool = True) -> np.ndarray:
        """P(a wins) before every point of a match.

        `points` must be ordered and use player 1 == `a`, with columns
        sets1, sets2, games1, games2, pts1, pts2, p1_serving, in_tiebreak, p1_won.
        """
        fmt = fmt or self.cfg.fmt
        pA0, pB0 = self.serve_probs(a, b, surface, indoor)
        return inplay_probs(pA0, pB0, points, fmt, self.cfg.n0 if update else None)

    # ------------------------------------------------------------ inspection
    def quote(self, a: str, b: str, **kw) -> dict:
        pA, pB = self.serve_probs(a, b, kw.get("surface"), kw.get("indoor"))
        p = self.prematch(a, b, **kw)
        known = {x: x in self.ratings.players_ for x in (a, b)}
        return {"player_a": a, "player_b": b, "p_a_wins": p, "pA_serve": pA,
                "pB_serve": pB, "known_players": known}


def anchor_serve_probs(pA: float, pB: float, target: float, fmt: MatchFormat,
                       A_serves_first: bool = True) -> tuple[float, float]:
    """Shift pA up and pB down by the same d so the pre-match price equals `target`.

    Lets another pre-match forecast (e.g. an Elo blend) set the level while the
    point-based Markov chain still drives the in-play dynamics.
    """
    lo, hi = -min(pA, 1 - pB) + EPS, min(1 - pA, pB) - EPS
    for _ in range(60):  # match_win_prob increases in d
        d = 0.5 * (lo + hi)
        if match_win_prob(pA + d, pB - d, fmt, A_serves_first) < target:
            lo = d
        else:
            hi = d
    d = 0.5 * (lo + hi)
    return float(pA + d), float(pB - d)


def inplay_probs(pA0, pB0, points: pd.DataFrame, fmt: MatchFormat, n0) -> np.ndarray:
    """Vector of P(player1 wins) before each point; n0=None disables updating."""
    out = np.empty(len(points))
    srvA = wonA = srvB = wonB = 0
    cols = points[["sets1", "sets2", "games1", "games2", "pts1", "pts2",
                   "p1_serving", "in_tiebreak", "p1_won"]].itertuples(index=False)
    for i, r in enumerate(cols):
        if n0 is None:
            pA, pB = pA0, pB0
        else:
            pA = (n0 * pA0 + wonA) / (n0 + srvA)
            pB = (n0 * pB0 + wonB) / (n0 + srvB)
        st = ScoreState(int(r[0]), int(r[1]), int(r[2]), int(r[3]), max(int(r[4]), 0),
                        max(int(r[5]), 0), bool(r[6]), bool(r[7]))
        try:
            out[i] = win_prob_at_state(pA, pB, st, fmt)
        except RecursionError:
            out[i] = np.nan
        if r[6]:
            srvA += 1
            wonA += int(r[8])
        else:
            srvB += 1
            wonB += int(not r[8])
    return out
