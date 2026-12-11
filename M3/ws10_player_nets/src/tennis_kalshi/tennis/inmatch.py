"""In-match updating: revise each player's serve-point rate as the match unfolds.

Before the match, our model gives a serve-point rate for each player (muA, muB).
We treat each as a Beta prior worth ``n0`` points, then update it with what the
match has shown so far. Whatever the match tells us goes in through a likelihood:

* point counts (serve points won and played by each player), from charted
  points, Sportradar's timeline or our recorder; or
* only the games score of finished sets (e.g. 6-3), when no points are known.

The forecast is the posterior average of the Markov chain's win probability
over a grid of (pA, pB) values, so uncertainty about the rates is carried into
the probability rather than plugged in as a point estimate.

Two priors are available:

* ``prior="beta"``: independent Beta priors on pA and pB;
* ``prior="logitnormal"`` with correlation ``rho``: a bivariate normal on the
  log-odds. In WTA data the two players' match-day deviations from their
  predicted serve rates are strongly negatively correlated (rho about -0.75):
  a player having a good day serves better *and* returns better. So seeing A
  hold easily is also evidence that B will struggle to hold.
"""
from __future__ import annotations

import numpy as np
from scipy.special import betaln

from .markov import MarkovSolver, PressureFn
from .scoring import A, B, MatchFormat, Score, WTA_REGULAR


def beta_logpdf(x, a, b):
    return (a - 1) * np.log(x) + (b - 1) * np.log1p(-x) - betaln(a, b)


class InMatchForecaster:
    """Posterior-averaged win probability for one match.

    One Markov solver is built per match on a fixed (pA, pB) grid, so every
    later score is a cheap lookup; only the grid weights change as evidence
    arrives.
    """

    def __init__(self, muA: float, muB: float, n0A: float = 50.0, n0B: float | None = None,
                 fmt: MatchFormat = WTA_REGULAR, pressure: PressureFn | None = None,
                 k: int = 41, width: float = 5.0, prior: str = "beta", rho: float = 0.0):
        n0B = n0A if n0B is None else n0B
        self.prior = {A: (muA * n0A, (1 - muA) * n0A), B: (muB * n0B, (1 - muB) * n0B)}
        self.kind = prior
        if prior == "beta":
            axes = []
            for mu, n0 in ((muA, n0A), (muB, n0B)):
                sd = np.sqrt(mu * (1 - mu) / (n0 + 1))
                axes.append(np.linspace(max(0.03, mu - width * sd), min(0.985, mu + width * sd), k))
            self.PA, self.PB = np.meshgrid(axes[0], axes[1], indexing="ij")
            self.log_prior = (beta_logpdf(self.PA, *self.prior[A]) + beta_logpdf(self.PB, *self.prior[B]))
        elif prior == "logitnormal":
            # same variance as the Beta prior, on the log-odds scale; grid uniform in log-odds
            m = np.log(np.array([muA, muB]) / (1 - np.array([muA, muB])))
            s = np.sqrt(1.0 / (np.array([n0A + 1, n0B + 1]) * np.array([muA * (1 - muA), muB * (1 - muB)])))
            la = np.linspace(m[0] - width * s[0], m[0] + width * s[0], k)
            lb = np.linspace(m[1] - width * s[1], m[1] + width * s[1], k)
            LA, LB = np.meshgrid(la, lb, indexing="ij")
            za, zb = (LA - m[0]) / s[0], (LB - m[1]) / s[1]
            self.log_prior = -(za ** 2 - 2 * rho * za * zb + zb ** 2) / (2 * (1 - rho ** 2))
            self.PA, self.PB = 1 / (1 + np.exp(-LA)), 1 / (1 + np.exp(-LB))
        else:
            raise ValueError(prior)
        self.solver = MarkovSolver(self.PA, self.PB, fmt, pressure)
        self.fmt = fmt
        self._logPA, self._log1mPA = np.log(self.PA), np.log1p(-self.PA)
        self._logPB, self._log1mPB = np.log(self.PB), np.log1p(-self.PB)

    # ---- evidence -------------------------------------------------------------------
    def point_loglik(self, wonA=0, nA=0, wonB=0, nB=0):
        return (wonA * self._logPA + (nA - wonA) * self._log1mPA
                + wonB * self._logPB + (nB - wonB) * self._log1mPB)

    def set_scores_loglik(self, set_scores: list[tuple[int, int]], first_server: int):
        """log P(these finished-set scores | pA, pB), given who served first in set 1.

        Returns (loglik grid, score at the start of the next set)."""
        ll = np.zeros_like(self.PA)
        sets = [0, 0]
        srv = first_server
        for ga, gb in set_scores:
            dist = self.solver.set_score_probs((sets[0], sets[1]), srv)
            p = dist.get((ga, gb))
            if p is None:
                raise ValueError(f"impossible set score {ga}-{gb}")
            ll = ll + np.log(np.maximum(p, 1e-300))
            sets[0 if ga > gb else 1] += 1
            n_games = ga + gb if max(ga, gb) < 7 or min(ga, gb) < 6 else 13  # a tiebreak counts as one game
            if n_games % 2 == 1:
                srv = 1 - srv
        return ll, Score(sets=(sets[0], sets[1]), games=(0, 0), points=(0, 0), server=srv)

    def _average(self, loglik, score: Score) -> tuple[float, float]:
        lw = self.log_prior + loglik
        m = lw.max()
        w = np.exp(lw - m)
        z = w.sum()
        return float((w * self.solver.win_prob(score)).sum() / z), float(np.log(z) + m)

    # ---- forecasts ------------------------------------------------------------------
    def win_prob(self, score: Score = Score(), wonA=0, nA=0, wonB=0, nB=0) -> float:
        """P(A wins) at ``score`` after seeing these serve-point counts."""
        return self._average(self.point_loglik(wonA, nA, wonB, nB), score)[0]

    def win_prob_at_set_break(self, set_scores: list[tuple[int, int]],
                              first_server: int | None = None, update: bool = True) -> float:
        """P(A wins) at the start of the next set, knowing only the finished sets' games.

        If who served first is unknown, both possibilities are weighed by how well
        each explains the set scores (50/50 beforehand). With ``update=False`` the
        serve-rate beliefs stay at the pre-match prior (only the score moves):
        the "no in-match learning" comparison."""
        hyps = [first_server] if first_server is not None else [A, B]
        vals, logz = [], []
        for h in hyps:
            ll, nxt = self.set_scores_loglik(set_scores, h)
            v, lz = self._average(ll if update else np.zeros_like(ll), nxt)
            vals.append(v)
            logz.append(lz if update else 0.0)
        logz = np.array(logz)
        w = np.exp(logz - logz.max())
        return float(np.dot(w / w.sum(), vals))

    def posterior_means(self, wonA=0, nA=0, wonB=0, nB=0) -> tuple[float, float]:
        if self.kind == "beta":                      # exact (conjugate)
            aA, bA = self.prior[A]
            aB, bB = self.prior[B]
            return (aA + wonA) / (aA + bA + nA), (aB + wonB) / (aB + bB + nB)
        lw = self.log_prior + self.point_loglik(wonA, nA, wonB, nB)
        w = np.exp(lw - lw.max())
        w /= w.sum()
        return float((w * self.PA).sum()), float((w * self.PB).sum())

    def posterior_at_set_break(self, set_scores, first_server: int = A) -> tuple[float, float]:
        """Posterior mean serve rates after these finished sets (for reporting)."""
        ll, _ = self.set_scores_loglik(set_scores, first_server)
        lw = self.log_prior + ll
        w = np.exp(lw - lw.max())
        w /= w.sum()
        return float((w * self.PA).sum()), float((w * self.PB).sum())


def estimate_prior_strength(won, played, mu, min_n0: float = 5.0, max_n0: float = 2000.0) -> float:
    """Empirical-Bayes prior worth, in points.

    If a match's true serve rate scatters around our prediction mu with variance
    tau^2, the observed rate x = won/played scatters with tau^2 + mu(1-mu)/played.
    Matching a Beta prior's variance mu(1-mu)/(n0+1) to tau^2 gives n0.
    """
    won, played, mu = map(lambda v: np.asarray(v, float), (won, played, mu))
    ok = played > 0
    x = won[ok] / played[ok]
    m = mu[ok]
    tau2 = np.mean((x - m) ** 2 - m * (1 - m) / played[ok])
    if tau2 <= 0:
        return max_n0
    return float(np.clip(np.mean(m * (1 - m)) / tau2 - 1, min_n0, max_n0))
