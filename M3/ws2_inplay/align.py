"""Model-independent alignment of a charted point sequence to Kalshi's 1-minute tape.

Signal used for alignment (no domain/logistic/point_share model enters here):
  * a FIXED generic Markov model, both players serve at tour average s = 0.65 shifted by a
    constant +/-d chosen so that the pre-match win probability equals Kalshi's pre-match mid
    (so it carries no player ratings and no in-play updating), evaluated at the score
    state after each point: g_0 .. g_N (g_N = 1/0 at match end);
  * a duration prior on "work units" per minute: 1 unit per point, +2 at a changeover
    (~90 s), +3 at a set break (~120 s), +0.5 at other game ends / tiebreak end switches.

Viterbi DP over n(t) = number of points completed by the END of minute t:
    cost = sum_t  w * huber((mid_t - g_{n(t)}) / sigma_t)          (emission)
         + sum_t  -log prior(u_{n(t)} - u_{n(t-1)})                 (pace)
with n non-decreasing, at most DMAX points per minute, n = 0 at the window start
and n = N at settlement. Before the first / after the last point a minute costs the
prior's entropy, so the DP is not rewarded for squeezing or stretching the match.
`mode="sets"` replaces g_n by the generic price at the START of the current set, so only
set ends can anchor (used as a held-out check on within-set timing).
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M1"))
from paris_forecast.markov import (MatchFormat, ScoreState, win_prob_at_state,  # noqa: E402
                                   match_win_prob)

S_TOUR = 0.65
DMAX = 5
W_DEFAULT = 0.3       # emission weight, chosen on the synthetic test only
KAPPA_DEFAULT = 0.3   # cost of an idle (pre-start / post-end) minute above the in-play mode cost
LAMS = (1.67,)   # work units per minute: median u_N / TML minutes on the MCP matches (profiling lambda per match biased starts early)


def fmt_of(row) -> MatchFormat:
    return MatchFormat(best_of=int(row.best_of), final_set_rule=str(row.final_set_rule), set_rule="tb7")


def calibrate_d(m_pre: float, fmt: MatchFormat, p1_first: bool) -> float:
    m_pre = float(np.clip(m_pre, 0.02, 0.98))
    lo, hi = -0.2, 0.2
    for _ in range(40):
        mid = (lo + hi) / 2
        if match_win_prob(S_TOUR + mid, S_TOUR - mid, fmt, p1_first) < m_pre:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def states(pts: pd.DataFrame):
    return [ScoreState(int(r.sets1), int(r.sets2), int(r.games1), int(r.games2),
                       max(int(r.pts1), 0), max(int(r.pts2), 0), bool(r.p1_serving),
                       bool(r.in_tiebreak)) for r in pts.itertuples(index=False)]


def generic_path(pts: pd.DataFrame, fmt: MatchFormat, m_pre: float, p1_wins: int, mode="points"):
    """g_0..g_N under the fixed generic model (pts sorted by pt, 1..N)."""
    st = states(pts)
    d = calibrate_d(m_pre, fmt, st[0].A_serving)
    pA, pB = S_TOUR + d, S_TOUR - d
    g = np.empty(len(st) + 1)
    for k, s in enumerate(st):
        if mode == "sets":
            # price at the start of the current set (who serves first in it is approximated
            # by the server of the set's first point)
            s = ScoreState(s.sets_A, s.sets_B, 0, 0, 0, 0, set_first_server(pts, k), False)
        g[k] = win_prob_at_state(pA, pB, s, fmt)
    g[-1] = float(p1_wins)
    return g


def set_first_server(pts, k, _cache={}):
    key = id(pts)
    if key not in _cache:
        _cache.clear()
        ss = (pts.sets1 + pts.sets2).values
        srv = pts.p1_serving.values.astype(bool)
        first = {}
        for i, s in enumerate(ss):
            first.setdefault(s, srv[i])
        _cache[key] = [first[s] for s in ss]
    return bool(_cache[key][k])


def boundaries(pts: pd.DataFrame):
    """For each point k=1..N: kind of break AFTER it: 'set','game_odd','game','tb6','none'."""
    s = (pts.sets1 + pts.sets2).values
    g = (pts.games1 + pts.games2).values
    tb = pts.in_tiebreak.values.astype(bool)
    tbp = (pts.pts1.clip(lower=0) + pts.pts2.clip(lower=0)).values
    kinds = []
    n = len(pts)
    for i in range(n):
        if i == n - 1:
            kinds.append("end")
        elif s[i + 1] != s[i]:
            kinds.append("set")
        elif g[i + 1] != g[i]:
            kinds.append("game_odd" if g[i + 1] % 2 == 1 else "game")
        elif tb[i] and (tbp[i] + 1) % 6 == 0:
            kinds.append("tb6")
        else:
            kinds.append("none")
    return np.array(kinds)


EXTRA = {"set": 3.0, "game_odd": 2.0, "game": 0.5, "tb6": 0.5, "none": 0.0, "end": 0.0}


def work_units(kinds) -> np.ndarray:
    """u_n = cumulative work after n points; the break after point n is charged to point n+1."""
    u = np.zeros(len(kinds) + 1)
    extra_before = np.r_[0.0, [EXTRA[k] for k in kinds[:-1]]]
    u[1:] = np.cumsum(1.0 + extra_before)
    return u


def pace_cost(du, lam):
    v = 0.6 * lam + 0.15
    dens = 0.93 * np.exp(-(du - lam) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v) + 0.07 / 7.0
    return -np.log(dens)


def entropy_cost(lam):
    grid = np.linspace(-1, 8, 901)
    c = pace_cost(grid, lam)
    p = np.exp(-c)
    p /= p.sum()
    return float((p * c).sum())


def huber(x, k=2.0):
    a = np.abs(x)
    return np.where(a <= k, 0.5 * a * a, k * a - 0.5 * k * k)


def viterbi(mid, spread, g, u, lam, w=1.0, dmax=DMAX, kappa=None):
    M, N1 = len(mid), len(g)
    N = N1 - 1
    sig = 0.03 + 0.5 * np.nan_to_num(spread, nan=0.1)
    E = w * huber((mid[:, None] - g[None, :]) / sig[:, None])
    E[np.isnan(mid)] = 0.0
    c0 = entropy_cost(lam) if kappa is None else float(pace_cost(np.array([lam]), lam)[0]) + kappa
    INF = 1e18
    D = np.full(N1, INF)
    D[0] = E[0, 0]
    back = np.zeros((M, N1), dtype=np.int8)
    trans = []
    for dl in range(dmax + 1):
        tc = np.full(N1, INF)
        tc[dl:] = pace_cost(u[dl:] - u[:N1 - dl], lam)
        if dl == 0:
            tc[0] = c0
            tc[N] = c0
        trans.append(tc)
    for t in range(1, M):
        best = D + trans[0]
        arg = np.zeros(N1, dtype=np.int8)
        for dl in range(1, dmax + 1):
            cand = np.full(N1, INF)
            cand[dl:] = D[:N1 - dl] + trans[dl][dl:]
            m = cand < best
            best[m] = cand[m]
            arg[m] = dl
        D = best + E[t]
        back[t] = arg
    n = np.empty(M, dtype=int)
    n[-1] = N
    total = D[N]
    for t in range(M - 1, 0, -1):
        n[t - 1] = n[t] - back[t, n[t]]
    return n, total


def align(mid, spread, g, u, w=W_DEFAULT, lams=LAMS, kappa=KAPPA_DEFAULT):
    best = None
    for lam in lams:
        n, c = viterbi(mid, spread, g, u, lam, w, kappa=kappa)
        if best is None or c < best[1]:
            best = (n, c, lam)
    return best


def point_minutes(n: np.ndarray, N: int) -> np.ndarray:
    """tau_k (k=1..N): index of the minute during which point k was completed."""
    return np.searchsorted(n, np.arange(1, N + 1), side="left")
