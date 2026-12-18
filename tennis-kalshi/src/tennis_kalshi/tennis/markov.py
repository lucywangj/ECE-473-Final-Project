"""Tennis as a Markov chain: the chance A wins the match from any score.

Inputs are serve-point probabilities: pA = P(A wins a point on A's serve),
pB = P(B wins a point on B's serve). Both may be numpy arrays of the same shape
(for example a grid of posterior draws in the in-match update); every
probability comes back with that shape.

A ``pressure`` function may shift the server's log-odds on particular points
(break points, tiebreaks, deciding sets, ...). It receives a ``PointContext``
and returns a number or an array. That is how the point model's pressure
effects, including Swiatek's own, enter the chain.

Exact rules handled: deuce and advantage, 7-point tiebreaks at 6-6, a
10-point tiebreak at 6-6 in the final set (Grand Slams), and who serves first
in each set (the alternation carries across sets; a tiebreak counts as one game
served by its first server).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .scoring import A, B, MatchFormat, Score, WTA_REGULAR, advance, tiebreak_server


@dataclass(frozen=True)
class PointContext:
    server: int                      # A or B
    kind: str                        # 'normal' | 'game_point' | 'break_point' | 'deuce' | 'tiebreak'
    set_point_server: bool = False   # this point wins the set for the server
    set_point_receiver: bool = False
    serving_for_set: bool = False    # server wins the set by holding this game
    serving_to_stay: bool = False    # server loses the set if broken this game
    deciding_set: bool = False
    server_sets_diff: int = 0        # server's sets minus receiver's sets (<0: "after losing a set")
    server_games_diff: int = 0       # server's games minus receiver's games in this set (0 in a tiebreak)


PressureFn = Callable[[PointContext], "float | np.ndarray"]


def _set_flags(sets, games, srv, fmt: MatchFormat):
    n = fmt.sets_to_win - 1
    deciding = tuple(sets) == (n, n)
    gs, gr = games[srv], games[1 - srv]
    win_by_hold = (gs + 1 >= 6 and gs + 1 - gr >= 2) or gs + 1 == 7
    lose_by_break = (gr + 1 >= 6 and gr + 1 - gs >= 2) or gr + 1 == 7
    return deciding, win_by_hold, lose_by_break, sets[srv] - sets[1 - srv]


def game_context(srv, i, j, sets, games, fmt: MatchFormat) -> PointContext:
    """Context of a point in a normal game at server-points i, receiver-points j (deuce = 3-3)."""
    deciding, sfs, stay, diff = _set_flags(sets, games, srv, fmt)
    if i == 3 and j == 3:
        kind = "deuce"
    elif (i == 3 and j < 3) or (i == 4 and j == 3):
        kind = "game_point"
    elif (j == 3 and i < 3) or (j == 4 and i == 3):
        kind = "break_point"
    else:
        kind = "normal"
    return PointContext(srv, kind, set_point_server=(kind == "game_point" and sfs),
                        set_point_receiver=(kind == "break_point" and stay),
                        serving_for_set=sfs, serving_to_stay=stay, deciding_set=deciding,
                        server_sets_diff=diff, server_games_diff=games[srv] - games[1 - srv])


def tiebreak_context(first, a, b, sets, fmt: MatchFormat) -> PointContext:
    """Context of tiebreak point at A-points a, B-points b, with ``first`` serving the tiebreak's first point."""
    n = fmt.sets_to_win - 1
    deciding = tuple(sets) == (n, n)
    to = fmt.final_set_tiebreak_to if deciding else fmt.tiebreak_to
    srv = tiebreak_server(first, a + b)
    mine, theirs = (a, b) if srv == A else (b, a)
    return PointContext(srv, "tiebreak",
                        set_point_server=(mine + 1 >= to and mine + 1 - theirs >= 2),
                        set_point_receiver=(theirs + 1 >= to and theirs + 1 - mine >= 2),
                        deciding_set=deciding, server_sets_diff=sets[srv] - sets[1 - srv])


def context_for(s: Score, fmt: MatchFormat) -> PointContext:
    """The PointContext of the next point at score ``s``."""
    if s.in_tiebreak:
        return tiebreak_context(s.server, s.points[A], s.points[B], s.sets, fmt)
    i, j = (s.points[A], s.points[B]) if s.server == A else (s.points[B], s.points[A])
    return game_context(s.server, i, j, s.sets, s.games, fmt)


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return np.log(p) - np.log1p(-p)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


class MarkovSolver:
    """Memoised win probabilities for one (pA, pB, format, pressure) setting."""

    def __init__(self, pA, pB, fmt: MatchFormat = WTA_REGULAR, pressure: PressureFn | None = None):
        self.lA = logit(pA)
        self.lB = logit(pB)
        self.shape = np.broadcast(self.lA, self.lB).shape
        self.fmt = fmt
        self.pressure = pressure
        self._pp: dict[PointContext, np.ndarray] = {}
        self._games: dict[tuple, dict] = {}
        self._tb: dict[tuple, np.ndarray] = {}
        self._V: dict[tuple, np.ndarray] = {}
        self.one = np.ones(self.shape)
        self.zero = np.zeros(self.shape)

    # ---- one point -----------------------------------------------------------
    def p_server(self, ctx: PointContext) -> np.ndarray:
        """P(server wins the point) in this context."""
        if ctx not in self._pp:
            base = self.lA if ctx.server == A else self.lB
            if self.pressure is not None:
                base = base + self.pressure(ctx)
            self._pp[ctx] = sigmoid(base) * self.one
        return self._pp[ctx]

    def p_A_wins_point(self, ctx: PointContext) -> np.ndarray:
        p = self.p_server(ctx)
        return p if ctx.server == A else 1.0 - p

    # ---- contexts -----------------------------------------------------------
    def _game_ctx(self, srv, i, j, sets, games) -> PointContext:
        return game_context(srv, i, j, sets, games, self.fmt)

    # ---- games ---------------------------------------------------------------
    def _game_table(self, srv, sets, games) -> dict:
        """P(server wins the game) from every point state of a normal game."""
        key = (srv, sets, games)
        if key in self._games:
            return self._games[key]
        pp = {(i, j): self.p_server(self._game_ctx(srv, i, j, sets, games))
              for i in range(5) for j in range(5) if (i, j) in _GAME_STATES}
        pD, pAI, pAO = pp[(3, 3)], pp[(4, 3)], pp[(3, 4)]
        PD = pD * pAI / (1.0 - pD * (1.0 - pAI) - (1.0 - pD) * pAO)
        P = {(3, 3): PD, (4, 3): pAI + (1.0 - pAI) * PD, (3, 4): pAO * PD}

        def get(i, j):
            if (i, j) in P:
                return P[(i, j)]
            if i == 4:
                return self.one
            if j == 4:
                return self.zero
            raise KeyError((i, j))

        for total in range(5, -1, -1):
            for i in range(min(3, total), -1, -1):
                j = total - i
                if j > 3 or (i, j) == (3, 3):
                    continue
                p = pp[(i, j)]
                P[(i, j)] = p * get(i + 1, j) + (1.0 - p) * get(i, j + 1)
        self._games[key] = P
        return P

    def game_prob(self, srv, sets, games, i=0, j=0) -> np.ndarray:
        """P(server wins the game) from server-points i, receiver-points j."""
        if i >= 3 and j >= 3:
            d = i - j
            i, j = (3, 3) if d == 0 else ((4, 3) if d == 1 else (3, 4))
        return self._game_table(srv, sets, games)[(i, j)]

    # ---- tiebreaks ---------------------------------------------------------------
    def _tb_ctx(self, first, a, b, sets) -> PointContext:
        return tiebreak_context(first, a, b, sets, self.fmt)

    def tiebreak_prob(self, first, sets, a=0, b=0) -> np.ndarray:
        """P(A wins the tiebreak) from tiebreak points a (A) and b (B)."""
        key = (first, sets, a, b)
        if key in self._tb:
            return self._tb[key]
        fmt = self.fmt
        n = fmt.sets_to_win - 1
        to = fmt.final_set_tiebreak_to if sets == (n, n) else fmt.tiebreak_to
        if a >= to and a - b >= 2:
            out = self.one
        elif b >= to and b - a >= 2:
            out = self.zero
        elif a == b and a >= to - 1:
            out = self._tb_tie(first, sets, a)
        else:
            q = self.p_A_wins_point(self._tb_ctx(first, a, b, sets))
            out = q * self.tiebreak_prob(first, sets, a + 1, b) + (1.0 - q) * self.tiebreak_prob(first, sets, a, b + 1)
        self._tb[key] = out
        return out

    def _tb_tie(self, first, sets, t) -> np.ndarray:
        """Exact value at a tie t-t (t >= to-1): solves the two-state cycle of who serves first at the tie."""
        def coeffs(tt):
            q1 = self.p_A_wins_point(self._tb_ctx(first, tt, tt, sets))
            q2a = self.p_A_wins_point(self._tb_ctx(first, tt + 1, tt, sets))   # A one point up
            q2b = self.p_A_wins_point(self._tb_ctx(first, tt, tt + 1, sets))   # B one point up
            return q1 * q2a, q1 * (1.0 - q2a) + (1.0 - q1) * q2b
        a1, b1 = coeffs(t)
        a2, b2 = coeffs(t + 1)
        return (a1 + b1 * a2) / (1.0 - b1 * b2)

    # ---- sets and the match -------------------------------------------------------
    def _after_game(self, sets, ga, gb, nxt) -> np.ndarray:
        if (ga >= 6 and ga - gb >= 2) or ga == 7:
            return self.V((sets[A] + 1, sets[B]), (0, 0), nxt)
        if (gb >= 6 and gb - ga >= 2) or gb == 7:
            return self.V((sets[A], sets[B] + 1), (0, 0), nxt)
        return self.V(sets, (ga, gb), nxt)

    def V(self, sets, games, srv) -> np.ndarray:
        """P(A wins the match) at the start of a game (or tiebreak) with this server."""
        need = self.fmt.sets_to_win
        if sets[A] >= need:
            return self.one
        if sets[B] >= need:
            return self.zero
        key = (sets, games, srv)
        if key in self._V:
            return self._V[key]
        if games == (6, 6):
            p = self.tiebreak_prob(srv, sets)
            out = p * self.V((sets[A] + 1, sets[B]), (0, 0), 1 - srv) + \
                (1.0 - p) * self.V((sets[A], sets[B] + 1), (0, 0), 1 - srv)
        else:
            g = self.game_prob(srv, sets, games)
            pa = g if srv == A else 1.0 - g
            ga, gb = games
            out = pa * self._after_game(sets, ga + 1, gb, 1 - srv) + \
                (1.0 - pa) * self._after_game(sets, ga, gb + 1, 1 - srv)
        self._V[key] = out
        return out

    # ---- public --------------------------------------------------------------------
    def win_prob(self, s: Score = Score()) -> np.ndarray:
        """P(A wins the match) from any score."""
        if s.is_over(self.fmt):
            return self.one if s.winner(self.fmt) == A else self.zero
        if s.in_tiebreak:
            p = self.tiebreak_prob(s.server, s.sets, *s.points)
            return p * self.V((s.sets[A] + 1, s.sets[B]), (0, 0), 1 - s.server) + \
                (1.0 - p) * self.V((s.sets[A], s.sets[B] + 1), (0, 0), 1 - s.server)
        srv = s.server
        i, j = (s.points[A], s.points[B]) if srv == A else (s.points[B], s.points[A])
        g = self.game_prob(srv, s.sets, s.games, i, j)
        pa = g if srv == A else 1.0 - g
        ga, gb = s.games
        return pa * self._after_game(s.sets, ga + 1, gb, 1 - srv) + \
            (1.0 - pa) * self._after_game(s.sets, ga, gb + 1, 1 - srv)

    def importance(self, s: Score) -> np.ndarray:
        """How much A's win probability swings on the next point: P(win | A wins it) - P(win | B wins it)."""
        return self.win_prob(advance(s, A, self.fmt)) - self.win_prob(advance(s, B, self.fmt))

    def set_score_probs(self, sets, first_server) -> dict[tuple[int, int], np.ndarray]:
        """Distribution of the final games score of a set that starts 0-0 with this server.

        Used to update serve-point beliefs from a completed set's score when no
        point-by-point data exists (e.g. knowing only that set 1 ended 6-3).
        """
        mass = {((0, 0), first_server): self.one}
        final: dict[tuple[int, int], np.ndarray] = {}
        for total in range(0, 13):
            nxt_mass: dict = {}
            for (games, srv), m in mass.items():
                if sum(games) != total:
                    continue
                ga, gb = games
                if games == (6, 6):
                    p = self.tiebreak_prob(srv, sets)
                    final[(7, 6)] = final.get((7, 6), 0) + m * p
                    final[(6, 7)] = final.get((6, 7), 0) + m * (1.0 - p)
                    continue
                g = self.game_prob(srv, sets, games)
                pa = g if srv == A else 1.0 - g
                for (na, nb), w in (((ga + 1, gb), pa), ((ga, gb + 1), 1.0 - pa)):
                    if (na >= 6 and na - nb >= 2) or (nb >= 6 and nb - na >= 2):
                        final[(na, nb)] = final.get((na, nb), 0) + m * w
                    else:
                        k = ((na, nb), 1 - srv)
                        nxt_mass[k] = nxt_mass.get(k, 0) + m * w
            mass = {**{k: v for k, v in mass.items() if sum(k[0]) > total}, **nxt_mass}
        return final


_GAME_STATES = {(i, j) for i in range(4) for j in range(4)} | {(4, 3), (3, 4)}


def match_win_prob(pA, pB, fmt: MatchFormat = WTA_REGULAR, score: Score = Score(), pressure=None):
    """One-shot convenience wrapper."""
    return MarkovSolver(pA, pB, fmt, pressure).win_prob(score)
