"""Exact hierarchical Markov chain for a tennis match.

Given the probability that each player wins a point on their own serve, this module
computes the probability that player A wins the match from ANY score state:
point -> game -> tiebreak -> set -> match. No simulation; everything is exact
(closed forms are used for the infinite deuce / tiebreak / advantage-set loops).

Conventions
-----------
pA  = P(A wins a point when A serves)
pB  = P(B wins a point when B serves)
Serve alternates every game across sets; a tiebreak counts as one game for the
alternation, i.e. the player who served first in a tiebreak receives first in the
next set.

Set rules (what happens at 6-6):
  "tb7"  - standard 7-point tiebreak (all sets at the Paris Masters)
  "tb10" - 10-point tiebreak (final set of Grand Slams since 2022)
  "adv"  - advantage set, play on until someone leads by two games
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

SET_RULES = ("tb7", "tb10", "adv")


# --------------------------------------------------------------------------- game
def game_hold(p: float, a: int = 0, b: int = 0) -> float:
    """P(server wins the game) when the server has `a` points and the returner `b`.

    Points are counted 0,1,2,3,4... (0,15,30,40,game); 3-3 is deuce, 4-3 is AD-in.
    """
    q = 1.0 - p
    deuce = p * p / (p * p + q * q)
    return _game_hold(p, deuce, a, b)


def _game_hold(p, deuce, a, b):
    if a >= 4 and a - b >= 2:
        return 1.0
    if b >= 4 and b - a >= 2:
        return 0.0
    if a >= 3 and b >= 3:
        if a == b:
            return deuce
        if a == b + 1:
            return p + (1 - p) * deuce
        return p * deuce  # b == a + 1
    return p * _game_hold(p, deuce, a + 1, b) + (1 - p) * _game_hold(p, deuce, a, b + 1)


# ---------------------------------------------------------------------- tiebreak
def tb_server_is_first(k: int) -> bool:
    """Is the tiebreak's first server serving point index k (0-based)? Pattern A,BB,AA,BB..."""
    return ((k + 1) // 2) % 2 == 0


def tiebreak_win(pA: float, pB: float, a: int = 0, b: int = 0,
                 first_server_A: bool = True, target: int = 7) -> float:
    """P(A wins the tiebreak) from A's points `a`, B's points `b`."""
    x = pA          # P(A wins point | A serves)
    y = 1.0 - pB    # P(A wins point | B serves)
    both = x * y
    lose_both = (1 - x) * (1 - y)
    deuce = both / (both + lose_both)

    @lru_cache(maxsize=None)
    def rec(a, b):
        if a >= target and a - b >= 2:
            return 1.0
        if b >= target and b - a >= 2:
            return 0.0
        if a == b and a >= target - 1:
            # from an even point index, each player serves one of the next two points
            return deuce
        k = a + b
        A_serves = tb_server_is_first(k) == first_server_A
        pw = x if A_serves else y
        return pw * rec(a + 1, b) + (1 - pw) * rec(a, b + 1)

    return rec(a, b)


# --------------------------------------------------------------------------- set
def set_outcomes(pA: float, pB: float, gA: int = 0, gB: int = 0,
                 A_serves_next: bool = True, rule: str = "tb7"):
    """Distribution over (set winner, who serves first in the next set).

    Returns a 4-tuple of probabilities:
      (A wins & A serves next set, A wins & B serves next,
       B wins & A serves next,     B wins & B serves next)
    """
    return _set_outcomes(round(pA, 12), round(pB, 12), gA, gB, A_serves_next, rule)


@lru_cache(maxsize=200_000)
def _set_outcomes(pA, pB, gA, gB, A_next, rule):
    hA = game_hold(pA)
    hB = game_hold(pB)

    def terminal(gA, gB):
        if rule == "adv":
            if gA >= 6 and gA - gB >= 2:
                return "A"
            if gB >= 6 and gB - gA >= 2:
                return "B"
            return None
        if (gA >= 6 and gA - gB >= 2) or gA == 7:
            return "A"
        if (gB >= 6 and gB - gA >= 2) or gB == 7:
            return "B"
        return None

    def pack(winner_A: bool, A_next: bool, prob: float = 1.0):
        out = [0.0, 0.0, 0.0, 0.0]
        out[(0 if winner_A else 2) + (0 if A_next else 1)] = prob
        return out

    memo = {}

    def rec(gA, gB, A_next):
        key = (gA, gB, A_next)
        if key in memo:
            return memo[key]
        t = terminal(gA, gB)
        if t is not None:
            res = pack(t == "A", A_next)
        elif rule != "adv" and gA == 6 and gB == 6:
            target = 10 if rule == "tb10" else 7
            pw = tiebreak_win(pA, pB, 0, 0, first_server_A=A_next, target=target)
            # the tiebreak counts as one game: the first TB server receives next set
            res = [0.0, 0.0, 0.0, 0.0]
            nxt_A = not A_next
            res = [a + b for a, b in zip(pack(True, nxt_A, pw), pack(False, nxt_A, 1 - pw))]
        elif rule == "adv" and gA == gB and gA >= 5:
            # pair of games (one served by each); win both to take the set.
            h_serv = hA if A_next else hB
            h_other = hB if A_next else hA
            # P(A wins both games in the pair)
            if A_next:
                a_both = hA * (1 - hB)
                b_both = (1 - hA) * hB
            else:
                a_both = (1 - hB) * hA
                b_both = hB * (1 - hA)
            pw = a_both / (a_both + b_both)
            # after two games the server is back to A_next
            res = [a + b for a, b in zip(pack(True, A_next, pw), pack(False, A_next, 1 - pw))]
            _ = h_serv, h_other
        else:
            h = hA if A_next else hB
            win_A = h if A_next else 1 - h
            r1 = rec(gA + 1, gB, not A_next)
            r2 = rec(gA, gB + 1, not A_next)
            res = [win_A * u + (1 - win_A) * v for u, v in zip(r1, r2)]
        memo[key] = res
        return res

    return tuple(rec(gA, gB, A_next))


# ------------------------------------------------------------------------- match
@dataclass(frozen=True)
class MatchFormat:
    best_of: int = 3
    final_set_rule: str = "tb7"   # Paris Masters: tb7 in every set
    set_rule: str = "tb7"

    @property
    def sets_to_win(self) -> int:
        return self.best_of // 2 + 1

    def rule_for_set(self, sA: int, sB: int) -> str:
        return self.final_set_rule if sA + sB == self.best_of - 1 else self.set_rule


PARIS_FORMAT = MatchFormat(best_of=3, final_set_rule="tb7")


def match_win_from_set_start(pA: float, pB: float, sA: int, sB: int,
                             A_serves_first: bool, fmt: MatchFormat = PARIS_FORMAT) -> float:
    return _match_from_set_start(round(pA, 12), round(pB, 12), sA, sB, A_serves_first, fmt)


@lru_cache(maxsize=200_000)
def _match_from_set_start(pA, pB, sA, sB, A_first, fmt):
    n = fmt.sets_to_win
    if sA >= n:
        return 1.0
    if sB >= n:
        return 0.0
    o = _set_outcomes(pA, pB, 0, 0, A_first, fmt.rule_for_set(sA, sB))
    return (o[0] * _match_from_set_start(pA, pB, sA + 1, sB, True, fmt)
            + o[1] * _match_from_set_start(pA, pB, sA + 1, sB, False, fmt)
            + o[2] * _match_from_set_start(pA, pB, sA, sB + 1, True, fmt)
            + o[3] * _match_from_set_start(pA, pB, sA, sB + 1, False, fmt))


def match_win_prob(pA: float, pB: float, fmt: MatchFormat = PARIS_FORMAT,
                   A_serves_first: bool | None = None) -> float:
    """Pre-match P(A wins). If the first server is unknown, average over the toss."""
    if A_serves_first is None:
        return 0.5 * (match_win_from_set_start(pA, pB, 0, 0, True, fmt)
                      + match_win_from_set_start(pA, pB, 0, 0, False, fmt))
    return match_win_from_set_start(pA, pB, 0, 0, A_serves_first, fmt)


@dataclass
class ScoreState:
    """Score immediately BEFORE a point is played, from player A's perspective."""
    sets_A: int = 0
    sets_B: int = 0
    games_A: int = 0
    games_B: int = 0
    points_A: int = 0       # points in the current game / tiebreak
    points_B: int = 0
    A_serving: bool = True  # who serves THIS point
    in_tiebreak: bool = False


def win_prob_at_state(pA: float, pB: float, st: ScoreState,
                      fmt: MatchFormat = PARIS_FORMAT) -> float:
    """P(A wins the match) from an arbitrary in-play score state."""
    pA = round(pA, 12)
    pB = round(pB, 12)
    n = fmt.sets_to_win
    if st.sets_A >= n:
        return 1.0
    if st.sets_B >= n:
        return 0.0
    rule = fmt.rule_for_set(st.sets_A, st.sets_B)

    def after_set(A_won: bool, A_next: bool) -> float:
        sA = st.sets_A + (1 if A_won else 0)
        sB = st.sets_B + (0 if A_won else 1)
        return _match_from_set_start(pA, pB, sA, sB, A_next, fmt)

    def from_set_state(gA, gB, A_next) -> float:
        o = _set_outcomes(pA, pB, gA, gB, A_next, rule)
        return (o[0] * after_set(True, True) + o[1] * after_set(True, False)
                + o[2] * after_set(False, True) + o[3] * after_set(False, False))

    if st.in_tiebreak:
        k = st.points_A + st.points_B
        # who served the first point of this tiebreak?
        first_A = st.A_serving if tb_server_is_first(k) else (not st.A_serving)
        target = 10 if rule == "tb10" else 7
        pw = tiebreak_win(pA, pB, st.points_A, st.points_B, first_A, target)
        nxt = not first_A
        return pw * after_set(True, nxt) + (1 - pw) * after_set(False, nxt)

    # regular game in progress
    if st.A_serving:
        h = game_hold(pA, st.points_A, st.points_B)
        win_game_A = h
    else:
        h = game_hold(pB, st.points_B, st.points_A)
        win_game_A = 1 - h
    A_next = not st.A_serving
    return (win_game_A * from_set_state(st.games_A + 1, st.games_B, A_next)
            + (1 - win_game_A) * from_set_state(st.games_A, st.games_B + 1, A_next))
