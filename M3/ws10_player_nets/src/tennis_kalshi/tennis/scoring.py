"""Tennis scoring: the score of a match and how one point moves it.

Players are A (index 0) and B (index 1). ``Score.server`` is who serves the
current game; in a tiebreak it is who served the tiebreak's first point.
Deuce games are kept small: 3-3 is deuce, 4-3 advantage server, 3-4 advantage receiver.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

A, B = 0, 1


@dataclass(frozen=True)
class MatchFormat:
    best_of: int = 3
    tiebreak_to: int = 7             # tiebreak at 6-6 in ordinary sets
    final_set_tiebreak_to: int = 7   # 7 at WTA events; 10 at the Grand Slams since 2022

    @property
    def sets_to_win(self) -> int:
        return self.best_of // 2 + 1


WTA_REGULAR = MatchFormat(3, 7, 7)
WTA_SLAM = MatchFormat(3, 7, 10)
SLAMS = ("australian open", "roland garros", "wimbledon", "us open")


def format_for(tournament: str | None) -> MatchFormat:
    t = (tournament or "").lower()
    return WTA_SLAM if any(s in t for s in SLAMS) else WTA_REGULAR


@dataclass(frozen=True)
class Score:
    sets: tuple[int, int] = (0, 0)
    games: tuple[int, int] = (0, 0)
    points: tuple[int, int] = (0, 0)
    server: int = A

    @property
    def in_tiebreak(self) -> bool:
        return self.games == (6, 6)

    def deciding_set(self, fmt: MatchFormat) -> bool:
        n = fmt.sets_to_win - 1
        return self.sets == (n, n)

    def is_over(self, fmt: MatchFormat) -> bool:
        return max(self.sets) >= fmt.sets_to_win

    def winner(self, fmt: MatchFormat) -> int | None:
        if self.sets[A] >= fmt.sets_to_win:
            return A
        if self.sets[B] >= fmt.sets_to_win:
            return B
        return None


def tiebreak_server(first: int, points_played: int) -> int:
    """Server of tiebreak point number k (0-based): first, then two each, alternating."""
    return first if ((points_played + 1) // 2) % 2 == 0 else 1 - first


def point_server(s: Score) -> int:
    if s.in_tiebreak:
        return tiebreak_server(s.server, s.points[A] + s.points[B])
    return s.server


def _end_set(s: Score, set_winner: int, next_server: int) -> Score:
    sets = list(s.sets)
    sets[set_winner] += 1
    return Score((sets[A], sets[B]), (0, 0), (0, 0), next_server)


def advance(s: Score, winner: int, fmt: MatchFormat) -> Score:
    """The score after ``winner`` takes the next point."""
    if s.is_over(fmt):
        raise ValueError("match is over")
    pa, pb = s.points
    pa, pb = pa + (winner == A), pb + (winner == B)
    if s.in_tiebreak:
        to = fmt.final_set_tiebreak_to if s.deciding_set(fmt) else fmt.tiebreak_to
        if (pa >= to and pa - pb >= 2) or (pb >= to and pb - pa >= 2):
            # the tiebreak counts as one game served by its first server
            return _end_set(s, A if pa > pb else B, next_server=1 - s.server)
        return replace(s, points=(pa, pb))
    srv = s.server
    ps, pr = (pa, pb) if srv == A else (pb, pa)
    if ps >= 4 and ps - pr >= 2:
        game_winner = srv
    elif pr >= 4 and pr - ps >= 2:
        game_winner = 1 - srv
    else:
        if pa >= 3 and pb >= 3:  # keep deuce games small
            d = pa - pb
            pa, pb = (3, 3) if d == 0 else ((4, 3) if d == 1 else (3, 4))
        return replace(s, points=(pa, pb))
    g = list(s.games)
    g[game_winner] += 1
    ga, gb = g
    if (ga >= 6 and ga - gb >= 2) or (gb >= 6 and gb - ga >= 2):
        return _end_set(s, A if ga > gb else B, next_server=1 - srv)
    return Score(s.sets, (ga, gb), (0, 0), 1 - srv)


def server_receiver_points(s: Score) -> tuple[int, int]:
    """Points of the game's server and receiver (normal games only)."""
    return (s.points[A], s.points[B]) if s.server == A else (s.points[B], s.points[A])
