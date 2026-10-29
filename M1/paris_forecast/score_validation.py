"""Deterministic score replay for the formats supported by Emma's Markov model.

State is PRE-point and player-oriented. Normal-game deuce is canonicalized to
3-3, 4-3 or 3-4; tiebreak scores are never compressed.
"""
from __future__ import annotations


def advance(state, p1_won: bool, best_of: int, final_set_rule: str):
    """Return (next_state, match_winner), with winner 1/2 only at termination."""
    s1, s2, g1, g2, a, b, server1, tb = state
    rule = final_set_rule if s1 + s2 == best_of - 1 else "tb7"
    old_k = a + b
    a += int(p1_won)
    b += int(not p1_won)
    if tb:
        first1 = server1 if ((old_k + 1) // 2) % 2 == 0 else not server1
        target = 10 if rule == "tb10" else 7
        if max(a, b) < target or abs(a - b) < 2:
            server1 = first1 if ((a + b + 1) // 2) % 2 == 0 else not first1
            return (s1, s2, g1, g2, a, b, server1, True), None
        set1 = a > b
        server1 = not first1
    else:
        if max(a, b) < 4 or abs(a - b) < 2:
            if min(a, b) > 3:
                a, b = a - min(a, b) + 3, b - min(a, b) + 3
            return (s1, s2, g1, g2, a, b, server1, False), None
        g1 += int(a > b)
        g2 += int(b > a)
        server1 = not server1
        if not (max(g1, g2) >= 6 and abs(g1 - g2) >= 2):
            tb = rule != "adv" and g1 == g2 == 6
            return (s1, s2, g1, g2, 0, 0, server1, tb), None
        set1 = g1 > g2
    s1 += int(set1)
    s2 += int(not set1)
    winner = (1 if s1 > s2 else 2) if max(s1, s2) == best_of // 2 + 1 else None
    return (s1, s2, 0, 0, 0, 0, server1, False), winner


STATE_COLUMNS = ["sets1", "sets2", "games1", "games2", "pts1", "pts2",
                 "p1_serving", "in_tiebreak"]


def replay(points, best_of: int, final_set_rule: str):
    """Return (status, winner, reason, source_pt) for one sorted match.

    A valid prefix is 'partial': it can train serve ratings, but never receives
    a match outcome. A missing or inconsistent point invalidates the whole path.
    """
    expected = (0, 0, 0, 0, 0, 0, True, False)
    winner = None
    cols = ["pt"] + STATE_COLUMNS + ["p1_won"]
    for expected_pt, row in enumerate(points[cols].itertuples(index=False, name=None), 1):
        pt, *rest = row
        if pt != expected_pt:
            return "invalid", None, "point_gap_or_missing_start", pt
        if winner is not None:
            return "invalid", None, "points_after_match_end", pt
        if tuple(rest[:-1]) != expected:
            return "invalid", None, "score_or_server_transition", pt
        expected, winner = advance(expected, bool(rest[-1]), best_of, final_set_rule)
    return ("complete" if winner is not None else "partial"), winner, "", None
