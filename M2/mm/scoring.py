from __future__ import annotations

from dataclasses import replace

from paris_forecast.markov import MatchFormat, ScoreState, tb_server_is_first


def _set_done(gA: int, gB: int, rule: str) -> bool:
    if rule == "adv":
        return max(gA, gB) >= 6 and abs(gA - gB) >= 2
    return (max(gA, gB) >= 6 and abs(gA - gB) >= 2) or max(gA, gB) == 7


def next_state(st: ScoreState, A_won: bool, fmt: MatchFormat) -> ScoreState | None:
    rule = fmt.rule_for_set(st.sets_A, st.sets_B)
    a, b = st.points_A + A_won, st.points_B + (not A_won)

    if st.in_tiebreak:
        target = 10 if rule == "tb10" else 7
        k = st.points_A + st.points_B
        first_A = st.A_serving if tb_server_is_first(k) else (not st.A_serving)
        if max(a, b) >= target and abs(a - b) >= 2:
            return _end_set(st, a > b, next_server_A=not first_A, fmt=fmt)
        nxt_A = first_A if tb_server_is_first(k + 1) else (not first_A)
        return replace(st, points_A=a, points_B=b, A_serving=nxt_A)

    if not (max(a, b) >= 4 and abs(a - b) >= 2):
        if a >= 3 and b >= 3 and a == b:
            a = b = 3
        return replace(st, points_A=a, points_B=b)

    gA, gB = st.games_A + (a > b), st.games_B + (b > a)
    server_A = not st.A_serving
    if _set_done(gA, gB, rule):
        return _end_set(st, gA > gB, next_server_A=server_A, fmt=fmt)
    tb = rule != "adv" and gA == 6 and gB == 6
    return replace(st, games_A=gA, games_B=gB, points_A=0, points_B=0,
                   A_serving=server_A, in_tiebreak=tb)


def _end_set(st: ScoreState, A_won_set: bool, next_server_A: bool, fmt: MatchFormat):
    sA, sB = st.sets_A + A_won_set, st.sets_B + (not A_won_set)
    if max(sA, sB) >= fmt.sets_to_win:
        return None
    return ScoreState(sA, sB, 0, 0, 0, 0, next_server_A, False)
