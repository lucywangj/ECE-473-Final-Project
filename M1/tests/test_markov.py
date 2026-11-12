"""Checks the exact Markov chain against known values and a brute-force simulator.

Run:  python -m pytest -q tests/
"""
import random

import pytest

from paris_forecast.markov import (MatchFormat, PARIS_FORMAT, ScoreState, game_hold,
                                   match_win_prob, tiebreak_win, win_prob_at_state)


def test_game_hold_known_values():
    assert game_hold(0.5) == pytest.approx(0.5)
    # textbook value: p = 0.6 -> 0.7357
    assert game_hold(0.6) == pytest.approx(0.73573, abs=1e-4)
    assert game_hold(0.6, 3, 3) == pytest.approx(0.36 / 0.52)


def test_symmetry():
    for fmt in (PARIS_FORMAT, MatchFormat(5, "tb10"), MatchFormat(5, "adv")):
        assert match_win_prob(0.64, 0.64, fmt) == pytest.approx(0.5)
        a = match_win_prob(0.66, 0.61, fmt)
        b = match_win_prob(0.61, 0.66, fmt)
        assert a + b == pytest.approx(1.0)


def test_state_at_start_equals_prematch():
    for A_first in (True, False):
        st = ScoreState(A_serving=A_first)
        assert win_prob_at_state(0.67, 0.62, st) == pytest.approx(
            match_win_prob(0.67, 0.62, PARIS_FORMAT, A_serves_first=A_first))


def test_terminal_like_states():
    # A up a set and serving at 5-0, 40-0 in the second: near-certain win
    st = ScoreState(1, 0, 5, 0, 3, 0, True)
    assert win_prob_at_state(0.65, 0.65, st) > 0.99
    # tiebreak: A at match point 6-0 on own serve in a deciding set
    st = ScoreState(1, 1, 6, 6, 6, 0, True, True)
    assert win_prob_at_state(0.65, 0.65, st) > 0.99


# ---------------------------------------------------------------- simulator
def simulate(pA, pB, fmt, st, rng):
    """Brute-force simulation of the rest of a match from state `st`."""
    sA, sB, gA, gB, a, b = st.sets_A, st.sets_B, st.games_A, st.games_B, st.points_A, st.points_B
    A_srv, tb = st.A_serving, st.in_tiebreak
    n = fmt.sets_to_win
    tb_first = None
    if tb:
        k = a + b
        tb_first = A_srv if ((k + 1) // 2) % 2 == 0 else (not A_srv)
    while True:
        rule = fmt.rule_for_set(sA, sB)
        p = pA if A_srv else 1 - pB
        if rng.random() < p:
            a += 1
        else:
            b += 1
        if tb:
            target = 10 if rule == "tb10" else 7
            done = (a >= target or b >= target) and abs(a - b) >= 2
            if not done:
                k = a + b
                A_srv = tb_first if ((k + 1) // 2) % 2 == 0 else (not tb_first)
                continue
            A_won_set = a > b
            A_srv = not tb_first
            tb = False
        else:
            # who won the game? (a/b are A/B points here)
            done = (a >= 4 or b >= 4) and abs(a - b) >= 2
            if not done:
                continue
            if a > b:
                gA += 1
            else:
                gB += 1
            a = b = 0
            A_srv = not A_srv
            if rule != "adv" and gA == 6 and gB == 6:
                tb = True
                tb_first = A_srv
                continue
            if rule == "adv":
                set_over = (gA >= 6 or gB >= 6) and abs(gA - gB) >= 2
            else:
                set_over = ((gA >= 6 or gB >= 6) and abs(gA - gB) >= 2)
            if not set_over:
                continue
            A_won_set = gA > gB
        a = b = 0
        gA = gB = 0
        if A_won_set:
            sA += 1
        else:
            sB += 1
        if sA >= n:
            return 1
        if sB >= n:
            return 0


@pytest.mark.parametrize("fmt,st", [
    (PARIS_FORMAT, ScoreState()),
    (PARIS_FORMAT, ScoreState(0, 1, 4, 5, 2, 3, False)),
    (PARIS_FORMAT, ScoreState(1, 1, 6, 6, 3, 4, True, True)),
    (MatchFormat(5, "adv"), ScoreState(2, 2, 5, 5, 0, 0, True)),
    (MatchFormat(5, "tb10"), ScoreState(2, 2, 6, 6, 5, 6, False, True)),
])
def test_against_simulation(fmt, st):
    rng = random.Random(7)
    pA, pB = 0.66, 0.62
    n = 40_000
    sim = sum(simulate(pA, pB, fmt, st, rng) for _ in range(n)) / n
    exact = win_prob_at_state(pA, pB, st, fmt)
    assert exact == pytest.approx(sim, abs=0.012)


def test_tiebreak_symmetry():
    assert tiebreak_win(0.6, 0.6) == pytest.approx(0.5)


def test_anchor_serve_probs_hits_target_and_keeps_mean():
    from paris_forecast.model import anchor_serve_probs
    for target in (0.1, 0.5, 0.83):
        pA, pB = anchor_serve_probs(0.66, 0.62, target, PARIS_FORMAT)
        assert abs(match_win_prob(pA, pB, PARIS_FORMAT, True) - target) < 1e-6
        assert abs((pA + pB) - (0.66 + 0.62)) < 1e-9
