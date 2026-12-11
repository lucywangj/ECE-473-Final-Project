import numpy as np
import pytest

from tennis_kalshi.tennis.markov import MarkovSolver, PointContext, sigmoid, logit
from tennis_kalshi.tennis.scoring import A, B, Score, WTA_REGULAR, WTA_SLAM, advance, point_server


def game_closed_form(p):
    q = 1 - p
    return p**4 * (1 + 4 * q + 10 * q**2) + 20 * p**3 * q**3 * p**2 / (1 - 2 * p * q)


def test_game_probability_matches_closed_form():
    s = MarkovSolver(0.6, 0.6)
    assert s.game_prob(A, (0, 0), (0, 0)) == pytest.approx(game_closed_form(0.6), abs=1e-12)
    assert game_closed_form(0.6) == pytest.approx(0.7357, abs=1e-4)


@pytest.mark.parametrize("fmt", [WTA_REGULAR, WTA_SLAM])
def test_equal_players_are_even(fmt):
    for srv in (A, B):
        assert float(MarkovSolver(0.57, 0.57, fmt).win_prob(Score(server=srv))) == pytest.approx(0.5, abs=1e-12)


def test_vectorised_equals_scalar():
    pa, pb = np.array([0.55, 0.62, 0.70]), np.array([0.60, 0.58, 0.52])
    vec = MarkovSolver(pa, pb).win_prob(Score(sets=(1, 0), games=(2, 3), points=(1, 2), server=B))
    for k in range(3):
        sc = MarkovSolver(pa[k], pb[k]).win_prob(Score(sets=(1, 0), games=(2, 3), points=(1, 2), server=B))
        assert vec[k] == pytest.approx(float(sc), abs=1e-12)


def test_set_score_distribution_sums_to_one_and_matches_set_odds():
    s = MarkovSolver(0.63, 0.55)
    dist = s.set_score_probs((0, 0), A)
    assert sum(float(v) for v in dist.values()) == pytest.approx(1.0, abs=1e-12)
    p_a_set = sum(float(v) for (ga, gb), v in dist.items() if ga > gb)
    # P(A wins set 1) equals P(A wins match) under a 'first to one set' format
    from tennis_kalshi.tennis.scoring import MatchFormat
    one_set = MarkovSolver(0.63, 0.55, MatchFormat(best_of=1)).win_prob(Score(server=A))
    assert p_a_set == pytest.approx(float(one_set), abs=1e-12)


def pressure(ctx: PointContext):
    shift = 0.0
    if ctx.kind == "break_point":
        shift -= 0.25
    if ctx.kind == "tiebreak":
        shift += 0.15 if ctx.server == A else -0.10
    if ctx.deciding_set:
        shift -= 0.1
    if ctx.server_sets_diff < 0:
        shift += 0.05
    if ctx.set_point_receiver:
        shift -= 0.2
    return shift


def simulate(pa, pb, score, fmt, rng, n):
    wins = 0
    la, lb = logit(pa), logit(pb)
    solver = MarkovSolver(pa, pb, fmt, pressure)  # only to reuse its context builders
    for _ in range(n):
        s = score
        while not s.is_over(fmt):
            srv = point_server(s)
            if s.in_tiebreak:
                ctx = solver._tb_ctx(s.server, s.points[A], s.points[B], s.sets)
            else:
                i, j = (s.points[A], s.points[B]) if s.server == A else (s.points[B], s.points[A])
                ctx = solver._game_ctx(s.server, i, j, s.sets, s.games)
            assert ctx.server == srv
            p = float(sigmoid((la if srv == A else lb) + pressure(ctx)))
            won_by_server = rng.random() < p
            s = advance(s, srv if won_by_server else 1 - srv, fmt)
        wins += s.winner(fmt) == A
    return wins / n


@pytest.mark.parametrize("fmt,score", [
    (WTA_REGULAR, Score(sets=(1, 1), games=(5, 6), points=(2, 1), server=A)),
    (WTA_SLAM, Score(sets=(1, 1), games=(6, 6), points=(4, 5), server=B)),
    (WTA_REGULAR, Score(sets=(0, 1), games=(3, 3), points=(0, 0), server=B)),
])
def test_dp_agrees_with_simulation_under_pressure(fmt, score):
    rng = np.random.default_rng(7)
    pa, pb = 0.61, 0.57
    exact = float(MarkovSolver(pa, pb, fmt, pressure).win_prob(score))
    n = 12000
    sim = simulate(pa, pb, score, fmt, rng, n)
    se = np.sqrt(exact * (1 - exact) / n)
    assert abs(sim - exact) < 4 * se + 1e-3


def test_importance_is_largest_on_a_match_point():
    s = MarkovSolver(0.6, 0.6)
    match_point = Score(sets=(1, 1), games=(5, 4), points=(3, 2), server=A)
    quiet = Score(sets=(0, 0), games=(1, 0), points=(0, 0), server=A)
    assert float(s.importance(match_point)) > 3 * float(s.importance(quiet))
