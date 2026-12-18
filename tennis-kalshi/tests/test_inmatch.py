import numpy as np
import pytest

from tennis_kalshi.tennis.inmatch import InMatchForecaster, estimate_prior_strength
from tennis_kalshi.tennis.markov import MarkovSolver, PointContext
from tennis_kalshi.tennis.scoring import A, B, Score, WTA_REGULAR, WTA_SLAM


def test_grid_prior_average_matches_monte_carlo():
    """The grid quadrature of E_prior[win(pA, pB)] agrees with averaging exact solves over prior draws."""
    muA, muB, n0 = 0.60, 0.55, 80
    f = InMatchForecaster(muA, muB, n0A=n0)
    rng = np.random.default_rng(0)
    pa = rng.beta(muA * n0, (1 - muA) * n0, 200_000)
    pb = rng.beta(muB * n0, (1 - muB) * n0, 200_000)
    mc = MarkovSolver(pa, pb).win_prob(Score()).mean()
    assert f.win_prob(Score()) == pytest.approx(mc, abs=0.004)


def test_strong_prior_tends_to_plug_in():
    plug = float(MarkovSolver(0.62, 0.56).win_prob(Score()))
    loose = InMatchForecaster(0.62, 0.56, n0A=40).win_prob(Score())
    tight = InMatchForecaster(0.62, 0.56, n0A=20000).win_prob(Score())
    assert tight == pytest.approx(plug, abs=0.003)
    assert 0.5 < loose < plug  # uncertainty about the rates pulls the forecast toward 1/2


def test_point_evidence_matches_conjugate_posterior():
    f = InMatchForecaster(0.58, 0.55, n0A=60)
    lw = f.log_prior + f.point_loglik(wonA=40, nA=55, wonB=20, nB=50)
    w = np.exp(lw - lw.max())
    w /= w.sum()
    exact = f.posterior_means(wonA=40, nA=55, wonB=20, nB=50)
    assert (w * f.PA).sum() == pytest.approx(exact[0], abs=0.003)
    assert (w * f.PB).sum() == pytest.approx(exact[1], abs=0.003)


def test_evidence_moves_forecast_the_right_way():
    f = InMatchForecaster(0.58, 0.58, n0A=60)
    s = Score(sets=(0, 0), games=(2, 2), points=(0, 0), server=A)
    base = f.win_prob(s, 12, 20, 12, 20)
    assert f.win_prob(s, 17, 20, 12, 20) > base          # A has been serving better
    assert f.win_prob(s, 12, 20, 17, 20) < base          # B has been serving better


def test_set_break_uses_the_margin_of_the_set():
    f = InMatchForecaster(0.57, 0.57, n0A=60)
    after_6_0 = f.win_prob_at_set_break([(6, 0)])
    after_7_6 = f.win_prob_at_set_break([(7, 6)])
    plug_1_0 = float(MarkovSolver(0.57, 0.57).win_prob(Score(sets=(1, 0))))
    assert after_6_0 > after_7_6
    assert after_6_0 > plug_1_0 > 0.5
    lose_first = f.win_prob_at_set_break([(4, 6)])
    assert lose_first < 0.5


def test_set_break_first_server_mixture_is_between_hypotheses():
    f = InMatchForecaster(0.6, 0.55, n0A=60, fmt=WTA_SLAM)
    sa = f.win_prob_at_set_break([(6, 4), (3, 6)], first_server=A)
    sb = f.win_prob_at_set_break([(6, 4), (3, 6)], first_server=B)
    mix = f.win_prob_at_set_break([(6, 4), (3, 6)])
    assert min(sa, sb) - 1e-9 <= mix <= max(sa, sb) + 1e-9


def test_impossible_set_score_raises():
    f = InMatchForecaster(0.6, 0.55, n0A=60)
    with pytest.raises(ValueError):
        f.set_scores_loglik([(6, 5)], A)


def test_pressure_function_is_used():
    def bp_boost(ctx: PointContext):
        return 0.5 if (ctx.kind == "break_point" and ctx.server == A) else 0.0
    plain = InMatchForecaster(0.56, 0.56, n0A=60).win_prob(Score())
    boosted = InMatchForecaster(0.56, 0.56, n0A=60, pressure=bp_boost).win_prob(Score())
    assert boosted > plain + 0.01


@pytest.mark.parametrize("n0", [30, 120])
def test_prior_strength_recovers_truth(n0):
    rng = np.random.default_rng(1)
    mu = rng.uniform(0.5, 0.68, 20000)
    p = rng.beta(mu * n0, (1 - mu) * n0)
    played = rng.integers(40, 110, mu.size)
    won = rng.binomial(played, p)
    est = estimate_prior_strength(won, played, mu)
    assert est == pytest.approx(n0, rel=0.2)


@pytest.mark.parametrize("rho", [0.0, -0.75])
def test_logitnormal_prior_matches_monte_carlo(rho):
    muA, muB, n0 = 0.60, 0.55, 70
    f = InMatchForecaster(muA, muB, n0A=n0, prior="logitnormal", rho=rho)
    rng = np.random.default_rng(2)
    m = np.log(np.array([muA, muB]) / (1 - np.array([muA, muB])))
    s = np.sqrt(1 / ((n0 + 1) * np.array([muA * (1 - muA), muB * (1 - muB)])))
    cov = np.array([[s[0] ** 2, rho * s[0] * s[1]], [rho * s[0] * s[1], s[1] ** 2]])
    z = rng.multivariate_normal(m, cov, 200_000)
    p = 1 / (1 + np.exp(-z))
    mc = MarkovSolver(p[:, 0], p[:, 1]).win_prob(Score()).mean()
    assert f.win_prob(Score()) == pytest.approx(mc, abs=0.004)


def test_negative_correlation_spreads_the_forecast_and_links_updates():
    ind = InMatchForecaster(0.62, 0.56, n0A=70, prior="logitnormal", rho=0.0)
    neg = InMatchForecaster(0.62, 0.56, n0A=70, prior="logitnormal", rho=-0.75)
    # more uncertainty about who is better on the day -> pre-match forecast nearer 1/2
    assert 0.5 < neg.win_prob(Score()) < ind.win_prob(Score())
    # A serving well also lowers the posterior for B's serve when rho < 0
    _, pb_ind = ind.posterior_means(wonA=30, nA=36, wonB=0, nB=0)
    _, pb_neg = neg.posterior_means(wonA=30, nA=36, wonB=0, nB=0)
    assert pb_ind == pytest.approx(0.56, abs=0.005)
    assert pb_neg < 0.55
