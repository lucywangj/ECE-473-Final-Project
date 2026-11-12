import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate import forecasters, generate  # noqa: E402


@pytest.fixture(scope="module")
def pts():
    return generate(150, seed=3)


def test_matches_end_correctly(pts):
    last = pts.groupby("match_id").tail(1)
    # the match-ending point is won by the match winner, at a state where they lead or can close
    assert (last["point_winner"] == last["match_winner"]).all()
    lead = np.where(last["match_winner"] == 1, last["set1"], last["set2"])
    assert (lead == 1).all()                     # best of 3: winner had 1 set before the last point
    assert (pts.groupby("match_id")["pt"].apply(lambda s: (np.diff(s) == 1).all())).all()


def test_true_price_is_a_probability_and_calibrated(pts):
    assert pts["p_true"].between(0, 1).all()
    y = (pts.drop_duplicates("match_id")["match_winner"] == 1).mean()
    p0 = pts.drop_duplicates("match_id")["p_true"].mean()
    assert abs(y - p0) < 0.12                    # 150 matches: loose sanity bound
    q = np.where(pts["server"] == 1, pts["pA"], 1 - pts["pB"])
    assert abs((pts["point_winner"] == 1).mean() - q.mean()) < 0.01


def test_forecasters_ordering_by_construction(pts):
    F = forecasters(pts, sigmas=(0.01, 0.02, 0.05))
    err = {k: np.abs(f["p1_win"].to_numpy() - pts["p_true"].to_numpy()).mean() for k, f in F.items()}
    assert err["truth"] == 0
    assert err["serve_noise_0.01"] < err["serve_noise_0.05"]
    assert err["lag1"] < err["lag2"]
    assert err["prematch_held"] < err["constant"]
