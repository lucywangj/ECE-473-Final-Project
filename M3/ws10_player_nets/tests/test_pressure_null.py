"""The selection null: chance alone makes a dominant player look clutch; de-biasing removes it."""
import numpy as np
import pandas as pd

from tennis_kalshi.models.pressure import FEATURES, fit_pressure
from tennis_kalshi.models.pressure_null import fit_pressure_debiased, selection_null, simulate_match
from tennis_kalshi.tennis.scoring import A, WTA_REGULAR

DS = FEATURES.index("deciding_set")


def _frame(n_matches: int, shift: np.ndarray | None, seed: int, n_tour: int = 600) -> pd.DataFrame:
    """Charted-points-shaped frame: player 'a' (p=0.63 on serve) against 'b' (0.53), plus tour
    matches between 'c' and 'd' (0.57 each, no effects) that pin down the tour-wide coefficients."""
    rng = np.random.default_rng(seed)
    recs = []
    for m in range(n_matches + n_tour):
        first = m % 2
        target = m < n_matches
        p1, p2 = ("a", "b") if target else ("c", "d")
        pa, pb = (0.63, 0.53) if target else (0.57, 0.57)
        srv, x, won = simulate_match(pa, pb, WTA_REGULAR, first, rng, shift_a=shift if target else None)
        x = np.asarray(x)
        for k in range(len(srv)):
            f = dict(zip(FEATURES, x[k]))
            kind = next((n for n in ("game_point", "break_point", "deuce", "tiebreak") if f[n]), "normal")
            recs.append({"match_id": f"m{m}", "pt": k, "server": srv[k], "server_won": won[k], "kind": kind,
                         "set_point_server": bool(f["set_point_server"]), "set_point_receiver": bool(f["set_point_receiver"]),
                         "serving_for_set": bool(f["serving_for_set"]), "serving_to_stay": bool(f["serving_to_stay"]),
                         "deciding_set": bool(f["deciding_set"]),
                         "server_sets_diff": -1 if f["after_losing_set"] else (1 if f["after_winning_set"] else 0),
                         "server_key": p1 if srv[k] == A else p2, "returner_key": p2 if srv[k] == A else p1,
                         "p1_key": p1, "p2_key": p2, "final_tb": "1", "date": pd.Timestamp("2020-01-01", tz="UTC")})
    return pd.DataFrame(recs)


def test_chance_alone_looks_clutch_and_debiasing_removes_it():
    pts = _frame(300, None, seed=1)
    before = pd.Timestamp("2021-01-01", tz="UTC")
    raw = fit_pressure(pts, "a", before=before)
    null = selection_null(pts, "a", before, n_tour=900, reps_tour=2, reps_target=8, seed=5)
    assert null.delta.iloc[DS] > 0.02                  # the dominant player "wins her deciding sets"
    db = fit_pressure_debiased(pts, "a", null, before=before)
    assert raw.delta.iloc[DS] > db.delta.iloc[DS]
    assert abs(db.delta.iloc[DS]) < 0.08


def test_a_real_effect_survives_debiasing():
    shift = np.zeros(len(FEATURES))
    shift[DS] = 0.4
    pts = _frame(300, shift, seed=2)
    before = pd.Timestamp("2021-01-01", tz="UTC")
    null = selection_null(pts, "a", before, n_tour=900, reps_tour=2, reps_target=8, seed=6)
    db = fit_pressure_debiased(pts, "a", null, before=before)
    assert 0.2 < db.delta.iloc[DS] < 0.6
