import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE.parent / "M1"), str(HERE)]

from evaluation.metrics import settle  # noqa: E402
from paris_forecast.markov import MatchFormat, ScoreState, win_prob_at_state  # noqa: E402
from mm.scoring import next_state  # noqa: E402
from mm.simulator import MarketConfig, QuotePolicy, draw_flow, reference_path, simulate  # noqa: E402

BO3 = MatchFormat(3, "tb7")


# ------------------------------------------------------------------ scoring
def test_game_and_deuce():
    st = ScoreState(0, 0, 0, 0, 3, 3, True, False)
    assert next_state(st, True, BO3) == ScoreState(0, 0, 0, 0, 4, 3, True, False)
    adv = ScoreState(0, 0, 0, 0, 4, 3, True, False)
    assert next_state(adv, False, BO3) == ScoreState(0, 0, 0, 0, 3, 3, True, False)
    assert next_state(adv, True, BO3) == ScoreState(0, 0, 1, 0, 0, 0, False, False)


def test_tiebreak_entry_serve_order_and_exit():
    st = ScoreState(0, 0, 6, 5, 0, 3, True, False)        # B breaks to 6-6
    tb = next_state(st, False, BO3)
    assert tb == ScoreState(0, 0, 6, 6, 0, 0, False, True)
    # serve pattern in the tiebreak: B, A, A, B, B, ...
    s, servers = tb, []
    for _ in range(5):
        servers.append(s.A_serving)
        s = next_state(s, True, BO3) if s.points_A < 5 else next_state(s, False, BO3)
    assert servers == [False, True, True, False, False]
    end = next_state(ScoreState(0, 0, 6, 6, 6, 4, True, True), True, BO3)
    assert end == ScoreState(1, 0, 0, 0, 0, 0, True, False)   # B served first in TB -> A serves next set


def test_match_end_and_advantage_set():
    assert next_state(ScoreState(1, 0, 5, 3, 3, 0, True, False), True, BO3) is None
    adv = MatchFormat(5, "adv")
    st = ScoreState(2, 2, 6, 6, 3, 0, True, False)
    assert next_state(st, True, adv) == ScoreState(2, 2, 7, 6, 0, 0, False, False)


@pytest.mark.parametrize("fmt", [BO3, MatchFormat(5, "tb10"), MatchFormat(5, "adv")])
def test_transitions_are_consistent_with_markov_chain(fmt):
    rng = np.random.default_rng(0)
    pA, pB = 0.66, 0.61
    for _ in range(300):
        tb = rng.random() < 0.3
        sA, sB = rng.integers(0, fmt.sets_to_win, 2)
        if tb and not (fmt.rule_for_set(sA, sB) == "adv"):
            a, b = rng.integers(0, 9, 2)
            target = 10 if fmt.rule_for_set(sA, sB) == "tb10" else 7
            if max(a, b) >= target and abs(a - b) >= 2:      # finished tiebreak: not a state
                continue
            st = ScoreState(int(sA), int(sB), 6, 6, int(a), int(b), bool(rng.random() < .5), True)
        else:
            gA, gB = rng.integers(0, 6, 2)
            st = ScoreState(int(sA), int(sB), int(gA), int(gB), int(rng.integers(0, 4)),
                            int(rng.integers(0, 4)), bool(rng.random() < .5), False)
        q = pA if st.A_serving else 1 - pB
        vals = []
        for won in (True, False):
            nx = next_state(st, won, fmt)
            vals.append(float(won) if nx is None else win_prob_at_state(pA, pB, nx, fmt))
        assert win_prob_at_state(pA, pB, st, fmt) == pytest.approx(q * vals[0] + (1 - q) * vals[1], abs=1e-9)


# ---------------------------------------------------------------- simulator
def _toy(n_matches=30, n_pts=60, seed=0):
    rng = np.random.default_rng(seed)
    rows, preds = [], []
    for m in range(n_matches):
        winner = 1 if rng.random() < 0.5 else 2
        path = np.clip(0.5 + np.cumsum(rng.normal(0, 0.03, n_pts)) * (1 if winner == 1 else -1), .02, .98)
        for t in range(n_pts):
            rows.append((f"m{m:03d}", t, winner, pd.Timestamp("2025-01-01") + pd.Timedelta(days=m)))
            preds.append((f"m{m:03d}", t, path[t]))
    pts = pd.DataFrame(rows, columns=["match_id", "pt", "match_winner", "date"])
    return pts, pd.DataFrame(preds, columns=["match_id", "pt", "p1_win"])


def test_no_flow_no_trades():
    pts, preds = _toy()
    mk = MarketConfig(noise_rate=0, informed_rate=0, latency_prob=0)
    tr, qt = simulate(preds, pts, draw_flow(pts, mk, 0), mk)
    assert tr.empty and len(qt) == len(pts)


def test_informed_only_loses_and_noise_only_earns_spread():
    pts, preds = _toy()
    inf = MarketConfig(noise_rate=0, informed_rate=0.5, latency_prob=0)
    tr, _ = simulate(preds, pts, draw_flow(pts, inf, 1), inf)
    assert settle(tr, pts)["pnl"].sum() < 0
    lat = MarketConfig(noise_rate=0, informed_rate=0, latency_prob=1.0)
    tr, _ = simulate(preds, pts, draw_flow(pts, lat, 1), lat, QuotePolicy(gamma=0.0, jump_mult=0.0))
    mo = np.where(tr["side"] == "buy", 1, -1) * tr["qty"] * (tr["fair_next"] - tr["price"])
    assert len(tr) > 0 and (mo < 0).all()       # courtsiders only take stale quotes


def test_quotes_valid_inventory_bounded_and_deterministic():
    pts, preds = _toy()
    mk = MarketConfig(noise_rate=5, informed_rate=0.3)
    pol = QuotePolicy(max_inventory=20, quote_size=8)
    flow = draw_flow(pts, mk, 7)
    tr, qt = simulate(preds, pts, flow, mk, pol)
    q = qt.dropna(subset=["bid", "ask"])
    assert (q["bid"] < q["ask"]).all() and (q["bid"] >= 0.01 - 1e-12).all() and (q["ask"] <= 0.99 + 1e-12).all()
    inv = (np.where(tr["side"] == "buy", 1, -1) * tr["qty"]).groupby(tr["match_id"]).cumsum()
    assert inv.abs().max() <= pol.max_inventory + 1e-9
    tr2, _ = simulate(preds, pts, flow, mk, pol)
    pd.testing.assert_frame_equal(tr, tr2)


def test_wider_spread_fewer_noise_fills():
    pts, preds = _toy()
    mk = MarketConfig(informed_rate=0, latency_prob=0)
    flow = draw_flow(pts, mk, 3)
    narrow, _ = simulate(preds, pts, flow, mk, QuotePolicy(base_half_spread=0.01, jump_mult=0))
    wide, _ = simulate(preds, pts, flow, mk, replace(QuotePolicy(), base_half_spread=0.05, jump_mult=0))
    assert wide["qty"].sum() < narrow["qty"].sum()


def test_static_model_is_picked_off_against_common_reference():
    pts, live = _toy()
    static = live.copy()
    static["p1_win"] = static.groupby("match_id")["p1_win"].transform("first")
    mk = MarketConfig(noise_rate=0, informed_rate=0, latency_prob=1.0)
    pol = QuotePolicy(gamma=0.0, jump_mult=0.0)
    own, _ = simulate(static, pts, draw_flow(pts, mk, 2), mk, pol)
    assert (own["pt"].to_numpy() == 59).all()          # only the match-ending point
    ref = live.rename(columns={"p1_win": "ref"})
    tr, _ = simulate(static, pts, draw_flow(pts, mk, 2, reference=ref), mk, pol)
    assert (tr["pt"] < 59).sum() > 0
    # every courtsider fill is at a price the reference has already moved through
    x = tr.drop(columns="ref_next").merge(reference_path(pts, ref), on=["match_id", "pt"])
    assert np.allclose(x["ref_next"], tr["ref_next"])   # trades record the reference correctly
    mo = np.where(x["side"] == "buy", 1, -1) * (x["ref_next"] - x["price"])
    assert (mo < -0.01 + 1e-9).all()


# ---------------------------------------------------------------- cleaned data
PROCESSED = HERE.parent / "data" / "processed"


@pytest.mark.skipif(not (PROCESSED / "quality_report.json").exists(),
                    reason="cleaned data not present")
def test_pipeline_uses_only_eligible_contiguous_matches():
    import pipeline
    matches, pts, _ = pipeline.load(PROCESSED)
    eligible = set(matches.loc[matches["evaluation_eligible"], "match_id"])
    assert set(pts["match_id"]) <= eligible
    assert not pts.duplicated(["match_id", "pt"]).any()
    g = pts.sort_values(["match_id", "pt"]).groupby("match_id")["pt"]
    assert (g.min() == 0).all() and (g.max() + 1 == g.size()).all()
    assert pipeline.data_fingerprint(PROCESSED)["source"] == "processed"

    # next_state(score, point winner) must equal the next recorded score on real matches
    test = pts[pipeline.eval_mask(pts, "2025-01-01")].sort_values(["match_id", "pt"])
    test = test.assign(in_tb=pipeline.in_tiebreak(test))
    for _, m in list(test.groupby("match_id"))[:25]:
        fmt = MatchFormat(int(m["best_of"].iloc[0]), m["final_set_rule"].iloc[0])
        rows = list(m.itertuples(index=False))
        for r, nxt in zip(rows, rows[1:]):
            assert next_state(pipeline._state(r), r.point_winner == 1, fmt) == pipeline._state(nxt)
        assert next_state(pipeline._state(rows[-1]), rows[-1].point_winner == 1, fmt) is None


BUNDLE = HERE / "results" / "paris"


@pytest.mark.skipif(not (BUNDLE / "predictions_domain.csv.gz").exists(), reason="Paris predictions not present")
def test_load_bundle_aligns_predictions():
    sys.path.insert(0, str(HERE / "scripts"))
    from run_milestone2 import load_bundle
    points, models = load_bundle(BUNDLE)
    assert set(models) == {"constant", "elo", "point_share", "logistic", "domain", "domain_prematch_held"}
    for m in models.values():
        assert m[["match_id", "pt"]].equals(points[["match_id", "pt"]])
        assert m["p1_win"].between(0, 1).all()
    held, dom = models["domain_prematch_held"], models["domain"]
    first = dom.groupby("match_id")["p1_win"].transform("first")
    assert np.allclose(held["p1_win"], first)
    assert points[["tournament", "indoor", "round", "date", "match_winner"]].notna().all().all()
