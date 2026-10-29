"""Contract, adversarial data, score replay, and consumer integration tests."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.baselines import BASELINES
from evaluation.schema import check_predictions, from_paris_tables
from paris_forecast.data import load_all
from paris_forecast.markov import MatchFormat
from paris_forecast.mcp_pipeline import (BASIC_COUNTS, OVERVIEW_COUNTS, build_dataset,
                                         save_dataset)
from paris_forecast.model import ParisForecaster, inplay_probs
from paris_forecast.score_validation import advance


def fixture_frames(day="20240101", winner=1):
    """A hand-constructed 6-0 6-0 match, independent of the production replay."""
    mid = f"{day}-M-Paris_Masters-F-Alpha_Player-Beta_Player"
    m = pd.DataFrame([{"match_id": mid, "Player 1": " Alpha_Player ", "Player 2": "Beta Player",
                       "Date": day, "Tournament": "Paris_Masters", "Round": "F", "Surface": "hard",
                       "Best of": "3", "Final TB?": "1"}])
    points = []
    for st in range(2):
        for game in range(6):
            server = 1 if game % 2 == 0 else 2
            for k, label in enumerate(["0", "15", "30", "40"]):
                score = f"{label}-0" if server == winner else f"0-{label}"
                points.append({"match_id": mid, "Pt": len(points) + 1,
                               "Set1": st if winner == 1 else 0, "Set2": st if winner == 2 else 0,
                               "Gm1": game if winner == 1 else 0, "Gm2": game if winner == 2 else 0,
                               "Pts": score, "Svr": server, "PtWinner": winner, "TbSet": "True",
                               "1st": "4*" if server == winner else "4f1n@"})
    ov, sb = [], []
    for player, number in [("Alpha Player", 1), ("Beta Player", 2)]:
        won = 24 if number == winner else 0
        ov.append({**dict.fromkeys(OVERVIEW_COUNTS, 0), "match_id": mid, "player": player, "set": "Total",
                   "serve_pts": 24, "first_in": 24, "first_won": won,
                   "return_pts": 24, "return_pts_won": won})
        sb.append({**dict.fromkeys(BASIC_COUNTS, 0), "match_id": mid, "player": player, "row": "Total",
                   "pts": 24, "pts_won": won, "wide": 24})
    return m, pd.DataFrame(points), pd.DataFrame(ov), pd.DataFrame(sb)


def write_raw(root, frames):
    root.mkdir(exist_ok=True)
    names = ["charting-m-matches.csv", "charting-m-points-fixture.csv",
             "charting-m-stats-Overview.csv", "charting-m-stats-ServeBasics.csv"]
    for name, df in zip(names, frames):
        df.to_csv(root / name, index=False)
    return root


def test_contract_order_orientation_duplicates_and_totals(tmp_path):
    m, p, ov, sb = fixture_frames()
    p = pd.concat([p, p.iloc[[3]]]).sample(frac=1, random_state=42)
    m = pd.concat([m, m])
    # Real files have set and serve-specific rows alongside Total.
    ov = pd.concat([ov, ov.assign(set="1")])
    sb = pd.concat([sb, sb.assign(row="1")])
    data = build_dataset(write_raw(tmp_path, (m, p, ov, sb)))
    assert len(data.matches) == 1 and len(data.points) == 48
    assert data.matches.p1.iloc[0] == "Alpha Player"
    assert data.matches.p1_wins.iloc[0] == 1
    assert data.points.pt.tolist() == list(range(1, 49))
    assert data.points.iloc[5].pts1 == 1  # returner won the previous point
    assert not data.points.iloc[5].p1_serving
    assert data.serve.n.sum() == 48 and len(data.serve) == 2
    assert data.match_totals.serve_pts.sum() == 48
    assert set(data.serve.source) == {"points"}
    evaluation = from_paris_tables(data.matches, data.points)
    assert evaluation.pt.tolist() == list(range(48))
    assert evaluation.iloc[0][["set1", "set2", "games1", "games2", "pts1", "pts2"]].eq(0).all()
    assert {"exact_duplicate", "Overview_subtotals_not_used"}.issubset(set(data.audit.reason))


@pytest.mark.parametrize("mutation", ["gap", "conflict", "server", "winner", "score", "noninteger"])
def test_bad_point_quarantines_entire_history_but_valid_totals_survive(tmp_path, mutation):
    m, p, ov, sb = fixture_frames()
    if mutation == "gap":
        p = p.drop(index=20)
    elif mutation == "conflict":
        p = pd.concat([p, p.iloc[[20]].assign(PtWinner=2)])
    elif mutation == "server":
        p.loc[20, "Svr"] = 3
    elif mutation == "winner":
        p.loc[20, "PtWinner"] = 0
    elif mutation == "score":
        p.loc[20, "Pts"] = "15-15"
    else:
        p = p.astype({"Pt": str})
        p.loc[20, "Pt"] = "21.5"
    data = build_dataset(write_raw(tmp_path, (m, p, ov, sb)))
    assert data.points.empty
    assert data.matches.p1_wins.isna().all()
    assert from_paris_tables(data.matches, data.points).empty
    assert len(data.serve) == 2 and set(data.serve.source) == {"aggregates"}
    assert data.serve.n.sum() == 48


def test_partial_history_is_not_given_a_winner(tmp_path):
    m, p, ov, sb = fixture_frames()
    data = build_dataset(write_raw(tmp_path, (m, p.iloc[:44], ov, sb)))
    assert len(data.points) == 44
    assert data.matches.point_status.iloc[0] == "partial"
    assert data.matches.p1_wins.isna().all()
    assert set(data.serve.source) == {"aggregates"}


def test_adapter_does_not_renumber_a_gap_into_a_complete_match(tmp_path):
    data = build_dataset(write_raw(tmp_path, fixture_frames()))
    with pytest.raises(ValueError, match="complete 1-based"):
        from_paris_tables(data.matches, data.points.drop(index=20))


def test_complete_pbp_aggregate_conflict_is_not_silently_resolved(tmp_path):
    m, p, ov, sb = fixture_frames()
    ov.loc[0, "first_won"] -= 1
    ov.loc[1, "return_pts_won"] += 1
    sb.loc[0, "pts_won"] -= 1
    data = build_dataset(write_raw(tmp_path, (m, p, ov, sb)))
    assert data.points.empty and data.serve.empty and data.match_totals.empty
    assert data.matches.point_status.iloc[0] == "invalid_totals_conflict"
    assert data.matches.p1_wins.isna().all()


def test_aggregate_sources_disagree_keeps_only_validated_point_counts(tmp_path):
    m, p, ov, sb = fixture_frames()
    sb.loc[0, "pts_won"] -= 1
    data = build_dataset(write_raw(tmp_path, (m, p, ov, sb)))
    assert data.match_totals.empty
    assert set(data.serve.source) == {"points"}
    assert "overview_servebasics_disagree" in set(data.audit.reason)


@pytest.mark.parametrize("code,kind", [("S", "outcome_only"), ("Q", "penalty")])
def test_unobserved_and_penalty_points_have_different_aggregate_denominators(tmp_path, code, kind):
    m, p, ov, sb = fixture_frames()
    p.loc[0, "1st"] = code
    for c in ["serve_pts", "first_in", "first_won"]:
        ov.loc[0, c] -= 1
    ov.loc[1, "return_pts"] -= 1
    for c in ["pts", "pts_won", "wide"]:
        sb.loc[0, c] -= 1
    data = build_dataset(write_raw(tmp_path, (m, p, ov, sb)))
    assert len(data.points) == 48 and data.points.iloc[0].point_kind == kind
    assert data.matches.p1_wins.iloc[0] == 1
    assert not data.matches.evaluation_eligible.iloc[0]
    assert from_paris_tables(data.matches, data.points).empty
    assert data.serve.n.sum() == 47
    assert data.match_totals.serve_pts.sum() == 47
    assert "point_and_aggregate_totals_disagree" not in set(data.audit.reason)


@pytest.mark.parametrize("field,value", [("Final TB?", "T"), ("Final TB?", ""),
                                         ("Date", "20240102"), ("Best of", "1"),
                                         ("Player 1", ""), ("Surface", "Carpet")])
def test_unsupported_metadata_is_audited_not_guessed(tmp_path, field, value):
    frames = fixture_frames()
    frames[0].loc[0, field] = value
    data = build_dataset(write_raw(tmp_path, frames))
    assert data.matches.empty and data.points.empty and data.serve.empty
    assert not data.audit.empty


def test_missing_point_file_and_schema_fail_loudly(tmp_path):
    write_raw(tmp_path, fixture_frames())
    path = tmp_path / "charting-m-points-fixture.csv"
    p = pd.read_csv(path).drop(columns="PtWinner")
    p.to_csv(path, index=False)
    with pytest.raises(ValueError, match="PtWinner"):
        build_dataset(tmp_path)
    path.unlink()
    with pytest.raises(FileNotFoundError, match="points"):
        build_dataset(tmp_path)


def test_aggregate_only_and_point_only_extracts(tmp_path):
    m, p, ov, sb = fixture_frames()
    write_raw(tmp_path, (m, p.iloc[:0], ov, sb))
    data = build_dataset(tmp_path)
    assert data.matches.point_status.iloc[0] == "missing"
    assert data.matches.p1_wins.isna().all()
    assert set(data.serve.source) == {"aggregates"}
    write_raw(tmp_path, (m, p, ov, sb))
    (tmp_path / "charting-m-stats-Overview.csv").unlink()
    (tmp_path / "charting-m-stats-ServeBasics.csv").unlink()
    data = build_dataset(tmp_path)
    assert data.matches.p1_wins.iloc[0] == 1
    assert set(data.serve.source) == {"points"}
    assert "missing_optional_source" in set(data.audit.reason)


def test_score_replay_edge_cases():
    # Deuce, cancelled advantage, and game-winning advantage.
    assert advance((0, 0, 0, 0, 3, 3, True, False), True, 3, "tb7")[0][4:6] == (4, 3)
    assert advance((0, 0, 0, 0, 4, 3, True, False), False, 3, "tb7")[0][4:6] == (3, 3)
    assert advance((0, 0, 0, 0, 4, 3, True, False), True, 3, "tb7")[0] == (0, 0, 1, 0, 0, 0, False, False)
    # A, BB, AA tiebreak serving order; first server receives in next set.
    assert advance((0, 0, 6, 6, 0, 0, True, True), True, 3, "tb7")[0][6] is False
    assert advance((0, 0, 6, 6, 1, 0, False, True), True, 3, "tb7")[0][6] is False
    assert advance((0, 0, 6, 6, 2, 0, False, True), True, 3, "tb7")[0][6] is True
    assert advance((0, 0, 6, 6, 6, 0, False, True), True, 3, "tb7")[0] == (1, 0, 0, 0, 0, 0, False, False)
    # Seven points do not finish a ten-point final-set tiebreak.
    assert advance((2, 2, 6, 6, 6, 0, False, True), True, 5, "tb10")[1] is None
    assert advance((2, 2, 6, 6, 9, 8, False, True), True, 5, "tb10")[1] == 1
    # Advantage final set continues through 6-6 and ends at 8-6.
    assert advance((2, 2, 5, 6, 3, 0, True, False), True, 5, "adv")[0][-1] is False
    assert advance((2, 2, 7, 6, 3, 0, True, False), True, 5, "adv")[1] == 1


def test_processed_roundtrip_and_all_consumers(tmp_path):
    fixtures = [fixture_frames("20240101", 1), fixture_frames("20240102", 2),
                fixture_frames("20250101", 1), fixture_frames("20250102", 2)]
    frames = tuple(pd.concat([f[i] for f in fixtures]) for i in range(4))
    raw = write_raw(tmp_path / "raw", frames)
    data = build_dataset(raw)
    out = tmp_path / "processed"
    save_dataset(data, out)
    with pytest.raises(FileExistsError):
        save_dataset(data, out)
    matches, points, serve = load_all(out)
    pd.testing.assert_frame_equal(matches, data.matches)
    pd.testing.assert_frame_equal(points, data.points)
    pd.testing.assert_frame_equal(serve, data.serve)
    pts = from_paris_tables(matches, points)
    train, test = pts[pts.date < "2025-01-01"], pts[pts.date >= "2025-01-01"]
    for cls in BASELINES.values():
        # Perfectly separated toy matches can saturate Lucy's unregularized
        # point-share sigmoid. Its finite 0/1 predictions still obey the contract.
        with np.errstate(over="ignore"):
            check_predictions(cls().fit(train).predict(test), test)
    f = ParisForecaster().fit(serve, asof="2025-01-01")
    g = points[points.match_id == fixtures[2][0].match_id.iloc[0]]
    predictions = f.inplay_path("Alpha Player", "Beta Player", g)
    assert np.isfinite(predictions).all()
    assert ((predictions >= 0) & (predictions <= 1)).all()
    # The current point's outcome cannot change its PRE-point price.
    changed = g.copy()
    changed.loc[changed.index[0], "p1_won"] = False
    original = inplay_probs(.65, .62, g, MatchFormat(), 200)
    altered = inplay_probs(.65, .62, changed, MatchFormat(), 200)
    assert original[0] == altered[0]
    assert original[1] != altered[1]
