from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.baselines import EloBaseline, LogisticBaseline, PointShareBaseline
from evaluation.pipeline import replay_events
from paris_forecast.markov import PARIS_FORMAT
from paris_forecast.model import inplay_probs
from paris_forecast.paris_2026 import decode_match, name_key

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/paris_2026/raw"


@pytest.fixture
def real_match():
    draw = json.loads((RAW / "official_draw.json").read_text(encoding="utf-8"))["matches"]
    # A complete first-round path, retained verbatim as numeric provider data.
    official = next(m for m in draw if m["match_id"] == "2026-paris-MS033")
    snapshot = json.loads((RAW / "2026-paris-MS033.json").read_text(encoding="utf-8"))
    return official, snapshot


def test_real_source_replays_and_orientation_is_first_server(real_match):
    official, snapshot = real_match
    meta, points = decode_match(official, snapshot, {})
    assert points.iloc[0].p1_serving
    assert len(points) == snapshot["momentum"]["total"]
    assert meta["orientation"] == "first_server"
    assert not meta["point_timestamps_available"]
    source_first = snapshot["momentum"]["games"][0]["server"]
    assert name_key(meta["p1"]) == name_key(snapshot["event"]["competitor"][source_first - 1]["name"])


@pytest.mark.parametrize("corruption", ["gap", "nonunit", "server", "boundary", "date", "winner", "totals", "sets", "after_end"])
def test_source_corruption_is_rejected(real_match, corruption):
    official, snapshot = deepcopy(real_match)
    if corruption == "gap":
        snapshot["momentum"]["line"][5]["at"] += 1
    elif corruption == "nonunit":
        snapshot["momentum"]["line"][5]["lead"] += 3
    elif corruption == "server":
        snapshot["momentum"]["games"][1]["server"] = 3 - snapshot["momentum"]["games"][1]["server"]
    elif corruption == "boundary":
        snapshot["momentum"]["games"][1]["from"] += 1
    elif corruption == "date":
        snapshot["event"]["startDate"] = "2025-11-02"
    elif corruption == "winner":
        for p in official["players"]:
            p["winner"] = not p["winner"]
    elif corruption == "totals":
        official["players"][0]["statistics"]["pointsWon"] += 1
    elif corruption == "sets":
        official["players"][0]["sets"][0]["games"] += 1
    else:
        snapshot["momentum"]["total"] += 1
    with pytest.raises(ValueError):
        decode_match(official, snapshot, {})


def tiny_points():
    rows = []
    for mid, date, winner, players in [
        ("a", "2024-01-01", 1, ("A", "B")), ("b", "2024-01-01", 2, ("A", "C")),
        ("c", "2024-01-02", 1, ("C", "B")), ("d", "2024-01-03", 2, ("A", "B"))]:
        for pt in range(8):
            rows.append({"match_id": mid, "date": pd.Timestamp(date), "round": "R32", "surface": "Hard",
                         "player1": players[0], "player2": players[1], "match_winner": winner,
                         "pt": pt, "set1": 0, "set2": 0, "games1": pt // 4, "games2": 0,
                         "pts1": pt % 4, "pts2": 0, "server": 1,
                         "point_winner": 1 if pt % 3 else 2})
    return pd.DataFrame(rows)


def test_elo_same_day_labels_do_not_affect_other_same_day_forecasts():
    points = tiny_points()
    original = EloBaseline().prematch(points)
    changed = points.copy()
    changed.loc[changed.match_id.eq("a"), "match_winner"] = 2
    altered = EloBaseline().prematch(changed)
    assert original["b"] == altered["b"] == 0.5


@pytest.mark.parametrize("cls", [EloBaseline, PointShareBaseline, LogisticBaseline])
def test_frozen_baselines_ignore_test_match_labels(cls):
    train = tiny_points()
    model = cls().fit(train)
    elo = model if isinstance(model, EloBaseline) else model.elo
    elo.update_on_predict = False
    test = train.assign(match_id=train.match_id + "_test", date=pd.Timestamp("2025-01-01"))
    before = model.predict(test)
    changed = test.copy()
    changed["match_winner"] = 3 - changed.match_winner
    after = model.predict(changed)
    np.testing.assert_allclose(before.p1_win, after.p1_win, rtol=0, atol=0)


def test_point_share_uses_only_earlier_outcomes():
    points = tiny_points()
    model = PointShareBaseline().fit(points)
    model.elo.update_on_predict = False
    test = points[points.match_id.eq("a")].copy()
    before = model.predict(test)
    test.loc[test.pt.ge(4), "point_winner"] = 3 - test.loc[test.pt.ge(4), "point_winner"]
    after = model.predict(test)
    np.testing.assert_allclose(before.p1_win.iloc[:5], after.p1_win.iloc[:5], rtol=0, atol=0)


def test_domain_current_and_future_outcomes_do_not_change_current_quote(real_match):
    _, points = decode_match(*real_match, {})
    prefix = points.head(12).copy()
    before = inplay_probs(0.64, 0.67, prefix, PARIS_FORMAT, 200)
    prefix.loc[prefix.index[5:], "p1_won"] = ~prefix.loc[prefix.index[5:], "p1_won"]
    after = inplay_probs(0.64, 0.67, prefix, PARIS_FORMAT, 200)
    np.testing.assert_allclose(before[:6], after[:6], rtol=0, atol=0)


def replay_inputs():
    pts = tiny_points()
    features = pts.drop(columns=["point_winner", "match_winner"])
    pred = pts[["match_id", "pt"]].assign(domain=0.6, constant=0.5, elo=0.55, point_share=0.58, logistic=0.61)
    outcomes = pts[["match_id", "pt", "point_winner"]]
    settlement = pts[["match_id", "match_winner"]].drop_duplicates()
    return features, pred, outcomes, settlement


def test_replay_exposes_outcomes_only_after_quote():
    args = replay_inputs()
    events = list(replay_events(*args))
    assert [e["type"] for e in events[:4]] == ["quote", "point_result", "quote", "point_result"]
    assert events[16]["type"] == "settlement"
    for e in events:
        if e["type"] == "quote":
            assert "point_winner" not in e and "match_winner" not in e
    assert len(events) == 2 * len(args[0]) + 4


def test_replay_refuses_labels_in_features():
    f, p, o, s = replay_inputs()
    with pytest.raises(ValueError, match="outcome labels"):
        list(replay_events(f.assign(match_winner=1), p, o, s))


def test_replay_refuses_missing_forecasts():
    f, p, o, s = replay_inputs()
    with pytest.raises(ValueError, match="keys differ"):
        list(replay_events(f, p.iloc[1:], o, s))


def test_replay_refuses_missing_outcomes():
    f, p, o, s = replay_inputs()
    with pytest.raises(ValueError, match="keys differ"):
        list(replay_events(f, p, o.iloc[1:], s))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.1])
def test_replay_refuses_invalid_probabilities(bad):
    f, p, o, s = replay_inputs()
    p.loc[0, "domain"] = bad
    with pytest.raises(ValueError, match="Invalid probabilities"):
        list(replay_events(f, p, o, s))


def test_replay_refuses_labels_in_forecast_panel():
    f, p, o, s = replay_inputs()
    with pytest.raises(ValueError, match="only keys"):
        list(replay_events(f, p.assign(match_winner=1), o, s))


def test_every_official_main_draw_match_has_a_coverage_decision():
    coverage = pd.read_csv(ROOT / "data/paris_2026/processed/coverage.csv")
    official = json.loads((RAW / "official_draw.json").read_text())["matches"]
    assert len(coverage) == 55
    assert not coverage.match_id.duplicated().any()
    assert set(coverage.match_id) == {m["match_id"] for m in official}
    assert coverage.loc[coverage.eligible, "n_points"].gt(0).all()
    m = pd.read_csv(ROOT / "data/paris_2026/processed/matches.csv")
    assert set(m.match_id) == set(coverage.loc[coverage.eligible, "match_id"])
    assert m.p1_wins.nunique() == 2  # never inherit the source's winner-first order
