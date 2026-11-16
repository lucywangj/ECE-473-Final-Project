"""TennisMyLife supplement: schema conversion, dating, names, MCP overlap."""
import pandas as pd

from paris_forecast.tml import build_supplement, drop_mcp_overlap, name_key

HEADER = ("tourney_id,tourney_name,surface,draw_size,tourney_level,indoor,tourney_date,match_num,"
          "winner_name,loser_name,score,best_of,round,w_df,w_svpt,w_1stIn,w_1stWon,w_2ndWon,"
          "l_df,l_svpt,l_1stIn,l_1stWon,l_2ndWon")


def write_year(tmp_path, rows, name="2026.csv"):
    (tmp_path / name).write_text(HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")


def test_match_becomes_two_serve_rows_with_safe_date(tmp_path):
    write_year(tmp_path, [
        "2026-352,Paris Masters,Hard,56,M,I,20261102,1,Carlos Alcaraz,Alex de Minaur,6-4 6-4,3,R32,"
        "1,78,50,40,13,2,60,40,25,8",
        "2026-352,Paris Masters,Hard,56,M,I,20261108,2,Carlos Alcaraz,Ben Shelton,W/O,3,F,"
        ",,,,,,,,,",
    ])
    serve, results, audit = build_supplement(tmp_path, [2026], ["tour"], canonical_names={"Alex De Minaur"})
    assert audit["missing_serve_stats"] == 1 and len(serve) == 2
    w = serve.set_index("server").loc["Carlos Alcaraz"]
    assert (w.n, w.won, w.returner) == (78, 53, "Alex De Minaur")   # MCP spelling
    assert serve.loc[serve.server.eq("Alex De Minaur"), "won"].item() == 33
    # dated after the last possible match day of the event, never before it
    assert serve.date.min() >= pd.Timestamp("2026-11-08")
    assert serve.indoor.all() and serve.tour_level.all()
    # the walkover has no serve stats and no played outcome: excluded from both tables
    assert list(results.player1) == ["Carlos Alcaraz"] and list(results.player2) == ["Alex De Minaur"]


def test_inconsistent_counts_rejected(tmp_path):
    write_year(tmp_path, ["1,X,Clay,32,250,O,20260105,1,A B,C D,6-0 6-0,3,F,0,40,30,35,5,0,40,30,10,5"])
    serve, results, audit = build_supplement(tmp_path, [2026], ["tour"])
    assert serve.empty and audit["inconsistent_serve_counts_w"] == 1


def test_name_key_reconciles_mcp_spellings():
    assert name_key("Felix Auger-Aliassime") == name_key("Felix Auger Aliassime")
    assert name_key("Christopher O'Connell") == name_key("Christopher Oconnell")
    assert name_key("J.J. Wolf") == name_key("J J Wolf")


def test_mcp_rows_take_precedence():
    sup = pd.DataFrame({"match_id": ["T1", "T1", "T2", "T2"],
                        "server": ["A", "B", "A", "C"], "returner": ["B", "A", "C", "A"],
                        "tourney_start": pd.to_datetime(["2025-03-03"] * 4)})
    mcp = pd.DataFrame({"server": ["B"], "returner": ["A"], "date": pd.to_datetime(["2025-03-08"])})
    assert set(drop_mcp_overlap(sup, mcp).match_id) == {"T2"}
    # match tables (player1/player2) use the same rule
    res = sup.drop_duplicates("match_id").rename(columns={"server": "player1", "returner": "player2"})
    games = pd.DataFrame({"player1": ["A"], "player2": ["B"], "date": pd.to_datetime(["2025-03-08"])})
    assert set(drop_mcp_overlap(res, games).match_id) == {"T2"}


def test_result_history_reaches_every_elo_baseline():
    from evaluation.baselines import EloBaseline, LogisticBaseline, PointShareBaseline
    from evaluation.schema import KEY
    pts = pd.DataFrame({"match_id": ["M1"] * 2, "pt": [0, 1], "set1": 0, "set2": 0, "games1": 0,
                        "games2": 0, "pts1": [0, 1], "pts2": 0, "server": 1, "point_winner": [1, 2],
                        "date": pd.Timestamp("2025-03-01"), "surface": "Hard", "round": "F",
                        "player1": "A", "player2": "B", "match_winner": 2})
    hist = pd.DataFrame({"match_id": [f"T{i}" for i in range(20)], "date": pd.Timestamp("2025-01-10"),
                         "surface": "Hard", "round": "R32", "player1": "B", "player2": "C",
                         "match_winner": 1})
    plain, extra = EloBaseline().fit(pts), EloBaseline().fit(pts, history=hist)
    assert extra.ratings["B"] > plain.ratings["B"]   # B's 20 wins over C were counted
    for cls in (PointShareBaseline, LogisticBaseline):
        a, b = cls().fit(pts), cls().fit(pts, history=hist)
        assert b.elo.ratings != a.elo.ratings
        assert b.predict(pts)[KEY].equals(pts[KEY])


def test_daily_refit_never_trains_on_test_day_or_later(tmp_path):
    from pathlib import Path
    from evaluation.pipeline import load_config, run_backtest
    from paris_forecast.data import load_all
    root = Path(__file__).resolve().parents[2]
    history = load_all(root / "data/processed")
    run_backtest(history, None, tmp_path, load_config(root / "M1/results/chosen_config.json"),
                 start="2025-03-05", end="2025-03-08", refit="daily")
    folds = pd.read_csv(tmp_path / "folds.csv", parse_dates=["asof_exclusive", "max_train_date", "min_test_date"])
    assert len(folds) > 1 and folds.fold.is_unique
    assert (folds.max_train_date < folds.asof_exclusive).all()
    assert (folds.min_test_date == folds.asof_exclusive).all()
    assert folds.n_train_matches.is_monotonic_increasing   # earlier test days join training
