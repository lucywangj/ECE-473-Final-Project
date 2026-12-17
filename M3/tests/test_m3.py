"""Regression tests for the leakage bugs found while building M3."""
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kalshi_bench.features import _day_offset, check_round_order  # noqa: E402
from kalshi_bench.evaluate import simulate_mm  # noqa: E402


def test_quarterfinal_is_not_qualifying():
    # "QF".startswith("Q") once dated every quarterfinal before the main draw
    for draw in (28, 32, 56, 96, 128):
        offs = [_day_offset(r, draw, False) for r in ["R64", "R32", "R16", "QF", "SF", "F"]]
        assert offs == sorted(offs)
        assert _day_offset("QF", draw, False) > _day_offset("Q1", draw, False)


def test_round_order_guard_raises():
    d = pd.DataFrame({"tourney_id": ["t"] * 2, "src": ["x.csv"] * 2, "rord": [8, 7],
                      "winner_name": ["A", "A"], "loser_name": ["B", "C"]})
    with pytest.raises(ValueError):
        check_round_order(d)


def test_mm_fills_only_on_real_trades_and_settles():
    g = pd.DataFrame({"yes_bid_close": [0.48, 0.48, 0.48], "yes_ask_close": [0.52, 0.52, 0.52],
                      "price_low": [float("nan"), 0.47, float("nan")],
                      "price_high": [float("nan"), 0.47, float("nan")]})
    r = simulate_mm(g, y=1, fair_fn=lambda mid: mid, half=0.02, size=10)
    # bid 0.48 (not better than Kalshi's bid) fills only because a trade printed below it
    assert r["volume"] == 10 and r["final_inv"] == 10
    assert r["pnl"] == pytest.approx(10 * (1 - 0.48))


def test_odds_name_parsing_and_join():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ws12_odds"))
    from odds import _td_name, join_odds
    assert _td_name("De Minaur A.") == ("de minaur", "a")
    assert _td_name("Struff J.L.") == ("struff", "j")
    assert _td_name("O'Connell C.") == ("oconnell", "c")
    o = pd.DataFrame(dict(Date=pd.to_datetime(["2026-03-10", "2026-03-10"]), Tournament="X", Series="M",
                          Round="R32", Winner=["Moreno De Alboran N.", "Zverev M."],
                          Loser=["Walton A.", "Zverev A."], src="t", q_pin_w=[0.7, 0.6]))
    for k in ["pin", "b365", "avg", "max", "bfe"]:
        o[f"q_{k}_w"] = o.get(f"q_{k}_w", 0.5)
        o[f"over_{k}"] = 0.03
    o[["w_sur", "w_ini"]] = o.Winner.map(_td_name).apply(pd.Series)
    o[["l_sur", "l_ini"]] = o.Loser.map(_td_name).apply(pd.Series)
    mm = pd.DataFrame(dict(player=["Adam Walton", "Alexander Zverev"],
                           opponent=["Nicolas Moreno de Alboran", "Mischa Zverev"],
                           settle=pd.to_datetime(["2026-03-11", "2026-03-10"]), y=[0, 0]))
    j = join_odds(mm, o)
    # YES = Walton, who lost: P(YES) = 1 - 0.7; Zverev brothers resolved by the initial
    assert len(j) == 2 and abs(j.p_pin.iat[0] - 0.3) < 1e-9 and abs(j.p_pin.iat[1] - 0.4) < 1e-9


def test_edges_recovery_hours_and_surface_openers():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ws16_edges"))
    import numpy as np
    from build import recovery_hours, surface_openers
    from venues import canon, local_hour
    closes = np.array(pd.to_datetime(["2026-01-14 13:00", "2026-01-15 15:50"]), dtype="datetime64[ns]")
    # the close 10 min before start is inside the 20-min guard (same match), so the earlier one counts
    h, prev = recovery_hours(pd.Timestamp("2026-01-15 16:00"), closes)
    assert prev == pd.Timestamp("2026-01-14 13:00") and h == 27
    assert recovery_hours(pd.Timestamp("2026-01-14 12:00"), closes) == (None, None)
    assert canon("Monte Carlo Masters") == canon("Monte Carlo") and canon("Rio de Jainero") == "rio"
    assert local_hour("Australia/Melbourne", pd.Timestamp("2026-01-20 14:30").to_pydatetime()) == 1.5
    d = pd.DataFrame(dict(surface=["Grass"] * 4, level="250", is_quali=False,
                          start=pd.to_datetime(["2025-06-09", "2025-06-16", "2025-06-23", "2026-06-08"])))
    op = surface_openers(d)
    assert ("Grass", pd.Timestamp("2025-06-16")) in op and ("Grass", pd.Timestamp("2025-06-23")) not in op
    assert ("Grass", pd.Timestamp("2026-06-08")) in op


def test_late_finish_rule_and_polymarket_end():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ws16_edges"))
    import numpy as np
    from confirm import late_finish
    from pm_end import detect_end
    ends = np.array(pd.to_datetime(["2026-01-20 13:30"]), dtype="datetime64[ns]")  # 00:30 in Melbourne
    assert late_finish(pd.Timestamp("2026-01-21 03:00"), ends, "Australia/Melbourne") == 1.0
    assert late_finish(pd.Timestamp("2026-01-22 03:00"), ends, "Australia/Melbourne") == 0.0  # > 36 h later
    assert late_finish(pd.Timestamp("2026-01-21 03:00"), ends, "Europe/London") == 0.0  # 13:30 local
    t = pd.date_range("2026-01-01 10:00", periods=10, freq="min")
    s = pd.Series([0.5, 0.6, 0.8, 0.95, 0.99, 0.995, 1.0, 1.0, 1.0, 1.0], index=t)
    assert detect_end(s) == t[3] + pd.Timedelta(minutes=1)
    assert detect_end(s.iloc[:5]) is None  # history stops while the match is still live


def test_slam_weather_fit_and_betting():
    import importlib.util
    import numpy as np
    f = Path(__file__).resolve().parents[1] / "ws18_slam_weather/analyze.py"
    spec = importlib.util.spec_from_file_location("ws18_analyze", f)  # other ws also have analyze.py
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)
    rng = np.random.default_rng(1)
    lp, z = rng.normal(0, 1.5, 20000), rng.normal(0, 1, 20000)
    y = (rng.random(20000) < A.sigmoid(1.2 * lp - 0.3 * z * lp)).astype(float)
    assert np.allclose(A.fit(np.c_[lp, z * lp], y), [1.2, -0.3], atol=0.05)
    d = pd.DataFrame({"Odd_1": [2.0, 2.0, 1.5], "Odd_2": [2.0, 2.0, 3.0], "y": [1.0, 0.0, 0.0],
                      "day": ["a", "b", "c"]})
    r = pd.DataFrame(A.betting(d, np.array([0.6, 0.6, 0.5]), "t")).set_index("theta")
    # bets: P1 at 2.0 wins (+1), P1 at 2.0 loses (-1), P2 at 3.0 wins (+2), since 0.5*3 - 1 > 0.5*1.5 - 1
    assert r.loc[0.0, "bets"] == 3 and r.loc[0.0, "roi"] == pytest.approx(2 / 3)


def test_screen_name_keys_and_bh():
    import importlib.util
    root = Path(__file__).resolve().parents[1] / "ws19_screen"
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("ws19_build", root / "build.py")
    Bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Bm)
    keys = Bm._tml_keys("Roberto Bautista Agut")
    assert ("bautista", "r") in keys and ("bautistaagut", "r") in keys
    assert Bm._odds_key("Bautista R.") == ("bautista", "r")
    assert Bm._odds_key("O Connell C.")[0] in {k for k, _ in Bm._tml_keys("Christopher O'Connell")}
    spec = importlib.util.spec_from_file_location("ws19_analyze", root / "analyze.py")
    An = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(An)
    # BH at q = 0.10 over 4 tests: thresholds .025 .05 .075 .10 -> the two smallest pass
    assert An.bh([0.01, 0.04, 0.5, 0.9]).tolist() == [True, True, False, False]


def test_stage2_holm_and_fee():
    import importlib.util
    import numpy as np
    root = Path(__file__).resolve().parents[1] / "ws19_screen"
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("ws19_stage2", root / "stage2.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    # Holm over 3: 0.01 <= 0.05/3 passes, 0.03 > 0.05/2 stops
    assert S.holm([0.01, 0.03, 0.04]).tolist() == [True, False, False]
    assert S.fee(0.5) == pytest.approx(0.0175)
    d = pd.DataFrame({"p": [0.5], "x_played": [1.0], "x_down": [0.0], "x_accl": [0.0], "alt_venue": [False],
                      "sample": ["kalshi_atp"]})
    assert S.forecast(d)[0] == pytest.approx(1 / (1 + np.exp(-0.095)))
