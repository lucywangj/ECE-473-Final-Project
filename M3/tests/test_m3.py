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
