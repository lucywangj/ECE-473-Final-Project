"""WS14 sanity checks: ticker dates, decision times, bucket bounds, taker P&L."""
import datetime as dt
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ws14_agent"))
from build_dataset import bounds  # noqa: E402
from common import decision_time, event_date  # noqa: E402
from evaluate import taker  # noqa: E402


def test_event_date():
    assert event_date("KXHIGHNY-26DEC07") == dt.date(2026, 12, 7)
    assert event_date("HIGHCHI-2-24FEB28") == dt.date(2024, 2, 28)


def test_decision_time_local_and_dst():
    # NYC high in July (EDT, UTC-4): 06:00 local -> 10:00 UTC on the day
    assert decision_time("KXHIGHNY", dt.date(2026, 7, 4), "NYC").isoformat() == "2026-07-04T10:00:00+00:00"
    # NYC low in December (EST, UTC-5): 18:00 local the day before -> 23:00 UTC
    assert decision_time("KXLOWTNYC", dt.date(2026, 12, 5), "NYC").isoformat() == "2026-12-04T23:00:00+00:00"
    # Phoenix has no DST
    assert decision_time("KXHIGHTPHX", dt.date(2026, 7, 4), "PHX").hour == 13


def test_bucket_bounds():
    assert bounds({"strike_type": "between", "floor_strike": 66, "cap_strike": 67}) == (66.0, 67.0)
    assert bounds({"strike_type": "less", "cap_strike": 66}) == (-math.inf, 65.0)       # "65° or below"
    assert bounds({"strike_type": "greater", "floor_strike": 73}) == (74.0, math.inf)   # "74° or above"
    assert bounds({"ticker": "X-26JAN01-B72.5"}) == (72.0, 73.0)


def test_taker_pnl_with_fee():
    p, bid, ask, y = np.array([0.60, 0.10, 0.50]), np.array([0.40, 0.30, 0.48]), np.array([0.45, 0.32, 0.52]), np.array([1, 0, 1])
    pnl, traded, cost = taker(p, bid, ask, y, 0.05)
    assert traded.tolist() == [True, True, False]
    assert np.isclose(pnl[0], 1 - 0.45 - 0.07 * 0.45 * 0.55)        # bought YES at the ask
    assert np.isclose(pnl[1], 1 - 0.70 - 0.07 * 0.30 * 0.70)        # bought NO at 1 - bid
    assert np.isclose(cost[1], 0.70)
