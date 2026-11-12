"""Sanity checks for the market-making simulator."""
import numpy as np
import pandas as pd

from evaluation.metrics.market import settle, summarize_market_making
from simulation.market_maker import MarketConfig, order_flow, simulate


def market(n_matches=200, n_points=80, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_matches):
        winner = 1 if rng.random() < 0.5 else 2
        for pt in range(n_points):
            rows.append({"match_id": f"m{m:03d}", "pt": pt, "date": "2026-01-01", "match_winner": winner})
    points = pd.DataFrame(rows)
    outcomes = points.drop_duplicates("match_id").set_index("match_id").match_winner.eq(1).astype(float)
    return points, outcomes


def run(points, outcomes, p1_win, cfg=MarketConfig(), seed=0):
    prices = points[["match_id", "pt"]].assign(p1_win=p1_win)
    quotes, trades, marks = simulate(prices, outcomes, cfg, order_flow(prices, cfg, seed))
    return quotes, trades, summarize_market_making(trades, quotes, points, marks)


def test_oracle_beats_coin_flip_and_coin_flip_loses_to_informed_flow():
    points, outcomes = market()
    oracle = np.where(points.match_winner.eq(1), 0.99, 0.01)
    _, _, good = run(points, outcomes, oracle)
    _, _, flat = run(points, outcomes, 0.5)
    assert good["total_pnl"] > 0 > flat["total_pnl"]


def test_no_informed_flow_means_spread_capture():
    points, outcomes = market()
    cfg = MarketConfig(informed_rate=0.0, skew=0.0, max_inventory=1e9)
    _, trades, s = run(points, outcomes, 0.5, cfg)
    # A coin-flip price is unbiased; with only noise flow the MM earns ~ half_spread per contract.
    assert abs(s["pnl_per_contract"] - cfg.half_spread) < 0.03


def test_inventory_limit_and_quotes_inside_unit_interval():
    points, outcomes = market(n_matches=20)
    cfg = MarketConfig(max_inventory=3, noise_rate=0.0, informed_rate=1.0)
    quotes, trades, _ = run(points, outcomes, 0.5, cfg)
    per = settle(trades, points)
    assert per.max_abs_inventory.max() <= 3
    q = quotes.dropna()
    assert ((q.bid > 0) & (q.ask < 1) & (q.ask > q.bid)).all()


def test_order_flow_is_shared_across_models():
    points, _ = market(n_matches=5)
    a = order_flow(points[["match_id", "pt"]], MarketConfig(), 7)
    b = order_flow(points[["match_id", "pt"]], MarketConfig(), 7)
    assert all((a[k] == b[k]).all() for k in a)
