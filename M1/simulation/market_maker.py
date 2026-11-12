"""Point-by-point market-making simulation on a 'player 1 wins' contract (pays 1 or 0).

Before every point the market maker (MM) quotes around a model's fair price:
    mid = p1_win - skew * inventory,   bid/ask = mid -/+ half_spread   (clipped to [lo, hi])
and stops quoting the side that would push |inventory| past max_inventory.

Order flow is Glosten-Milgrom style, identical for every model (common random numbers):
  - a noise trader arrives with prob. noise_rate and buys or sells at random;
  - an informed trader arrives with prob. informed_rate, knows the match outcome, and
    buys at the ask if player 1 wins / sells at the bid if player 1 loses.
Noise flow pays the spread; informed flow costs (outcome - price), so the closer the
model's price is to the eventual outcome, the less the MM loses to informed traders.

Outputs match evaluation.metrics.market: quotes (bid, ask), trades (side, price, qty
from the TRADER's side flipped to the MM's: 'buy' = MM bought) and marks (fair price).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from evaluation.schema import KEY


@dataclass
class MarketConfig:
    half_spread: float = 0.02
    skew: float = 0.005          # price shift per contract held
    max_inventory: float = 20.0
    qty: float = 1.0
    noise_rate: float = 0.5
    informed_rate: float = 0.2
    lo: float = 0.01
    hi: float = 0.99


def order_flow(keys: pd.DataFrame, cfg: MarketConfig, seed: int) -> dict[str, np.ndarray]:
    """Random arrivals for each (match_id, pt) row; depends only on the keys and seed."""
    rng = np.random.default_rng(seed)
    n = len(keys)
    return {"noise": rng.random(n) < cfg.noise_rate, "noise_buys": rng.random(n) < 0.5,
            "informed": rng.random(n) < cfg.informed_rate}


def simulate(prices: pd.DataFrame, outcomes: pd.Series, cfg: MarketConfig, flow: dict):
    """prices: KEY + p1_win sorted by KEY; outcomes: match_id -> 1.0 if player 1 won."""
    mid_ids = prices["match_id"].to_numpy()
    p = prices["p1_win"].to_numpy(float)
    y = prices["match_id"].map(outcomes).to_numpy(float)
    bid = np.full(len(p), np.nan)
    ask = np.full(len(p), np.nan)
    side = np.empty(len(p), dtype=object)
    price = np.full(len(p), np.nan)
    inv, current = 0.0, None
    for i in range(len(p)):
        if mid_ids[i] != current:
            inv, current = 0.0, mid_ids[i]
        mid = p[i] - cfg.skew * inv
        b = min(max(mid - cfg.half_spread, cfg.lo), cfg.hi - 2 * cfg.half_spread)
        a = b + 2 * cfg.half_spread
        can_buy = inv + cfg.qty <= cfg.max_inventory     # MM buys at its bid
        can_sell = inv - cfg.qty >= -cfg.max_inventory   # MM sells at its ask
        bid[i] = b if can_buy else np.nan
        ask[i] = a if can_sell else np.nan
        trader_buys = None
        if flow["informed"][i]:  # quotes lie in (0, 1), so trading on the outcome always profits
            trader_buys = bool(y[i] == 1.0)
        elif flow["noise"][i]:
            trader_buys = bool(flow["noise_buys"][i])
        if trader_buys is True and can_sell:
            side[i], price[i] = "sell", a
            inv -= cfg.qty
        elif trader_buys is False and can_buy:
            side[i], price[i] = "buy", b
            inv += cfg.qty
    quotes = prices[KEY].assign(bid=bid, ask=ask)
    traded = ~np.isnan(price)
    trades = prices.loc[traded, KEY].assign(side=side[traded], price=price[traded], qty=cfg.qty)
    marks = prices[KEY].assign(mark=p)
    return quotes.reset_index(drop=True), trades.reset_index(drop=True), marks.reset_index(drop=True)
