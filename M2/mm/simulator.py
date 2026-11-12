from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

KEY = ["match_id", "pt"]


@dataclass(frozen=True)
class MarketConfig:
    noise_rate: float = 2.0
    noise_size: float = 4.0
    noise_elasticity: float = 0.03
    informed_rate: float = 0.03
    informed_size: float = 5.0
    latency_prob: float = 0.2
    latency_size: float = 5.0
    latency_min_edge: float = 0.01
    prematch_mult: float = 30.0


@dataclass(frozen=True)
class QuotePolicy:
    base_half_spread: float = 0.01
    jump_mult: float = 1.0
    gamma: float = 0.001
    quote_size: float = 10.0
    max_inventory: float = 100.0
    tick: float = 0.01
    use_model_jump: bool = True
    ewma_alpha: float = 0.1
    ewma_init: float = 0.02


def reference_path(points: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    df = points[KEY + ["match_winner"]].merge(reference[KEY + ["ref"]], on=KEY, how="left",
                                              validate="1:1").sort_values(KEY)
    if df["ref"].isna().any():
        raise ValueError("reference price missing for some points")
    nxt = df.groupby("match_id")["ref"].shift(-1)
    df["ref_next"] = nxt.fillna((df["match_winner"] == 1).astype(float))
    return df[KEY + ["ref", "ref_next"]]


def draw_flow(points: pd.DataFrame, cfg: MarketConfig, seed: int,
              reference: pd.DataFrame | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(points)
    mult = np.where(points["pt"].to_numpy() == 0, cfg.prematch_mult, 1.0)
    n_noise = rng.poisson(cfg.noise_rate * mult)
    n_inf = rng.poisson(cfg.informed_rate * mult)
    latency = rng.random(n) < cfg.latency_prob
    tot = int(n_noise.sum())
    flow = points[KEY].copy()
    flow["n_noise"], flow["n_inf"], flow["latency"] = n_noise, n_inf, latency
    flow["noise_off"] = np.r_[0, np.cumsum(n_noise)[:-1]]
    flow.attrs["noise_buy"] = rng.random(tot) < 0.5
    flow.attrs["noise_size"] = rng.geometric(1.0 / cfg.noise_size, tot).astype(float)
    flow.attrs["noise_u"] = rng.random(tot)
    if reference is not None:
        attrs = dict(flow.attrs)
        flow = flow.merge(reference_path(points, reference), on=KEY, how="left", validate="1:1")
        flow.attrs = attrs
    return flow


def _jump_from_model(p, up, down):
    width = up - down
    if not (width > 1e-9):
        return 0.0
    q = min(max((p - down) / width, 0.0), 1.0)
    return q * abs(up - p) + (1 - q) * abs(p - down)


def simulate(preds: pd.DataFrame, points: pd.DataFrame, flow: pd.DataFrame,
             market: MarketConfig = MarketConfig(), policy: QuotePolicy = QuotePolicy()):
    df = points[KEY + ["match_winner"]].merge(preds, on=KEY, how="left", validate="1:1")
    if df["p1_win"].isna().any():
        raise ValueError("predictions missing for some points")
    df = df.merge(flow, on=KEY, validate="1:1")
    has_jump = policy.use_model_jump and {"p_up", "p_down"} <= set(df.columns)
    nb, ns, nu = flow.attrs["noise_buy"], flow.attrs["noise_size"], flow.attrs["noise_u"]
    tick, Q, L, g = policy.tick, policy.quote_size, policy.max_inventory, policy.gamma
    el = market.noise_elasticity

    has_ref = "ref" in df.columns
    mids, pts, p_arr = df["match_id"].to_numpy(), df["pt"].to_numpy(), df["p1_win"].to_numpy(float)
    up_arr, dn_arr = (df["p_up"].to_numpy(float), df["p_down"].to_numpy(float)) if has_jump else (None, None)
    ref_now, ref_nxt = (df["ref"].to_numpy(float), df["ref_next"].to_numpy(float)) if has_ref else (None, None)
    v_arr = (df["match_winner"].to_numpy() == 1).astype(float)
    n_noise, n_inf = df["n_noise"].to_numpy(), df["n_inf"].to_numpy()
    lat, off = df["latency"].to_numpy(), df["noise_off"].to_numpy()

    trades, quotes = [], []
    inv, ewma = 0.0, policy.ewma_init
    n = len(df)
    for i in range(n):
        mid = mids[i]
        first = i == 0 or mids[i - 1] != mid
        last = i == n - 1 or mids[i + 1] != mid
        if first:
            inv, ewma = 0.0, policy.ewma_init
        p, v = p_arr[i], v_arr[i]
        p_next = v if last else p_arr[i + 1]
        rn = ref_nxt[i] if has_ref else p_next

        jump = _jump_from_model(p, up_arr[i], dn_arr[i]) if has_jump else ewma
        h = policy.base_half_spread + policy.jump_mult * jump
        r = p - g * inv
        bid = math.floor((r - h) / tick + 1e-9) * tick
        ask = math.ceil((r + h) / tick - 1e-9) * tick
        ask = min(max(ask, 2 * tick), 1 - tick)
        bid = min(max(bid, tick), ask - tick)
        bid_sz, ask_sz = max(min(Q, L - inv), 0.0), max(min(Q, L + inv), 0.0)
        live = bid_sz > 0 or ask_sz > 0
        quotes.append((mid, pts[i], bid if live else np.nan, ask if live else np.nan,
                       bid_sz, ask_sz, p, inv))

        if live:
            def fill(mm_sells, size, who):
                nonlocal inv, ask_sz, bid_sz
                q = min(size, ask_sz if mm_sells else bid_sz)
                if q <= 0:
                    return
                if mm_sells:
                    ask_sz, inv = ask_sz - q, inv - q
                else:
                    bid_sz, inv = bid_sz - q, inv + q
                trades.append((mid, pts[i], "sell" if mm_sells else "buy",
                               ask if mm_sells else bid, q, who, p_next, rn))

            fill_p = math.exp(-0.5 * (ask - bid) / el)
            for j in range(off[i], off[i] + n_noise[i]):
                if nu[j] < fill_p:
                    fill(bool(nb[j]), ns[j], "noise")
            for _ in range(n_inf[i]):
                if (v == 1.0 and ask < 1.0) or (v == 0.0 and bid > 0.0):
                    fill(v == 1.0, market.informed_size, "informed")
            if lat[i]:
                edge = market.latency_min_edge
                x0, x1 = (ref_now[i], ref_nxt[i]) if has_ref else (p, p_next)
                if x1 > x0 and x1 - ask > edge:
                    fill(True, market.latency_size, "latency")
                elif x1 < x0 and bid - x1 > edge:
                    fill(False, market.latency_size, "latency")

        if not has_jump:
            ewma = (1 - policy.ewma_alpha) * ewma + policy.ewma_alpha * abs(p_next - p)

    tr = pd.DataFrame(trades, columns=KEY + ["side", "price", "qty", "counterparty", "fair_next", "ref_next"])
    qt = pd.DataFrame(quotes, columns=KEY + ["bid", "ask", "bid_size", "ask_size", "fair", "inventory"])
    return tr, qt


def signed_qty(trades: pd.DataFrame) -> pd.Series:
    return trades["qty"].where(trades["side"] == "buy", -trades["qty"])


def pnl_by_counterparty(trades: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    v = (points.drop_duplicates("match_id").set_index("match_id")["match_winner"] == 1).astype(float)
    t = trades.assign(pnl=signed_qty(trades) * (trades["match_id"].map(v) - trades["price"]))
    out = t.pivot_table(index="match_id", columns="counterparty", values="pnl", aggfunc="sum",
                        fill_value=0.0)
    return out.reindex(v.index, fill_value=0.0)


def markout_by_counterparty(trades: pd.DataFrame, col: str = "fair_next") -> pd.Series:
    return (signed_qty(trades) * (trades[col] - trades["price"])).groupby(trades["counterparty"]).sum()


def config_dict(market: MarketConfig, policy: QuotePolicy) -> dict:
    return {"market": asdict(market), "policy": asdict(policy)}
