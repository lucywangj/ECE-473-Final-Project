from __future__ import annotations

import numpy as np
import pandas as pd

from ..schema import KEY, match_table, require

TRADE_COLS = KEY + ["side", "price", "qty"]
QUOTE_COLS = KEY + ["bid", "ask"]


def _signed(trades: pd.DataFrame) -> pd.DataFrame:
    require(trades, TRADE_COLS, "trades")
    if not trades["side"].isin(["buy", "sell"]).all():
        raise ValueError("side must be 'buy' or 'sell'")
    t = trades.copy()
    t["dq"] = np.where(t["side"] == "buy", 1.0, -1.0) * t["qty"]
    t["dcash"] = -t["dq"] * t["price"]
    return t


def settle(trades: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    matches = match_table(points)[["match_id", "date", "match_winner"]]
    t = _signed(trades).sort_values(KEY, kind="stable")
    per = t.groupby("match_id").agg(
        n_trades=("dq", "size"), volume=("qty", "sum"),
        cash=("dcash", "sum"), final_inventory=("dq", "sum"),
        max_abs_inventory=("dq", lambda s: s.cumsum().abs().max()),
    )
    out = matches.merge(per, on="match_id", how="left").fillna(
        {"n_trades": 0, "volume": 0.0, "cash": 0.0, "final_inventory": 0.0, "max_abs_inventory": 0.0})
    out["outcome"] = (out["match_winner"] == 1).astype(float)
    out["pnl"] = out["cash"] + out["final_inventory"] * out["outcome"]
    return out.drop(columns="match_winner")


def mark_to_market(trades: pd.DataFrame, marks: pd.DataFrame) -> pd.DataFrame:
    require(marks, KEY + ["mark"], "marks")
    t = _signed(trades).groupby(KEY)[["dq", "dcash"]].sum().reset_index()
    df = marks[KEY + ["mark"]].merge(t, on=KEY, how="left").fillna({"dq": 0.0, "dcash": 0.0})
    df = df.sort_values(KEY)
    g = df.groupby("match_id")
    df["inventory"] = g["dq"].cumsum()
    df["cash"] = g["dcash"].cumsum()
    df["mtm_pnl"] = df["cash"] + df["inventory"] * df["mark"]
    return df[KEY + ["mark", "inventory", "cash", "mtm_pnl"]].reset_index(drop=True)


def spread_stats(quotes: pd.DataFrame, points: pd.DataFrame | None = None) -> dict:
    require(quotes, QUOTE_COLS, "quotes")
    q = quotes.dropna(subset=["bid", "ask"])
    spread = q["ask"] - q["bid"]
    if (spread < 0).any():
        raise ValueError("crossed quotes: ask < bid")
    out = {
        "mean_spread": float(spread.mean()),
        "median_spread": float(spread.median()),
        "p90_spread": float(spread.quantile(0.9)),
        "mean_mid": float(((q["ask"] + q["bid"]) / 2).mean()),
    }
    if points is not None:
        out["quote_uptime"] = len(q) / len(points)
    return out


def max_drawdown(pnl_path) -> float:
    cum = np.concatenate([[0.0], np.cumsum(np.asarray(pnl_path, float))])
    return float(np.max(np.maximum.accumulate(cum) - cum))


def value_at_risk(pnl, alpha: float = 0.05) -> float:
    return float(-np.quantile(np.asarray(pnl, float), alpha))


def expected_shortfall(pnl, alpha: float = 0.05) -> float:
    pnl = np.sort(np.asarray(pnl, float))
    k = max(1, int(np.ceil(alpha * len(pnl))))
    return float(-pnl[:k].mean())


def risk_metrics(match_pnl, alpha: float = 0.05) -> dict:
    x = np.asarray(match_pnl, float)
    std = x.std(ddof=1) if len(x) > 1 else 0.0
    return {
        "total_pnl": float(x.sum()),
        "mean_pnl": float(x.mean()),
        "std_pnl": float(std),
        "sharpe_per_match": float(x.mean() / std) if std > 0 else float("nan"),
        "hit_rate": float(np.mean(x > 0)),
        f"var_{alpha:g}": value_at_risk(x, alpha),
        f"cvar_{alpha:g}": expected_shortfall(x, alpha),
        "worst_match": float(x.min()),
        "max_drawdown": max_drawdown(x),
    }


def markouts(trades: pd.DataFrame, marks: pd.DataFrame, points: pd.DataFrame | None = None,
             horizons=(1, 5, 20)) -> pd.Series:
    require(marks, KEY + ["mark"], "marks")
    t = _signed(trades)
    m = marks.sort_values(KEY)
    out = {}
    for h in horizons:
        fut = m.copy()
        fut["future"] = m.groupby("match_id")["mark"].shift(-h)
        x = t.merge(fut[KEY + ["future"]], on=KEY, how="left")
        if x["future"].isna().any():
            if points is not None:
                settle_val = (match_table(points).set_index("match_id")["match_winner"] == 1).astype(float)
            else:
                settle_val = m.groupby("match_id")["mark"].last()
            x["future"] = x["future"].fillna(x["match_id"].map(settle_val))
        mo = np.sign(x["dq"]) * (x["future"] - x["price"])
        out[f"markout_{h}"] = float(np.average(mo, weights=x["qty"]))
    return pd.Series(out)


def summarize_market_making(trades: pd.DataFrame, quotes: pd.DataFrame, points: pd.DataFrame,
                            marks: pd.DataFrame | None = None, alpha: float = 0.05) -> dict:
    per_match = settle(trades, points)
    out = {**risk_metrics(per_match["pnl"], alpha), **spread_stats(quotes, points)}
    out.update({
        "n_matches": len(per_match),
        "volume": float(per_match["volume"].sum()),
        "pnl_per_contract": float(per_match["pnl"].sum() / max(per_match["volume"].sum(), 1e-12)),
        "mean_max_abs_inventory": float(per_match["max_abs_inventory"].mean()),
    })
    if marks is not None:
        mtm = mark_to_market(trades, marks)
        intramatch_dd = mtm.groupby("match_id")["mtm_pnl"].apply(lambda s: max_drawdown(np.diff(s, prepend=0.0)))
        out["mean_intramatch_drawdown"] = float(intramatch_dd.mean())
        out["max_intramatch_drawdown"] = float(intramatch_dd.max())
        out.update(markouts(trades, marks, points).to_dict())
    return out
