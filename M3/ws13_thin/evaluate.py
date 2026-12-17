"""WS13: our model vs Polymarket on Challenger matches (thinner markets than Kalshi's ATP book).

Decision time D = Polymarket scheduled start - 15 min. The Polymarket price used at a time t is
the last price at or before t - 1 min, at most 60 min old. Polymarket has no historical bid/ask,
so the trading test charges an assumed half-spread (calibrated on a live snapshot, see
results/live_spread_snapshot.csv) and optionally a Kalshi-style fee.
CIs are cluster bootstraps over tournament-weeks.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3"))
sys.path.insert(0, str(ROOT / "M3/ws12_odds"))
from kalshi_bench.evaluate import logloss, kalshi_fee  # noqa: E402
from pm import price_path  # noqa: E402
from run_eval import cluster_ci, scores, encompass, rolling_stack  # noqa: E402

OUT = HERE / "results"
STALE = pd.Timedelta(minutes=60)
BUFFER = pd.Timedelta(minutes=15)
MODELS = ["p_elo", "p_elo_rank_markov", "p_logistic_full", "p_gbm", "p_mlp", "p_ensemble"]


def price_at(p: pd.Series, t: pd.Timestamp):
    q = p[p.index <= t - pd.Timedelta(minutes=1)]
    if q.empty or t - q.index[-1] > STALE:
        return np.nan
    return q.iat[-1]


def path_abs(p, a, b):
    q = p[(p.index > a) & (p.index <= b)]
    return q.diff().abs().sum() if len(q) > 1 else np.nan


def trade(d, p_col, ths=(0.02, 0.04, 0.06, 0.08, 0.10), halfs=(0.005, 0.01, 0.02, 0.03), fees=(0.0, 0.07)):
    """Buy outcome 0 at price + h if model - price > th; buy outcome 1 at (1 - price) + h if
    price - model > th. One contract, held to settlement."""
    rows = []
    for th in ths:
        for h in halfs:
            for fr in fees:
                b0 = (d[p_col] - d.p_poly) > th
                b1 = (d.p_poly - d[p_col]) > th
                c0 = (d.p_poly + h).clip(upper=0.99)
                c1 = (1 - d.p_poly + h).clip(upper=0.99)
                pnl = np.where(b0, d.y - c0 - kalshi_fee(c0, fr),
                               np.where(b1, (1 - d.y) - c1 - kalshi_fee(c1, fr), np.nan))
                n = int((~np.isnan(pnl)).sum())
                m, lo, hi = cluster_ci(pnl, d.cluster) if n >= 20 else (np.nan,) * 3
                rows.append(dict(forecast=p_col, threshold=th, half_spread=h, fee_rate=fr, n_trades=n,
                                 pnl_per_contract=m, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def main():
    d = pd.read_pickle(HERE / "cache/preds.pkl")
    d["D"] = d.gs - BUFFER
    rec = []
    for r in d.itertuples():
        p = price_path(r.pm_token0, True)
        if p is None:
            rec.append((np.nan,) * 5)
            continue
        rec.append((price_at(p, r.D), price_at(p, r.D - pd.Timedelta(hours=6)),
                    price_at(p, r.D - pd.Timedelta(hours=24)),
                    path_abs(p, r.D - pd.Timedelta(minutes=30), r.D),
                    path_abs(p, r.gs + pd.Timedelta(minutes=15), r.gs + pd.Timedelta(minutes=45))))
    d[["p_poly", "p_poly_m6h", "p_poly_m24h", "path_pre30", "path_post"]] = pd.DataFrame(rec, index=d.index)
    d["cluster"] = d.tourney.astype(str) + "|" + d.tourney_start.dt.strftime("%Y-%m-%d")
    d["month"] = d.gs.dt.to_period("M").astype(str)
    n_all = len(d)
    d = d[d.p_poly.between(0.01, 0.99)].reset_index(drop=True)
    d["vol_tercile"] = pd.qcut(d.pm_volume.rank(method="first"), 3, labels=["thin", "mid", "thick"])
    print(f"joined {n_all}; with a Polymarket price at D (<= 60 min old): {len(d)}")
    print("pre-match check, median |price path| 30 min before D:", round(d.path_pre30.median(), 3),
          "| 15-45 min after scheduled start:", round(d.path_post.median(), 3))

    # 1. accuracy at D
    s = scores(d, MODELS, ref="p_poly").rename(columns={"d_logloss_vs_kalshi": "d_logloss_vs_poly"})
    s.insert(0, "segment", "all")
    seg = [s]
    for name, by in [("pm_volume", "vol_tercile"), ("surface", "surface")]:
        for v, g in d.groupby(by, observed=True):
            if len(g) >= 200:
                t = scores(g, ["p_ensemble"], ref="p_poly").rename(columns={"d_logloss_vs_kalshi": "d_logloss_vs_poly"})
                t.insert(0, "segment", f"{name}_{v}")
                seg.append(t)
    base = pd.DataFrame([dict(segment="all", forecast="p_poly", n=len(d), logloss=logloss(d.p_poly, d.y).mean())])
    pd.concat([base] + seg).to_csv(OUT / "scores.csv", index=False)

    # 2. horizons: is the gap smaller further from the start?
    rows = []
    for col, lab in [("p_poly_m24h", "D-24h"), ("p_poly_m6h", "D-6h"), ("p_poly", "D")]:
        g = d[d[col].between(0.01, 0.99)]
        m, lo, hi = cluster_ci(logloss(g.p_ensemble, g.y) - logloss(g[col], g.y), g.cluster)
        rows.append(dict(horizon=lab, n=len(g), poly_logloss=logloss(g[col], g.y).mean(),
                         d_ensemble_minus_poly=m, ci_lo=lo, ci_hi=hi))
    pd.DataFrame(rows).to_csv(OUT / "horizons.csv", index=False)

    # 3. information beyond the market
    d["p_market"] = d.p_poly  # encompass/rolling_stack use these names
    enc = pd.DataFrame([encompass(d, ["p_market", "p_ensemble"])])
    enc.to_csv(OUT / "encompassing.csv", index=False)
    d["p_stack"] = rolling_stack(d, ["p_market", "p_ensemble"], min_train=1000)
    st = d.dropna(subset=["p_stack"])
    t = scores(st, ["p_ensemble", "p_stack"], ref="p_poly").rename(columns={"d_logloss_vs_kalshi": "d_logloss_vs_poly"})
    t.to_csv(OUT / "stack.csv", index=False)

    # 4. trading at assumed costs
    early = d[d.p_poly_m24h.between(0.01, 0.99)].assign(p_poly=lambda x: x.p_poly_m24h)
    tr = pd.concat([trade(d, "p_ensemble").assign(at="D"),
                    trade(st, "p_stack", ths=(0.01, 0.02, 0.04)).assign(at="D"),
                    trade(early, "p_ensemble").assign(at="D-24h")])
    tr.to_csv(OUT / "trading.csv", index=False)

    d.drop(columns=["p_market"]).to_pickle(HERE / "cache/eval.pkl")
    for f in ["scores", "horizons", "encompassing", "stack"]:
        print(f"\n== {f}\n", pd.read_csv(OUT / f"{f}.csv").round(4).to_string(index=False))
    t = pd.read_csv(OUT / "trading.csv")
    print("\n== trading (fee 0, selected rows)\n",
          t[(t.fee_rate == 0) & t.half_spread.isin([0.005, 0.01, 0.02])].round(4).to_string(index=False))
    # does the price move toward the model between D-24h and D? (as Kalshi did in ws3)
    gap = early.p_ensemble - early.p_poly_m24h
    move = d.loc[early.index, "p_poly"] - early.p_poly_m24h
    print("\nslope of (price at D - price at D-24h) on (model - price at D-24h):",
          round(np.polyfit(gap, move, 1)[0], 3), f"(n={len(early)})")


if __name__ == "__main__":
    main()
