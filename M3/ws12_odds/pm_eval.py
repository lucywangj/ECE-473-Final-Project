"""WS12: Kalshi vs Polymarket on the same ATP matches.

1. Accuracy at the pre-match decision time T (Kalshi mid vs Polymarket price vs our model).
2. Encompassing and out-of-sample stacking: does Polymarket add information to Kalshi?
3. Lead-lag over the last 24 h before T: which venue moves toward the other?
4. Taker on Kalshi's real bid/ask when Polymarket disagrees (Kalshi fee included), held to
   settlement or closed at T.

Polymarket prices are used only with a 1-minute delay (the value known at t-1 is used to
trade at t). CIs are cluster bootstraps over tournament-months.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3"))
sys.path.insert(0, str(HERE))
from kalshi_bench.evaluate import logit, logloss, kalshi_fee  # noqa: E402
from kalshi_bench import kalshi  # noqa: E402
from pm import joined_markets, price_path  # noqa: E402
from run_eval import cluster_ci, scores, encompass, rolling_stack  # noqa: E402

OUT = HERE / "results"
STALE = pd.Timedelta(minutes=30)


def grids(df):
    """Per event: 1-minute grid over (T-24h, T + 3h] with Kalshi bid/ask and Polymarket price."""
    candles = kalshi.load_candles(df.ticker)
    out = {}
    for r in df.itertuples():
        g, p = candles.get(r.ticker), price_path(r.pm_token0, r.pm_yes_is_0)
        if g is None or p is None:
            continue
        idx = pd.date_range(r.T.floor("min") - pd.Timedelta(hours=24), r.T.floor("min"), freq="min")
        k = g.set_index("t")[["yes_bid_close", "yes_ask_close"]]
        k = k[(k.yes_bid_close >= 0.01) & (k.yes_ask_close <= 0.99) & (k.yes_ask_close > k.yes_bid_close)]
        k = k[~k.index.duplicated(keep="last")]
        kk = k.reindex(k.index.union(idx)).ffill(limit=None)
        kt = pd.Series(k.index, index=k.index).reindex(kk.index).ffill()
        kk = kk.loc[idx][(idx - kt.loc[idx]) <= STALE]
        pp = p.reindex(p.index.union(idx)).ffill()
        pt = pd.Series(p.index, index=p.index).reindex(pp.index).ffill()
        pp = pp.loc[idx][(idx - pt.loc[idx]) <= STALE]
        gdf = pd.DataFrame({"bid": kk.yes_bid_close, "ask": kk.yes_ask_close, "pm": pp}, index=idx)
        gdf["pm_lag"] = gdf.pm.shift(1)  # what a trader at minute t has seen
        gdf["kmid"] = (gdf.bid + gdf.ask) / 2
        out[r.Index] = gdf
    return out


def leadlag(df, G, horizons=(5, 30, 120), every=10):
    """Regress each venue's change over the next h minutes on the gap (pm - kalshi) now."""
    rows = []
    for h in horizons:
        recs = []
        for i, g in G.items():
            s = g.iloc[::every]
            fut = g.shift(-h).iloc[::every]
            d = pd.DataFrame({"gap": s.pm - s.kmid, "dk": fut.kmid - s.kmid, "dp": fut.pm - s.pm,
                              "c": df.cluster.at[i]}).dropna()
            recs.append(d[d.gap.abs() >= 0.01])
        d = pd.concat(recs)
        rng = np.random.default_rng(0)
        codes, uniq = pd.factorize(d.c, use_na_sentinel=False)
        res = {}
        for col in ["dk", "dp"]:
            b = np.polyfit(d.gap, d[col], 1)[0]
            boots = []
            for _ in range(500):
                w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes]
                x, y = d.gap.values, d[col].values
                xm, ym = np.average(x, weights=w), np.average(y, weights=w)
                boots.append(np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2))
            res[col] = (b, *np.percentile(boots, [2.5, 97.5]))
        rows.append(dict(horizon_min=h, n_obs=len(d), kalshi_moves_toward_pm=res["dk"][0],
                         k_lo=res["dk"][1], k_hi=res["dk"][2],
                         pm_moves_toward_kalshi=-res["dp"][0], p_lo=-res["dp"][2], p_hi=-res["dp"][1]))
    return pd.DataFrame(rows)


def taker(df, G, ths=(0.02, 0.03, 0.04, 0.06, 0.08, 0.10), start_h=24, min_pm_volume=0.0):
    """First minute in (T - start_h, T] where Polymarket (seen at t-1) beats Kalshi's quote by > th.
    Buy YES at ask (or NO at 1 - bid), one contract. PnL held to settlement, and closed at T."""
    rows = []
    for th in ths:
        rec = []
        for i, g in G.items():
            if df.pm_volume.at[i] < min_pm_volume:
                continue
            g = g[g.index > g.index[-1] - pd.Timedelta(hours=start_h)]
            yes = (g.pm_lag - g.ask) > th
            no = (g.bid - g.pm_lag) > th
            hit = (yes | no)
            if not hit.any():
                continue
            t = hit.idxmax()
            y, last = df.y.at[i], g.dropna(subset=["bid", "ask"]).iloc[-1]
            if yes.at[t]:
                px = g.ask.at[t]
                hold = y - px - kalshi_fee(px)
                close = last.bid - px - kalshi_fee(px) - kalshi_fee(last.bid)
            else:
                px = 1 - g.bid.at[t]
                hold = (1 - y) - px - kalshi_fee(px)
                close = (1 - last.ask) - px - kalshi_fee(px) - kalshi_fee(1 - last.ask)
            rec.append((df.cluster.at[i], hold, close, (g.index[-1] - t).total_seconds() / 3600))
        r = pd.DataFrame(rec, columns=["c", "hold", "close", "hours_before_T"])
        row = dict(start_h=start_h, min_pm_volume=min_pm_volume, threshold=th, n_trades=len(r), median_hours_before_T=r.hours_before_T.median())
        for col in ["hold", "close"]:
            m, lo, hi = cluster_ci(r[col], r.c)
            row.update({f"{col}_pnl": m, f"{col}_lo": lo, f"{col}_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    df = joined_markets()
    n0 = len(df)
    df = df[df.pm_y.isin([0, 1])]
    agree = (df.pm_y == df.y).mean()
    df = df[df.pm_y == df.y].copy()
    df["cluster"] = df.competition.fillna(df.tourney).astype(str) + "|" + df.settle.dt.to_period("M").astype(str)
    df["month"] = df.settle.dt.to_period("M").astype(str)
    df["pm_gs"] = pd.to_datetime(df.pm_game_start, utc=True, format="ISO8601").dt.tz_localize(None)
    print(f"joined {n0}; settled on Polymarket {len(df)}; winner agreement {agree:.4f}")
    print("T vs Polymarket scheduled start (min):",
          ((df["T"] - df.pm_gs).dt.total_seconds() / 60).describe().round(1).to_dict())

    G = grids(df)
    df["p_poly"] = [G[i].pm_lag.iloc[-1] if i in G else np.nan for i in df.index]
    df["p_market"] = df.mid
    df["pm_vol_tercile"] = pd.qcut(df.pm_volume.rank(method="first"), 3, labels=["thin", "mid", "thick"])
    model = "p_ensemble" if "p_ensemble" in df else None
    cols = ["p_market", "p_poly"] + ([model] if model else [])
    d = df.dropna(subset=cols).reset_index(drop=True)
    G = {j: G[i] for j, i in enumerate(df.dropna(subset=cols).index)}
    print(f"events with both prices at T: {len(d)}")

    s = scores(d, cols)
    s["segment"] = "all"
    seg = [s]
    for v, g in d.groupby("pm_vol_tercile", observed=True):
        t = scores(g, cols[1:])
        t["segment"] = f"pm_volume_{v}"
        seg.append(t)
    for v, g in d.groupby("level"):
        if len(g) >= 150:
            t = scores(g, cols[1:])
            t["segment"] = f"level_{v}"
            seg.append(t)
    pd.concat(seg).to_csv(OUT / "pm_scores.csv", index=False)

    enc = [encompass(d, ["p_market", "p_poly"])]
    if model:
        enc.append(encompass(d, ["p_market", "p_poly", model]))
    pd.DataFrame(enc).to_csv(OUT / "pm_encompassing.csv", index=False)

    d["p_stack_kp"] = rolling_stack(d, ["p_market", "p_poly"], min_train=300)
    st = d.dropna(subset=["p_stack_kp"])
    scores(st, ["p_poly", "p_stack_kp"]).to_csv(OUT / "pm_stack.csv", index=False)

    leadlag(d, G).to_csv(OUT / "pm_leadlag.csv", index=False)
    vmed = d.pm_volume.median()
    pd.concat([taker(d, G, start_h=24), taker(d, G, start_h=1),
               taker(d, G, start_h=24, min_pm_volume=vmed), taker(d, G, start_h=1, min_pm_volume=vmed)])         .to_csv(OUT / "pm_taker.csv", index=False)

    for f in ["pm_scores", "pm_encompassing", "pm_stack", "pm_leadlag", "pm_taker"]:
        print(f"\n== {f}\n", pd.read_csv(OUT / f"{f}.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
