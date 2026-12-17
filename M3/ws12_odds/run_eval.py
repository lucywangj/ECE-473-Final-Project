"""WS12: Kalshi vs sportsbooks (Pinnacle, Bet365, market average, Betfair exchange).

Needs data/odds/raw/*.xlsx (tennis-data.co.uk), M3/cache/matched.pkl and, optionally,
M3/cache/preds.pkl (for the model forecast). Writes M3/ws12_odds/results/*.csv.

CIs are cluster bootstraps over tournaments (all matches of one tournament-week are
resampled together), which is more conservative than resampling events.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3"))
sys.path.insert(0, str(HERE))
from kalshi_bench.evaluate import logit, logloss, brier, kalshi_fee  # noqa: E402
from kalshi_bench import kalshi  # noqa: E402
from odds import load_odds, join_odds  # noqa: E402

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
VALID = "bid >= 0.01 and ask <= 0.99 and spread > 0 and spread <= 0.10"


def cluster_ci(x, g, n=4000, seed=0):
    """Mean of x with a 95% CI from resampling clusters g."""
    x, g = np.asarray(x, float), np.asarray(g)
    ok = ~np.isnan(x)
    x, g = x[ok], g[ok]
    codes, uniq = pd.factorize(g, use_na_sentinel=False)
    s = np.bincount(codes, weights=x)
    c = np.bincount(codes).astype(float)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(uniq), size=(n, len(uniq)))
    m = s[draw].sum(1) / c[draw].sum(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def scores(df, cols, ref="p_market"):
    y, rows = df.y.values, []
    for c in cols:
        ll = logloss(df[c], y)
        d, lo, hi = cluster_ci(ll - logloss(df[ref], y), df.cluster)
        rows.append(dict(forecast=c, n=len(df), logloss=ll.mean(), brier=brier(df[c], y).mean(),
                         d_logloss_vs_kalshi=d, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def encompass(df, cols):
    """y ~ logit(each col); LR test of each col against the model without it."""
    y = df.y.values
    X = np.column_stack([logit(df[c]) for c in cols])

    def fit_ll(Xs):
        lr = LogisticRegression(C=np.inf).fit(Xs, y)
        return lr, -logloss(lr.predict_proba(Xs)[:, 1], y).sum()

    full, llf = fit_ll(X)
    row = dict(forecasts="+".join(cols), n=len(df), intercept=full.intercept_[0])
    for k, c in enumerate(cols):
        row[f"b_{c}"] = full.coef_[0][k]
        if len(cols) > 1:
            _, ll0 = fit_ll(np.delete(X, k, axis=1))
            row[f"p_drop_{c}"] = chi2.sf(2 * (llf - ll0), 1)
    return row


def rolling_stack(df, cols, min_train=400):
    """sigmoid(a + sum b_k logit(col_k)), refit monthly on earlier months only."""
    out = pd.Series(np.nan, index=df.index)
    for m in sorted(df.month.unique()):
        tr, te = df[df.month < m], df[df.month == m]
        if len(tr) < min_train:
            continue
        lr = LogisticRegression(C=10.0).fit(np.column_stack([logit(tr[c]) for c in cols]), tr.y)
        out[te.index] = lr.predict_proba(np.column_stack([logit(te[c]) for c in cols]))[:, 1]
    return out


def taker(df, p_col, ths=(0.0, 0.02, 0.03, 0.04, 0.06, 0.08)):
    """Buy YES at the Kalshi ask if p - ask > th, NO at 1 - bid if bid - p > th; hold to settlement."""
    rows = []
    for th in ths:
        by, bn = (df[p_col] - df.ask) > th, (df.bid - df[p_col]) > th
        pnl = np.where(by, df.y - df.ask - kalshi_fee(df.ask),
                       np.where(bn, (1 - df.y) - (1 - df.bid) - kalshi_fee(df.bid), np.nan))
        n = int((~np.isnan(pnl)).sum())
        if n < 10:
            rows.append(dict(forecast=p_col, threshold=th, n_trades=n))
            continue
        m, lo, hi = cluster_ci(pnl, df.cluster)
        rows.append(dict(forecast=p_col, threshold=th, n_trades=n, pnl_per_contract=m, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def mids_at(df, offsets_h):
    """Kalshi mid at T - h hours (last candle with a two-sided book at or before that time)."""
    c = kalshi.load_candles(df.ticker)
    res = {h: [] for h in offsets_h}
    for r in df.itertuples():
        g = c.get(r.ticker)
        for h in offsets_h:
            if g is None:
                res[h].append(np.nan)
                continue
            q = g[(g.t <= r.T - pd.Timedelta(hours=h)) & (g.yes_bid_close >= 0.01) & (g.yes_ask_close <= 0.99)]
            q = q[q.t > r.T - pd.Timedelta(hours=h + 2)]  # quote at most 2 h stale
            res[h].append(np.nan if q.empty else (q.yes_bid_close.iat[-1] + q.yes_ask_close.iat[-1]) / 2)
    return pd.DataFrame({f"mid_m{h}h": v for h, v in res.items()}, index=df.index)


def main():
    pp = ROOT / "M3/cache/preds.pkl"
    mm = pd.read_pickle(pp if pp.exists() else ROOT / "M3/cache/matched.pkl")
    mm = mm.query(VALID).copy()
    o = load_odds()
    df = join_odds(mm, o)
    print(f"valid Kalshi events {len(mm)}; odds rows {len(o)}; joined {len(df)}; "
          f"winner disagreements dropped {df.attrs['n_winner_disagree']}")
    df["p_market"] = df.mid
    df["month"] = df.settle.dt.to_period("M").astype(str)
    df["cluster"] = df.odds_Tournament.astype(str) + "|" + df.odds_Date.dt.year.astype(str)
    df["spread_tercile"] = pd.qcut(df.vol_24h_pre.rank(method="first"), 3, labels=["thin", "mid", "liquid"])
    df = df[df.p_pin.notna()].reset_index(drop=True)

    model = "p_ensemble" if "p_ensemble" in df else None
    books = [c for c in ["p_pin", "p_bfe", "p_avg", "p_b365"] if df[c].notna().mean() > 0.9]
    cols = ["p_market"] + books + ([model] if model else [])
    full = df.dropna(subset=cols).reset_index(drop=True)

    # 1. accuracy on the common set
    s = scores(full, cols)
    s["kind"] = "all"
    seg = []
    for name, by in [("level", "level"), ("liquidity", "spread_tercile"), ("surface", "surface")]:
        for v, g in full.groupby(by, observed=True):
            if len(g) >= 100:
                t = scores(g, [c for c in cols if c != "p_market"])
                t["kind"], t["segment"] = name, v
                seg.append(t)
    pd.concat([s] + seg).to_csv(OUT / "scores.csv", index=False)

    # 2. encompassing (in-sample)
    enc = [encompass(full, ["p_market", "p_pin"])]
    if model:
        enc += [encompass(full, ["p_pin", model]), encompass(full, ["p_market", "p_pin", model])]
    pd.DataFrame(enc).to_csv(OUT / "encompassing.csv", index=False)

    # 3. out-of-sample stacks
    full["p_stack_km"] = rolling_stack(full, ["p_market", "p_pin"])
    stacks = ["p_stack_km"]
    if model:
        full["p_stack_kpm"] = rolling_stack(full, ["p_market", "p_pin", model])
        stacks.append("p_stack_kpm")
    st = full.dropna(subset=stacks)
    scores(st, ["p_pin"] + stacks).to_csv(OUT / "scores_stack.csv", index=False)

    # 4. taker at Kalshi's real quotes at T, using the bookmaker price as fair value
    tk = pd.concat([taker(full, c) for c in ["p_pin", "p_avg"] + ([model] if model else []) if c in full])
    tk.to_csv(OUT / "taker.csv", index=False)

    # 5. does Kalshi converge to Pinnacle over the last day?
    hz = mids_at(full, [24, 6, 1])
    full = pd.concat([full, hz], axis=1)
    rows = []
    for h in [24, 6, 1]:
        g = full.dropna(subset=[f"mid_m{h}h"])
        gap0 = g.p_pin - g[f"mid_m{h}h"]
        move = g.mid - g[f"mid_m{h}h"]
        slope = np.polyfit(gap0, move, 1)[0]
        boot = []
        rng = np.random.default_rng(0)
        codes, uniq = pd.factorize(g.cluster)
        for _ in range(1000):
            pick = np.isin(codes, rng.integers(0, len(uniq), len(uniq)))
            boot.append(np.polyfit(gap0[pick], move[pick], 1)[0])
        d, lo, hi = cluster_ci(logloss(g[f"mid_m{h}h"], g.y) - logloss(g.p_pin, g.y), g.cluster)
        rows.append(dict(horizon_h=h, n=len(g), mean_abs_gap_to_pin=gap0.abs().mean(),
                         mean_abs_gap_at_T=(g.p_pin - g.mid).abs().mean(),
                         drift_slope=slope, slope_lo=np.percentile(boot, 2.5), slope_hi=np.percentile(boot, 97.5),
                         d_logloss_kalshi_minus_pin=d, ci_lo=lo, ci_hi=hi))
    pd.DataFrame(rows).to_csv(OUT / "convergence.csv", index=False)

    full.drop(columns=[c for c in full.columns if full[c].dtype == object and c not in
                       ("event_ticker", "ticker", "player", "opponent", "level", "surface", "cluster")]) \
        .to_pickle(HERE / "cache_joined.pkl")
    for f in ["scores", "encompassing", "scores_stack", "taker", "convergence"]:
        print(f"\n== {f}\n", pd.read_csv(OUT / f"{f}.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
