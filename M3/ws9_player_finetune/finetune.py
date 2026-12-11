"""Per-player L2-SP fine-tuning on top of M3, following the plan fixed in README.md.

    python M3/ws9_player_finetune/finetune.py          # needs M3/cache/ws9_base.pkl (base.py)

Writes results/: val_grid.csv, kalshi_preds.csv.gz, tests.txt, notable.csv, stability.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
FEATS = ["one", "clay", "grass", "indoor", "bo5", "opp_lefty", "opp_tall", "opp_top20", "short_rest"]
LEVELS = {"G", "M", "500", "250", "F", "Q"}
MIN_MATCHES = 30
GUARD = pd.Timedelta(days=7)
LAMBDAS, HALF_LIVES = [1, 3, 10, 30, 100], [1, 2, 4, None]
NOTABLE = ["Novak Djokovic", "Carlos Alcaraz", "Jannik Sinner", "Daniil Medvedev", "Casper Ruud",
           "Stefanos Tsitsipas", "Sebastian Baez", "Tomas Martin Etcheverry", "Francisco Cerundolo",
           "Luciano Darderi", "Alexander Zverev", "Ben Shelton", "Jack Draper", "Hubert Hurkacz", "Reilly Opelka",
           "Taylor Fritz", "Adrian Mannarino", "Alex de Minaur", "Andrey Rublev", "Lorenzo Musetti",
           "Alexander Bublik", "Gael Monfils"]
EPS = 1e-6
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def lg(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-z))


def ll(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def side_x(f: pd.DataFrame, me: str) -> pd.DataFrame:
    """Features from player `me`'s side ('1' or '2') of a TML-oriented frame."""
    op = "2" if me == "1" else "1"
    rk = f[f"rank_{op}"]
    return pd.DataFrame({
        "one": 1.0, "clay": f.surf_Clay, "grass": f.surf_Grass, "indoor": f.indoor, "bo5": f.bo5,
        "opp_lefty": f[f"lefty_{op}"], "opp_tall": (f[f"ht_{op}"] >= 193).astype(float),
        "opp_top20": ((rk > 0) & (rk <= 20)).astype(float), "short_rest": (f[f"rest_{me}"] <= 1).astype(float),
    }, index=f.index).astype(float).fillna(0.0)


def long_history():
    f = pd.read_pickle(ROOT / "M3/cache/features.pkl")
    b = pd.read_pickle(ROOT / "M3/cache/ws9_base.pkl")[["match_key", "p_base"]]
    f = f.merge(b, on="match_key").dropna(subset=["p_base"])
    z = lg(f.p_base.values)
    rows = []
    for me, sgn in (("1", 1), ("2", -1)):
        x = side_x(f, me)
        d = pd.DataFrame({"player": f[f"p{me}"].values, "date": f.date.values, "match_key": f.match_key.values,
                          "off": sgn * z, "y": f.y.values if me == "1" else 1 - f.y.values})
        rows.append(pd.concat([d, x.reset_index(drop=True)], axis=1))
    return f, pd.concat(rows, ignore_index=True).sort_values("date")


def fit_delta(X, off, y, w, lam):
    k = X.shape[1]

    def obj(d):
        z = off + X @ d
        p = sig(z)
        nll = -(w * (y * np.log(np.clip(p, EPS, 1)) + (1 - y) * np.log(np.clip(1 - p, EPS, 1)))).sum()
        g = X.T @ (w * (p - y)) + 2 * lam * d
        return nll + lam * d @ d, g

    r = minimize(obj, np.zeros(k), jac=True, method="L-BFGS-B")
    d = r.x
    p = sig(off + X @ d)
    H = X.T @ (X * (w * p * (1 - p))[:, None]) + 2 * lam * np.eye(k)
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return d, se


def fit_all(L, cutoff, lam, hl, feats, start=None):
    """δ for every player with ≥ MIN_MATCHES matches dated before cutoff - GUARD."""
    h = L[L.date < cutoff - GUARD]
    if start is not None:
        h = h[h.date >= start]
    out = {}
    for pl, g in h.groupby("player", sort=False):
        if len(g) < MIN_MATCHES:
            continue
        age = (cutoff - g.date).dt.days.values / 365.25
        w = np.ones(len(g)) if hl is None else 0.5 ** (age / hl)
        d, se = fit_delta(g[feats].values, g.off.values, g.y.values.astype(float), w, lam)
        out[pl] = (d, se, len(g))
    return out


def adjust(f, deltas, feats):
    """Adjustment to logit P(p1 wins) = x1·δ_p1 − x2·δ_p2."""
    a = np.zeros(len(f))
    for me, sgn in (("1", 1), ("2", -1)):
        X = side_x(f, me)[feats].values
        D = np.array([deltas[p][0] if p in deltas else np.zeros(len(feats)) for p in f[f"p{me}"]])
        a += sgn * (X * D).sum(1)
    return a


def boot(x, n=4000, seed=0):
    x = np.asarray(x, float)
    b = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def boot_cluster(x, groups, n=4000, seed=0):
    x = np.asarray(x, float)
    g = pd.Series(x).groupby(np.asarray(groups))
    s, c = g.sum().values, g.size().values
    idx = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
    b = s[idx].sum(1) / c[idx].sum(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def lr_test(y, X0, a):
    m0 = LogisticRegression(penalty=None, max_iter=5000).fit(X0, y)
    X1 = np.c_[X0, a]
    m1 = LogisticRegression(penalty=None, max_iter=5000).fit(X1, y)
    l0 = -ll(m0.predict_proba(X0)[:, 1], y).sum()
    l1 = -ll(m1.predict_proba(X1)[:, 1], y).sum()
    stat = 2 * (l1 - l0)
    return m1.coef_.ravel()[-1], stat, chi2.sf(stat, 1)


# ------------------------------------------------------------------ steps
def validate(f, L):
    va = f[(f.date >= "2024-01-01") & (f.date < "2025-01-01") & f.level.isin(LEVELS)]
    y = va.y.values
    zb = lg(va.p_base.values)
    base_ll = ll(sig(zb), y).mean()
    rows = []
    cut = pd.Timestamp("2024-01-01")
    for feats_name, feats in (("level", ["one"]), ("all", FEATS)):
        Lf = L[["player", "date", "off", "y"] + feats]
        for hl in HALF_LIVES:
            for lam in LAMBDAS:
                D = fit_all(Lf, cut, lam, hl, feats)
                p = sig(zb + adjust(va, D, feats))
                dl = ll(p, y) - ll(sig(zb), y)
                m, lo, hi = boot(dl)
                rows.append(dict(features=feats_name, half_life=hl, lam=lam, n_players=len(D), n=len(va),
                                 base_ll=base_ll, ft_ll=ll(p, y).mean(), delta=m, lo=lo, hi=hi))
                log(f"val {feats_name:5s} hl={hl} lam={lam:>3}: Δ {m:+.5f} [{lo:+.5f}, {hi:+.5f}]")
    g = pd.DataFrame(rows)
    g.to_csv(OUT / "val_grid.csv", index=False)
    return g, g.loc[g.ft_ll.idxmin()]


def kalshi(L, best):
    feats = ["one"] if best.features == "level" else FEATS
    hl = None if pd.isna(best.half_life) else float(best.half_life)
    k = pd.read_pickle(ROOT / "M3/cache/preds.pkl").copy()
    k["month"] = k.settle.dt.to_period("M").dt.to_timestamp()
    zb1 = lg(np.where(k.yes_is_p1, k.p_ensemble, 1 - k.p_ensemble))  # logit P(p1 wins)
    adj = np.zeros(len(k))
    Lf = L[["player", "date", "off", "y"] + feats]
    for m, idx in k.groupby("month").groups.items():
        D = fit_all(Lf, pd.Timestamp(m), float(best.lam), hl, feats)
        adj[k.index.get_indexer(idx)] = adjust(k.loc[idx], D, feats)
        log(f"kalshi refit {pd.Timestamp(m):%Y-%m}: {len(D)} players, {len(idx)} events")
    sgn = np.where(k.yes_is_p1, 1, -1)
    k["p_m3"] = k.p_ensemble
    k["adj_yes"] = sgn * adj
    k["p_ft"] = sig(lg(k.p_m3.values) + k.adj_yes.values)
    keep = ["event_ticker", "settle", "p1", "p2", "yes_is_p1", "y", "mid", "p_m3", "adj_yes", "p_ft"]
    k[keep].to_csv(OUT / "kalshi_preds.csv.gz", index=False)
    return k


def tests(k):
    y = k.y.values.astype(float)
    dl = ll(k.p_ft.values, y) - ll(k.p_m3.values, y)
    yes_player = np.where(k.yes_is_p1, k.p1, k.p2)
    t1 = boot(dl)
    t1p = boot_cluster(dl, yes_player)
    nz = np.abs(k.adj_yes.values) > 1e-9
    log(f"\n== Test 1: fine-tuned vs M3 on all Kalshi events (n = {len(k)}; adjusted {nz.sum()}) ==")
    log(f"M3 {ll(k.p_m3, y).mean():.4f}, fine-tuned {ll(k.p_ft, y).mean():.4f}")
    log(f"Δ log-loss {t1[0]:+.5f} [{t1[1]:+.5f}, {t1[2]:+.5f}] (events); [{t1p[1]:+.5f}, {t1p[2]:+.5f}] (players)")
    log(f"adjustment size: median |adj| {np.median(np.abs(k.adj_yes)):.3f} logit, 90th pct {np.percentile(np.abs(k.adj_yes), 90):.3f}")

    s = k[k.mid.notna() & (k.mid > 0) & (k.mid < 1)]
    ys = s.y.values.astype(float)
    X0 = np.c_[lg(s.mid.values), lg(s.p_m3.values)]
    coef, stat, p = lr_test(ys, X0, s.adj_yes.values)
    log(f"\n== Test 2: does the adjustment add to market + M3? (n = {len(s)}) ==")
    log(f"Kalshi mid {ll(s.mid, ys).mean():.4f}, M3 {ll(s.p_m3, ys).mean():.4f}, fine-tuned {ll(s.p_ft, ys).mean():.4f}")
    log(f"LR test: adjustment coefficient {coef:+.3f}, LR = {stat:.2f}, p = {p:.4f} (Bonferroni α = 0.025)")
    tr = (s.settle < "2026-03-01").values
    te = ~tr
    Xa = np.c_[X0, s.adj_yes.values]
    m0 = LogisticRegression(penalty=None, max_iter=5000).fit(X0[tr], ys[tr])
    m1 = LogisticRegression(penalty=None, max_iter=5000).fit(Xa[tr], ys[tr])
    d2 = ll(m1.predict_proba(Xa[te])[:, 1], ys[te]) - ll(m0.predict_proba(X0[te])[:, 1], ys[te])
    b2 = boot(d2)
    log(f"time-split blend (fit < 2026-03-01, n = {tr.sum()}; scored after, n = {te.sum()}): "
        f"Δ vs market + M3 {b2[0]:+.5f} [{b2[1]:+.5f}, {b2[2]:+.5f}]")
    return s


def notable(L, k, best):
    feats = ["one"] if best.features == "level" else FEATS
    hl = None if pd.isna(best.half_life) else float(best.half_life)
    D = fit_all(L[["player", "date", "off", "y"] + feats], pd.Timestamp("2026-06-01"), float(best.lam), hl, feats)
    y = k.y.values.astype(float)
    rows = []
    for n in NOTABLE:
        r = dict(player=n)
        if n in D:
            d, se, nm = D[n]
            r["history_n"] = nm
            for c, v, e in zip(feats, d, se):
                r[c] = v
                r[f"{c}_se"] = e
        m = ((k.p1 == n) | (k.p2 == n)).values
        r["kalshi_n"] = int(m.sum())
        if m.sum():
            r["d_vs_m3"] = float((ll(k.p_ft[m], y[m]) - ll(k.p_m3[m], y[m])).mean())
            v = m & k.mid.notna().values
            r["ft_minus_kalshi"] = float((ll(k.p_ft[v], y[v]) - ll(k.mid[v], y[v])).mean())
            r["m3_minus_kalshi"] = float((ll(k.p_m3[v], y[v]) - ll(k.mid[v], y[v])).mean())
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "notable.csv", index=False)
    return t


def stability(L, best):
    """δ (all nine features, no decay) on 2019-2022 vs 2023-2026, players with ≥ 100 matches in each half."""
    lam = float(best.lam)
    a = fit_all(L, pd.Timestamp("2023-01-08"), lam, None, FEATS)
    b = fit_all(L, pd.Timestamp("2026-12-08"), lam, None, FEATS, start=pd.Timestamp("2023-01-01"))
    pl = [p for p in a if p in b and a[p][2] >= 100 and b[p][2] >= 100]
    rows = []
    for j, c in enumerate(FEATS):
        x = np.array([a[p][0][j] for p in pl])
        z = np.array([b[p][0][j] for p in pl])
        rows.append(dict(feature=c, n_players=len(pl), corr=np.corrcoef(x, z)[0, 1],
                         sd_early=x.std(), sd_late=z.std()))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "stability.csv", index=False)
    return t


def main():
    f, L = long_history()
    log(f"history: {len(f)} matches with OOS base; {L.player.nunique()} players")
    g, best = validate(f, L)
    log(f"\nchosen on 2024: features={best.features}, half_life={best.half_life}, lam={best.lam}, "
        f"Δ {best.delta:+.5f} [{best.lo:+.5f}, {best.hi:+.5f}]")
    k = kalshi(L, best)
    tests(k)
    t = notable(L, k, best)
    log("\n== notable players (exploratory) ==\n" + t.round(3).to_string(index=False))
    st = stability(L, best)
    log("\n== stability of each pattern: 2019-22 vs 2023-26 ==\n" + st.round(3).to_string(index=False))
    (OUT / "log.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
