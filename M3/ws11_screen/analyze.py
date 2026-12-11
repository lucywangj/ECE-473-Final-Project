"""WS11 stage 1: test the 12 pre-registered features against the bookmaker price (PROTOCOL.md).

    python M3/ws11_screen/analyze.py        # needs cache/sample.pkl from build.py
    python M3/ws11_screen/analyze.py 2001   # extension: cache/sample_2001.pkl -> results/ext2001/
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
RNG = np.random.default_rng(0)
B = 1000
THETAS = [0.0, 0.02, 0.05]
# (key, label, kind, column or pair stem, sample filter, expected sign)
TESTS = [
    ("1", "goal just reached (rank milestone <= 28 d)", "oriented", "mile", lambda d: d.date.dt.year >= 2005, "-"),
    ("2", "chasing a Slam entry cutoff", "oriented", "chase", None, "+"),
    ("3", "layoff rust (first events back)", "oriented", "lay", None, "-"),
    ("4a", "qualifier", "oriented", "q", None, "+"),
    ("4b", "lucky loser", "oriented", "ll", None, "+"),
    ("5a", "matchup residual vs lefties", "oriented", "resL", None, "+"),
    ("5b", "matchup residual vs big servers", "oriented", "resB", None, "+"),
    ("6", "compatriots", "shrink", "compat", None, "-"),
    ("7", "letdown after a peak", "oriented", "down", None, "-"),
    ("8a", "altitude venue >= 1000 m", "shrink", "alt_venue", None, "+/-"),
    ("8b", "acclimatised at altitude", "oriented", "accl", lambda d: d.alt_venue == 1, "+"),
    ("9", "air quality (PM2.5, z)", "shrink", "pm25_z", lambda d: d.pm25.notna(), "-"),
]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit(X, y, iters=30):
    """logistic regression without intercept, Newton's method."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sigmoid(X @ b)
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-8 * np.eye(len(b))
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-9:
            break
    return b


def column(d, kind, stem):
    if kind == "oriented":
        return (d[stem + "1"] - d[stem + "2"]).to_numpy(float)
    return d[stem].to_numpy(float) * d.lp.to_numpy()


class Clusters:
    def __init__(self, keys):
        u, inv = np.unique(keys, return_inverse=True)
        self.n, self.idx = len(u), [np.flatnonzero(inv == k) for k in range(len(u))]

    def sample(self):
        return np.concatenate([self.idx[k] for k in RNG.integers(0, self.n, self.n)])


def series_group(s):
    s = str(s)
    if s == "Grand Slam":
        return "GS"
    if "Cup" in s or "Finals" in s:
        return "Finals"
    if "Masters" in s:
        return "M1000"
    if "500" in s or "Gold" in s:
        return "500"
    return "250"


def test_one(d, kind, stem, per_series=False):
    x = column(d, kind, stem)
    if per_series:
        g = d.series_group.to_numpy()
        base = np.column_stack([d.lp.to_numpy() * (g == k) for k in np.unique(g)])
    else:
        base = d.lp.to_numpy()[:, None]
    X, y = np.column_stack([base, x]), d.y.to_numpy()
    est = fit(X, y)[-1]
    cl = Clusters(d.edition.to_numpy())
    boot = np.array([fit(X[ii], y[ii])[-1] for ii in (cl.sample() for _ in range(B))])
    se = boot.std()
    nz = int((x != 0).sum())
    return dict(n=len(d), n_active=nz, c=est, se=se, ci_lo=np.percentile(boot, 2.5),
                ci_hi=np.percentile(boot, 97.5), p=2 * norm.sf(abs(est) / se) if se > 0 else np.nan)


def bh(p, q=0.10):
    p = np.asarray(p)
    order = np.argsort(p)
    m = len(p)
    passed = p[order] <= q * np.arange(1, m + 1) / m
    k = np.flatnonzero(passed).max() + 1 if passed.any() else 0
    out = np.zeros(m, bool)
    out[order[:k]] = True
    return out


def all_columns(d):
    cols = []
    for key, _, kind, stem, filt, _ in TESTS:
        x = column(d, kind, stem)
        if filt is not None:
            x = np.where(filt(d).to_numpy(), x, 0.0)
        cols.append(np.nan_to_num(x))
    return np.column_stack(cols)


def rolling(d, Xf, y):
    """fit on earlier years, predict the next year (2010+): recalibrated price vs price + features."""
    lp = d.lp.to_numpy()[:, None]
    yr = d.date.dt.year.to_numpy()
    q0, q1 = np.full(len(d), np.nan), np.full(len(d), np.nan)
    for Y in range(2010, yr.max() + 1):
        tr, te = yr < Y, yr == Y
        q0[te] = sigmoid(lp[te] @ fit(lp[tr], y[tr]))
        X1 = np.column_stack([lp, Xf])
        q1[te] = sigmoid(X1[te] @ fit(X1[tr], y[tr]))
    return q0, q1


def betting(d, q, label):
    rows = []
    o1, o2, y = d.Odd_1.to_numpy(), d.Odd_2.to_numpy(), d.y.to_numpy()
    cl = Clusters(d.edition.to_numpy())
    for th in THETAS:
        e1, e2 = q * o1 - 1, (1 - q) * o2 - 1
        b1 = (e1 > th) & (e1 >= e2)
        b2 = (e2 > th) & ~b1
        prof = np.where(b1, np.where(y == 1, o1 - 1, -1.0), 0.0) + np.where(b2, np.where(y == 0, o2 - 1, -1.0), 0.0)
        bet = (b1 | b2).astype(float)
        n = bet.sum()
        if n == 0:
            rows.append(dict(model=label, theta=th, bets=0))
            continue
        bs = []
        for _ in range(B):
            ii = cl.sample()
            nb = bet[ii].sum()
            bs.append(prof[ii].sum() / nb if nb else np.nan)
        rows.append(dict(model=label, theta=th, bets=int(n), roi=prof.sum() / n,
                         ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5)))
    return rows


def main(first_year=2003):
    global OUT
    if first_year != 2003:
        OUT = HERE / f"results/ext{first_year}"
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / "analyze_log.txt", "w", encoding="utf-8")

    def say(*a):
        print(*a)
        print(*a, file=log, flush=True)

    d = pd.read_pickle(HERE / ("cache/sample.pkl" if first_year == 2003 else f"cache/sample_{first_year}.pkl"))
    d = d[d.date.dt.year >= first_year].reset_index(drop=True)
    d["lp"] = logit(d.p.to_numpy())
    d["series_group"] = d.Series.map(series_group)
    pm = d.pm25
    d["pm25_z"] = ((pm - pm.mean()) / pm.std()).fillna(0)
    say(f"sample: {len(d)} matches, {d.edition.nunique()} editions, {d.date.min().date()} to {d.date.max().date()}")
    say("price slope b:", round(fit(d.lp.to_numpy()[:, None], d.y.to_numpy())[0], 3),
        "| series groups:", d.series_group.value_counts().to_dict())

    rows = []
    for key, label, kind, stem, filt, sign in TESTS:
        s = d[filt(d)] if filt is not None else d
        r = test_one(s, kind, stem)
        rows.append(dict(test=key, idea=label, type=kind, expected=sign, **r))
        say(f"  {key:>3} {label:<45} n={r['n']:>6} active={r['n_active']:>6} c={r['c']:+.4f} "
            f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] p={r['p']:.4f}")
    res = pd.DataFrame(rows)
    res["bh_pass"] = bh(res.p.fillna(1).to_numpy())
    say("\n== STAGE 1 (Benjamini-Hochberg, q = 0.10, 12 tests)")
    say(res.round(4).to_string(index=False))

    # joint likelihood-ratio test, all 12 features
    Xf, y = all_columns(d), d.y.to_numpy()
    lp = d.lp.to_numpy()[:, None]
    b0, b1 = fit(lp, y), fit(np.column_stack([lp, Xf]), y)
    lr = 2 * (ll(sigmoid(lp @ b0), y).sum() - ll(sigmoid(np.column_stack([lp, Xf]) @ b1), y).sum())
    say(f"\njoint LR test, all 12 features: chi2 = {lr:.2f}, df = 12, p = {chi2.sf(lr, 12):.4f} (not cluster-robust)")

    # out of sample + betting
    oos, bets = [], []
    models = {"all 12": Xf}
    for i, r in res[res.bh_pass].iterrows():
        models[f"survivor {r.test}"] = Xf[:, [i]]
    q0 = None
    for name, X in models.items():
        q0, q1 = rolling(d, X, y)
        m = ~np.isnan(q1)
        dm = d[m]
        gain = ll(q0[m], y[m]) - ll(q1[m], y[m])
        cl = Clusters(dm.edition.to_numpy())
        bs = [gain[ii].mean() for ii in (cl.sample() for _ in range(B))]
        oos.append(dict(model=name, n=int(m.sum()), gain_per_match=gain.mean(),
                        ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
        bets += betting(dm, q1[m], name)
    m = ~np.isnan(q0)
    bets += betting(d[m], q0[m], "recalibrated price only")
    oos, bets = pd.DataFrame(oos), pd.DataFrame(bets)
    say("\n== OUT OF SAMPLE (rolling by year, 2010+): log-loss gain per match vs recalibrated price")
    say(oos.round(5).to_string(index=False))
    say("\n== BETTING at the quoted odds (1-unit stakes)")
    say(bets.round(4).to_string(index=False))

    # robustness
    rob = []
    r = test_one(d[d.date.dt.year >= 2007], "oriented", "lay")
    rob.append(dict(check="3 layoff, 2007+ (qualifying data present)", **r))
    for key, label, kind, stem, filt, _ in TESTS:
        if kind != "oriented":
            continue
        s = d[filt(d)] if filt is not None else d
        if s.series_group.nunique() < 2:
            continue
        rob.append(dict(check=f"{key} per-Series slopes", **test_one(s, kind, stem, per_series=True)))
    rob = pd.DataFrame(rob)
    say("\n== ROBUSTNESS")
    say(rob.round(4).to_string(index=False))

    res.to_csv(OUT / "stage1.csv", index=False)
    oos.to_csv(OUT / "oos.csv", index=False)
    bets.to_csv(OUT / "betting.csv", index=False)
    rob.to_csv(OUT / "robustness.csv", index=False)
    log.close()


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2003)
