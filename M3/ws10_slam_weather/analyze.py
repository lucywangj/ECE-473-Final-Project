"""WS10: do bookmakers price Slam weather? Tests fixed in PROTOCOL.md.

    python M3/ws10_slam_weather/fetch_weather.py   # first
    python M3/ws10_slam_weather/analyze.py         # -> results/*.csv, results/analyze_log.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results"
RNG = np.random.default_rng(0)
B = 2000
VENUES = ["Australian Open", "French Open", "Wimbledon", "US Open"]
PRIMARY = {"H": "app_max", "W": "wind_mean", "G": "gust_max", "R": "rh_mean"}
ROOF_FROM = {"Australian Open": 2003, "Wimbledon": 2009, "US Open": 2016, "French Open": 2020}
THETAS = [0.0, 0.02, 0.05]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit(X, y, iters=25):
    """logistic regression without intercept, Newton's method."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sigmoid(X @ b)
        g = X.T @ (y - p)
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(len(b))
        step = np.linalg.solve(H, g)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def load():
    d = pd.read_csv(ROOT / "data/odds/raw/kaggle_atp_tennis.csv")
    d = d[(d.Series == "Grand Slam") & (d.Date >= "2003") & (d.Odd_1 > 1) & (d.Odd_2 > 1)].copy()
    d["date"] = pd.to_datetime(d.Date)
    d["year"] = d.date.dt.year
    d["venue"] = d.Tournament
    i1, i2 = 1 / d.Odd_1, 1 / d.Odd_2
    d["p"] = i1 / (i1 + i2)
    d["y"] = (d.Winner == d.Player_1).astype(float)
    w = pd.read_csv(ROOT / "data/weather/slams_daily.csv", parse_dates=["date"])
    d = d.merge(w, on=["venue", "date"], how="left", validate="many_to_one")
    assert d.app_max.notna().all()
    d["day"] = d.venue + " " + d.Date
    d["edition"] = d.venue + " " + d.year.astype(str)
    d["early"] = d.Round.isin(["1st Round", "2nd Round"]).astype(float)
    d["roof_era"] = (d.year >= d.venue.map(ROOF_FROM)).astype(float)
    d["lp"] = logit(d.p.to_numpy())
    return d.reset_index(drop=True)


def design(d, terms):
    """columns: per-venue price slopes, then each extra term (already multiplied by logit(p))."""
    base = np.column_stack([(d.venue == v).to_numpy() * d.lp.to_numpy() for v in VENUES])
    keep = base.any(axis=0)
    return np.column_stack([base[:, keep]] + [t for t in terms]) if terms else base[:, keep]


def zs(x):
    return (x - x.mean()) / x.std()


class Clusters:
    def __init__(self, keys):
        u, inv = np.unique(keys, return_inverse=True)
        self.u, self.idx = u, [np.flatnonzero(inv == k) for k in range(len(u))]

    def sample(self):
        return np.concatenate([self.idx[k] for k in RNG.integers(0, len(self.u), len(self.u))])


def coef_test(d, terms, names, label, B=B):
    """fit, then cluster-bootstrap (match days) the extra-term coefficients."""
    X, y = design(d, terms), d.y.to_numpy()
    k = len(terms)
    est = fit(X, y)[-k:]
    cl = Clusters(d.day.to_numpy())
    boot = np.array([fit(X[ii], y[ii])[-k:] for ii in (cl.sample() for _ in range(B))])
    rows = []
    for j, nm in enumerate(names):
        se = boot[:, j].std()
        rows.append(dict(test=label, term=nm, n=len(d), n_days=len(cl.u), d=est[j], se=se,
                         ci_lo=np.percentile(boot[:, j], 2.5), ci_hi=np.percentile(boot[:, j], 97.5),
                         p=2 * norm.sf(abs(est[j]) / se)))
    return rows


def loeo(d, terms):
    """leave-one-edition-out predictions: recalibrated price only, and price + terms."""
    X0, X1, y = design(d, []), design(d, terms), d.y.to_numpy()
    q0, q1 = np.empty(len(d)), np.empty(len(d))
    ed = d.edition.to_numpy()
    for e in np.unique(ed):
        tr, te = ed != e, ed == e
        q0[te] = sigmoid(X0[te] @ fit(X0[tr], y[tr]))
        q1[te] = sigmoid(X1[te] @ fit(X1[tr], y[tr]))
    return q0, q1


def boot_ci(per_row, d, agg=np.mean, B=B):
    cl = Clusters(d.day.to_numpy())
    bs = [agg(per_row[ii]) for ii in (cl.sample() for _ in range(B))]
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def betting(d, q, label):
    rows = []
    o1, o2, y = d.Odd_1.to_numpy(), d.Odd_2.to_numpy(), d.y.to_numpy()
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
        cl = Clusters(d.day.to_numpy())
        bs = []
        for _ in range(B):
            ii = cl.sample()
            nb = bet[ii].sum()
            bs.append(prof[ii].sum() / nb if nb else np.nan)
        rows.append(dict(model=label, theta=th, bets=int(n), roi=prof.sum() / n,
                         ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5)))
    return rows


def terciles(d, col, by_venue_terciles=True):
    p, y = d.p.to_numpy(), d.y.to_numpy()
    fav_p, fav_y = np.maximum(p, 1 - p), np.where(p >= 0.5, y, 1 - y)
    rank = d.groupby("venue")[col].rank(pct=True) if by_venue_terciles else d[col].rank(pct=True)
    t = np.where(rank <= 1 / 3, "low", np.where(rank <= 2 / 3, "mid", "high"))
    rows = []
    for lab in ["low", "mid", "high"]:
        g = t == lab
        sub = d[g]
        r = fav_y[g] - fav_p[g]
        lo, hi = boot_ci(r, sub, B=1000)
        rows.append(dict(weather=col, tercile=lab, n=int(g.sum()), mean_value=sub[col].mean(),
                         fav_price=fav_p[g].mean(), fav_win=fav_y[g].mean(), win_minus_price=r.mean(),
                         ci_lo=lo, ci_hi=hi))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    log = open(OUT / "analyze_log.txt", "w", encoding="utf-8")

    def say(*a):
        print(*a)
        print(*a, file=log, flush=True)

    d = load()
    lp = d.lp.to_numpy()
    say(f"sample: {len(d)} matches, {d.day.nunique()} match days, {d.edition.nunique()} editions, "
        f"{d.year.min()}-{d.year.max()}")
    say("market log-loss:", round(ll(d.p, d.y).mean(), 4), "| favourite win rate:",
        round(np.where(d.p >= .5, d.y, 1 - d.y).mean(), 3), "vs price", round(np.maximum(d.p, 1 - d.p).mean(), 3))
    say("venue price slopes:", dict(zip(VENUES, fit(design(d, []), d.y.to_numpy()).round(3))))

    # ---- primary
    prim = []
    for key, col in PRIMARY.items():
        prim += coef_test(d, [zs(d[col].to_numpy()) * lp], [col], f"primary {key}")
    prim = pd.DataFrame(prim)
    prim["bonferroni_sig"] = prim.p < 0.05 / 4
    say("\n== PRIMARY (d < 0: more random than priced when the variable is high; alpha = 0.0125)")
    say(prim.round(4).to_string(index=False))

    # ---- out of sample + betting
    oos, bets = [], []
    combos = {**{k: [c] for k, c in PRIMARY.items()}, "all4": list(PRIMARY.values())}
    q0 = None
    for key, cols in combos.items():
        q0, q1 = loeo(d, [zs(d[c].to_numpy()) * lp for c in cols])
        gain = ll(q0, d.y.to_numpy()) - ll(q1, d.y.to_numpy())
        lo, hi = boot_ci(gain, d)
        oos.append(dict(model=key, gain_per_match=gain.mean(), ci_lo=lo, ci_hi=hi))
        bets += betting(d, q1, key)
    bets += betting(d, q0, "recalibrated price only")
    oos, bets = pd.DataFrame(oos), pd.DataFrame(bets)
    say("\n== OUT OF SAMPLE (leave one edition out): log-loss gain per match vs recalibrated price (> 0 = weather helps)")
    say(oos.round(5).to_string(index=False))
    say("\n== BETTING at the quoted odds on held-out editions (1-unit stakes)")
    say(bets.round(4).to_string(index=False))

    # ---- secondary / exploratory
    sec = []
    for v in VENUES:
        s = d[d.venue == v]
        for col in PRIMARY.values():
            sec += coef_test(s, [zs(s[col].to_numpy()) * s.lp.to_numpy()], [col], f"S1 venue: {v}", B=1000)
    hot = (d.app_max >= 35).astype(float).to_numpy()
    say(f"\nextreme-heat days (apparent max >= 35 C): {d[hot == 1].day.nunique()} days, {int(hot.sum())} matches, "
        f"by venue {d[hot == 1].groupby('venue').day.nunique().to_dict()}")
    sec += coef_test(d, [hot * lp], ["app_max >= 35"], "S3 extreme heat")
    zh = zs(d.app_max.to_numpy())
    e = d.early.to_numpy()
    sec += coef_test(d, [zh * lp * e, zh * lp * (1 - e)], ["heat x R1-R2", "heat x R3+"], "S4 heat x round")
    r = d.roof_era.to_numpy()
    nonao = d[d.venue != "Australian Open"]
    zn = zs(nonao.app_max.to_numpy())
    rn = nonao.roof_era.to_numpy()
    sec += coef_test(nonao, [zn * nonao.lp.to_numpy() * (1 - rn), zn * nonao.lp.to_numpy() * rn],
                     ["heat, no main roof", "heat, main roof"], "S5 heat x roof era (excl. AO)")
    rain = (d.rain_sum > 1).astype(float).to_numpy()
    sec += coef_test(d, [rain * lp], ["rain > 1 mm"], "S6 rain")
    per = pd.cut(d.year, [2002, 2010, 2018, 2026], labels=["2003-10", "2011-18", "2019-26"]).astype(str).to_numpy()
    for col in ["app_max", "wind_mean"]:
        z = zs(d[col].to_numpy())
        sec += coef_test(d, [z * lp * (per == k) for k in ["2003-10", "2011-18", "2019-26"]],
                         [f"{col} {k}" for k in ["2003-10", "2011-18", "2019-26"]], f"S7 trend {col}")
    sec = pd.DataFrame(sec)
    say("\n== SECONDARY / EXPLORATORY (uncorrected)")
    say(sec.round(4).to_string(index=False))

    terc = []
    for col in PRIMARY.values():
        terc += terciles(d, col)
    terc = pd.DataFrame(terc)
    say("\n== S2 favourite's win rate minus price, by within-venue tercile")
    say(terc.round(3).to_string(index=False))

    prim.to_csv(OUT / "primary.csv", index=False)
    oos.to_csv(OUT / "oos.csv", index=False)
    bets.to_csv(OUT / "betting.csv", index=False)
    sec.to_csv(OUT / "secondary.csv", index=False)
    terc.to_csv(OUT / "terciles.csv", index=False)
    log.close()


if __name__ == "__main__":
    main()
