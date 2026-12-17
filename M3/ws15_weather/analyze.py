"""WS15: does the betting market price Melbourne weather correctly at the 2026 Australian Open?

Samples
* poly:   every Polymarket AO singles moneyline (men's + women's, qualifying included). Price at
          D = scheduled start - 15 min, last trade at or before D - 1 min, at most 60 min old.
* kalshi: the M3 Kalshi ATP AO matches (quote <= 120 min old), price = mid at T. These have the
          TennisMyLife player features, used for the player x weather interactions.

Weather (data/weather/melbourne_2026.csv) is averaged over the match window [start, start + 2 h].
Primary features use the forecast issued ~24 h earlier (known before the match); observed weather
is reported as a check.

Main test (orientation-free): logistic  y ~ b * logit(p) + d * z * logit(p),  z = standardized
weather. d < 0 means prices should be pulled toward 50/50 when z is high, i.e. the market
under-prices the extra randomness. CIs: cluster bootstrap over match days.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3/ws12_odds"))
sys.path.insert(0, str(ROOT / "M3/ws13_thin"))

OUT = HERE / "results"
RNG = np.random.default_rng(0)
WEATHER = ["apparent_temperature", "temperature_2m", "wind_speed_10m", "wind_gusts_10m",
           "relative_humidity_2m", "shortwave_radiation"]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def weather_window(w, start, end):
    """mean hourly weather over the match, [start, end], for observed and forecast columns."""
    rows = [w.loc[a.floor("h"):max(b, a + pd.Timedelta(hours=1)).floor("h")].mean() for a, b in zip(start, end)]
    return pd.DataFrame(rows, index=start.index)


def load_path(token):
    f = HERE / "cache/history" / f"{token}.json"
    h = json.loads(f.read_text()) if f.exists() else []
    if not h:
        return None
    s = pd.Series([x["p"] for x in h], index=pd.to_datetime([x["t"] for x in h], unit="s"))
    s = s[~s.index.duplicated(keep="last")].sort_index()
    moved = (s != 0.5).to_numpy()  # drop the flat 0.5 placeholder before the book forms
    return s.iloc[moved.argmax():] if moved.any() else None


def poly_sample():
    """Polymarket men's AO markets joined to TennisMyLife (main draw + qualifying; juniors drop out).
    Polymarket's listed start is a placeholder for AO matches, so the match is located from the
    price path instead: end = first minute after which the price stays locked at the winner
    (>= 0.97), start = end - TML match minutes. Price at T = start - 15 min, as in M3."""
    import join as J  # ws13 Polymarket <-> TML join
    J.LEVELS = ("G", "Q")
    f = pd.read_pickle(ROOT / "M3/cache/features.pkl")
    f = f[f.tourney.astype(str).str.contains("Australian") & (f.date >= "2026-01-01")].copy()
    # TML dates every qualifying match on the last qualifying day; widen the join's date window
    f.loc[f.level == "Q", "tourney_start"] -= pd.Timedelta(days=6)
    pm = pd.read_csv(HERE / "cache/ao_markets.csv", dtype={"token0": str, "token1": str})
    m = J.join(f, pm[pm.title.str.contains("Men's")].reset_index(drop=True))
    m = m[m.y.isin([0, 1]) & (m.y == m.y_tml)].copy()
    rec = []
    for r in m.itertuples():
        p = load_path(r.pm_token0)
        if p is None:
            rec.append((pd.NaT, np.nan, np.nan))
            continue
        win = p if r.y == 1 else 1 - p
        unlocked = np.flatnonzero((win < 0.97).to_numpy())
        if len(unlocked) == 0 or unlocked[-1] + 1 >= len(win):
            rec.append((pd.NaT, np.nan, np.nan))
            continue
        end = win.index[unlocked[-1] + 1]
        T = end - pd.Timedelta(minutes=r.minutes) - pd.Timedelta(minutes=15)
        q = p[p.index <= T - pd.Timedelta(minutes=1)]
        fresh = (not q.empty) and T - q.index[-1] <= pd.Timedelta(minutes=60)
        pre = p[(p.index > T - pd.Timedelta(minutes=30)) & (p.index <= T)]
        rec.append((end, q.iat[-1] if fresh else np.nan, pre.diff().abs().sum() if len(pre) > 1 else 0.0))
    m[["end", "p", "path_pre30"]] = pd.DataFrame(rec, index=m.index)
    m = m[m.p.between(0.01, 0.99)].copy()
    m["start"] = m.end - pd.to_timedelta(m.minutes, unit="m")
    m["tour"] = "ATP"
    m["qual"] = m.level == "Q"
    s = np.where(m.yes_is_p1, 1, -1)
    m["x_srv"], m["x_age"], m["x_elo"] = s * m.d_srv, s * m.d_age, s * m.d_elo
    return m


def kalshi_sample():
    d = pd.read_pickle(ROOT / "M3/cache/preds.pkl")
    d = d[d.tourney.astype(str).str.contains("Australian") & (d.quote_age_min <= 120)].copy()
    d["p"] = d.mid
    d["y"] = d.y_kalshi
    d["start"] = d["T"] + pd.Timedelta(minutes=15)
    d["end"] = d.start + pd.to_timedelta(d.minutes, unit="m")
    d["tour"] = "ATP"
    d["qual"] = d.level == "Q"
    s = np.where(d.yes_is_p1, 1, -1)  # orient player features to the YES player
    d["x_srv"] = s * d.d_srv
    d["x_age"] = s * d.d_age
    d["x_elo"] = s * d.d_elo
    return d


def fit(X, y):
    """logistic regression without intercept (the problem is symmetric in the two players)."""
    def f(b):
        return ll(1 / (1 + np.exp(-X @ b)), y).sum()
    return minimize(f, np.r_[1.0, np.zeros(X.shape[1] - 1)], method="BFGS").x


def interaction_test(d, zcol, extra=None, B=1000):
    """y ~ b logit(p) + d (z * term); term = logit(p) by default (shrink/expand the price)."""
    z = ((d[zcol] - d[zcol].mean()) / d[zcol].std()).to_numpy()
    term = d[extra].to_numpy() if extra else logit(d.p.to_numpy())
    X = np.c_[logit(d.p.to_numpy()), z * term]
    y = d.y.to_numpy().astype(float)
    est = fit(X, y)
    days = d.day.to_numpy()
    u = np.unique(days)
    idx = {k: np.flatnonzero(days == k) for k in u}
    boot = []
    for _ in range(B):
        ii = np.concatenate([idx[k] for k in RNG.choice(u, len(u))])
        boot.append(fit(X[ii], y[ii]))
    boot = np.array(boot)
    # leave-one-day-out: does the weather term improve log-loss out of sample vs a recalibrated price?
    gain = []
    for k in u:
        tr, te = days != k, days == k
        b1 = fit(X[tr][:, :1], y[tr])
        b2 = fit(X[tr], y[tr])
        p1 = 1 / (1 + np.exp(-X[te][:, :1] @ b1))
        p2 = 1 / (1 + np.exp(-X[te] @ b2))
        gain.append((ll(p1, y[te]) - ll(p2, y[te])).sum())
    lo, hi = np.percentile(boot[:, 1], [2.5, 97.5])
    return dict(weather=zcol, term=extra or "logit(p)", n=len(d), n_days=len(u),
                b_price=est[0], d_interaction=est[1], ci_lo=lo, ci_hi=hi,
                share_boot_below_0=(boot[:, 1] < 0).mean(),
                oos_logloss_gain_per_match=np.sum(gain) / len(d))


def tercile_table(d, zcol):
    """favorite's win rate minus its price, by weather tercile (CI: cluster bootstrap by day)."""
    p, y = d.p.to_numpy(), d.y.to_numpy().astype(float)
    fav_p = np.maximum(p, 1 - p)
    fav_y = np.where(p >= 0.5, y, 1 - y)
    t = pd.qcut(d[zcol].rank(method="first"), 3, labels=["low", "mid", "high"]).to_numpy()
    days_all = d.day.to_numpy()
    rows = []
    for lab in ["low", "mid", "high"]:
        g = t == lab
        r, days = fav_y[g] - fav_p[g], days_all[g]
        u = np.unique(days)
        bs = []
        for _ in range(2000):
            k = RNG.choice(u, len(u))
            bs.append(np.concatenate([r[days == j] for j in k]).mean())
        zz = d[zcol].to_numpy()[g]
        rows.append(dict(weather=zcol, tercile=lab, n=int(g.sum()), range=f"{zz.min():.0f}-{zz.max():.0f}",
                         fav_price=fav_p[g].mean(), fav_win=fav_y[g].mean(), win_minus_price=r.mean(),
                         ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
    return rows


def main():
    w = pd.read_csv(ROOT / "data/weather/melbourne_2026.csv", index_col=0)
    w.index = pd.to_datetime(w.index, utc=True).tz_localize(None)
    log = open(OUT / "analyze_log.txt", "w", encoding="utf-8")

    def say(*a):
        print(*a)
        print(*a, file=log)

    res, terc, samples = [], [], {}
    for name, d in [("poly", poly_sample()), ("kalshi", kalshi_sample())]:
        d = d.join(weather_window(w, d.start, d.end))
        d["day"] = (d.start + pd.Timedelta(hours=11)).dt.date  # Melbourne date (UTC+11)
        d["local_hour"] = (d.start + pd.Timedelta(hours=11)).dt.hour
        say(f"\n==== {name}: n={len(d)}, days={d.day.nunique()}, tours={d.tour.value_counts().to_dict()}")
        pre = d["path_pre30"].median()
        say("market log-loss:", round(ll(d.p, d.y).mean(), 4), "| median price path 30 min before D:", round(pre, 3))
        say("forecast vs observed corr:", {v: round(d[v].corr(d[v + "_fc"]), 2) for v in WEATHER})
        d.to_pickle(HERE / f"cache/{name}.pkl")
        for v in WEATHER:
            for src in ["_fc", ""]:
                r = interaction_test(d, v + src)
                r.update(sample=name, source="forecast" if src else "observed")
                res.append(r)
            terc += [dict(sample=name, **x) for x in tercile_table(d, v + "_fc")]
        # player x weather: does the serve/age/rating edge matter more in wind/heat?
        for v, x in [("wind_speed_10m_fc", "x_srv"), ("wind_gusts_10m_fc", "x_srv"),
                     ("apparent_temperature_fc", "x_age"), ("apparent_temperature_fc", "x_elo")]:
            r = interaction_test(d.dropna(subset=[x]), v, extra=x)
            r.update(sample=name, source="forecast")
            res.append(r)
        samples[name] = d
    # timing check: Polymarket start (from price lock - TML minutes) vs Kalshi start, same matches
    k = samples["kalshi"].set_index(["p1", "p2"]).start
    pj = samples["poly"].set_index(["p1", "p2"]).start
    gap = (pj - k.reindex(pj.index)).dropna().dt.total_seconds() / 60
    say(f"\nstart-time check on {len(gap)} matches in both samples: Polymarket - Kalshi start, median "
        f"{gap.median():.1f} min, IQR [{gap.quantile(.25):.1f}, {gap.quantile(.75):.1f}], |gap| > 30 min: {(gap.abs() > 30).mean():.1%}")
    res = pd.DataFrame(res)
    res.to_csv(OUT / "interactions.csv", index=False)
    pd.DataFrame(terc).to_csv(OUT / "terciles.csv", index=False)
    say("\n== interactions (d < 0: price should be pulled toward 50/50 when the weather variable is high)")
    say(res[["sample", "source", "weather", "term", "n", "n_days", "b_price", "d_interaction", "ci_lo", "ci_hi",
             "share_boot_below_0", "oos_logloss_gain_per_match"]].round(4).to_string(index=False))
    say("\n== favorite's win rate minus price, by forecast-weather tercile")
    say(pd.DataFrame(terc).round(3).to_string(index=False))
    log.close()


if __name__ == "__main__":
    main()
