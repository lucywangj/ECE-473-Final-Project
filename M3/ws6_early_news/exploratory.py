"""Exploratory checks (NOT pre-registered), run after evaluate.py:

1. For the signals that passed the drift test: coefficient by period, a within-month shuffle placebo
   (1,000 permutations), and whether the predicted drift carries outcome information (y - mid(T-6h) on signal).
2. Why the model's drift slope here (0.04 on test) differs from ws3's 0.36: the spread <= 10c filter on the
   T-24h mid. Also splits ws3's early-window MM gain (filter - baseline, test) by the T-24h spread.

Output: results/exploratory_log.txt
Run from the repo root:  .venv/bin/python M3/ws6_early_news/exploratory.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results"
LOG = []
SIG = ["d_n_art", "d_pos_form", "d_bsky_all"]


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def coef(q, sig, target):
    X = np.c_[np.ones(len(q)), q.p_ensemble - q.m24, (q[sig] - q[sig].mean()) / q[sig].std()]
    return 100 * np.linalg.lstsq(X, target(q), rcond=None)[0][2]


def boot(x, rng):
    x = np.asarray(x)
    m = x[rng.integers(0, len(x), (4000, len(x)))].mean(1)
    return f"{x.mean():+.3f} [{np.percentile(m, 2.5):+.3f}, {np.percentile(m, 97.5):+.3f}] (n={len(x)})"


def asof(g, t, spr=None):
    q = g[(g.t <= t) & (g.yes_bid_close >= 0.01) & (g.yes_ask_close <= 0.99) & (g.yes_ask_close > g.yes_bid_close)]
    if spr is not None:
        q = q[q.yes_ask_close - q.yes_bid_close <= spr + 1e-9]
    if len(q) == 0:
        return np.nan, np.nan
    r = q.iloc[-1]
    return 0.5 * (r.yes_bid_close + r.yes_ask_close), r.yes_ask_close - r.yes_bid_close


def main():
    d = pd.read_csv(OUT / "events_h24.csv.gz", parse_dates=["settle", "T"])
    for c in SIG:
        d[c] = d[c].fillna(0)
    s = d[d.m24.notna() & d.m6.notna()].copy()
    drift = lambda q: (q.m6 - q.m24).values  # noqa: E731
    rng = np.random.default_rng(0)
    log("== 1. Drift-significant signals: robustness (cents per SD) ==")
    for sig in SIG:
        real = coef(s, sig, drift)
        per = {p: round(coef(s[s.period == p], sig, drift), 3) for p in ("train", "test")}
        pl = []
        for _ in range(1000):
            q = s.copy()
            q[sig] = q.groupby("month")[sig].transform(lambda v: rng.permutation(v.values))
            pl.append(coef(q, sig, drift))
        out = coef(s, sig, lambda q: (q.y - q.m6).values)
        log(f"{sig}: all {real:+.3f}; train {per['train']:+.3f}, test {per['test']:+.3f}; "
            f"shuffle p = {np.mean(np.abs(pl) >= abs(real)):.3f}; y - mid(T-6h) on signal {out:+.2f}")
    D = s.m6 - s.m24
    log(f"scale: median |D6| = {100 * D.abs().median():.2f}c, sd = {100 * D.std():.2f}c")

    log("\n== 2. ws3 drift slope vs the spread filter (test events, no-intercept slope as ws3) ==")
    with open(ROOT / "M3/ws3_mm/cache/events.pkl", "rb") as f:
        ev, _, _ = pickle.load(f)
    c = pd.read_pickle(ROOT / "M3/cache/candles_by_ticker.pkl")
    rows = []
    for r in ev.itertuples(index=False):
        g = c.get(r.ticker)
        if g is None:
            continue
        t24, t6 = r.T - pd.Timedelta(hours=24), r.T - pd.Timedelta(hours=6)
        m24, s24 = asof(g, t24)
        m6, _ = asof(g, t6)
        rows.append(dict(event_ticker=r.event_ticker, period=r.period, p=r.p_ensemble, m24=m24, s24=s24, m6=m6))
    x = pd.DataFrame(rows)
    sl = lambda q: ((q.p - q.m24) * (q.m6 - q.m24)).sum() / ((q.p - q.m24) ** 2).sum()  # noqa: E731
    te = x[(x.period == "test") & x.m24.notna() & x.m6.notna()]
    log(f"all books (ws3): n={len(te)} slope={sl(te):.3f}")
    log(f"spread <= 10c at T-24h: n={(te.s24 <= .10 + 1e-9).sum()} slope={sl(te[te.s24 <= .10 + 1e-9]):.3f}")
    log(f"spread  > 10c at T-24h: n={(te.s24 > .10 + 1e-9).sum()} slope={sl(te[te.s24 > .10 + 1e-9]):.3f}")

    g = pd.read_csv(ROOT / "M3/ws3_mm/results/grid_per_event.csv.gz",
                    usecols=["event_ticker", "window", "strategy", "fill", "pnl"])
    base, filt = "mid|h3|sk0.05|inv100", "mid|h2|sk0.05|inv100|d0.04-pull"
    g = g[(g.window == "early") & (g.fill == "base") & g.strategy.isin([base, filt])]
    w = g.pivot(index="event_ticker", columns="strategy", values="pnl")
    w["diff"] = w[filt] - w[base]
    w = w.join(x.set_index("event_ticker")[["period", "s24"]])
    t = w[w.period == "test"]
    log("\n== ws3 early-window MM gain (filter - baseline, test, $/event) by T-24h spread ==")
    log("all              ", boot(t["diff"], rng))
    log("spread <= 10c    ", boot(t[t.s24 <= .10 + 1e-9]["diff"], rng))
    log("spread  > 10c    ", boot(t[t.s24 > .10 + 1e-9]["diff"], rng))
    log("no quote at T-24h", boot(t[t.s24.isna()]["diff"], rng))
    (OUT / "exploratory_log.txt").write_text("\n".join(LOG))


if __name__ == "__main__":
    main()
