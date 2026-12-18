"""ws11 scoring: forecasts A (tour network) and B (fine-tuned per player) against Kalshi, and as the filter
of ws3's market maker. Plan in README.md.

    .venv/bin/python -I M3/ws11_tour_finetune/evaluate.py
"""
from __future__ import annotations

import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
M3 = HERE.parent
sys.path.insert(0, str(M3 / "ws3_mm"))
import mmsim as M  # noqa: E402

CACHE, OUT = HERE / "cache", HERE / "results"
OUT.mkdir(exist_ok=True)
NB = 4000
FILTER = [s for s in M.strategy_grid() if s["family"] == "filter"]
MID = [s for s in M.strategy_grid() if s["family"] == "mid"]
LOG = None


def log(*a):
    global LOG
    if LOG is None:
        LOG = open(OUT / "log.txt", "w")
    print(*a, flush=True)
    print(*a, file=LOG, flush=True)


def boot_mean(x, n=NB, seed=0, cluster=None):
    """Mean and 95% percentile CI; resamples events, or whole clusters if given."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    if cluster is None:
        m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    else:
        codes, inv = np.unique(cluster, return_inverse=True)
        s, c = np.bincount(inv, x), np.bincount(inv)
        k = rng.integers(0, len(codes), (n, len(codes)))
        m = s[k].sum(1) / c[k].sum(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def brier(p, y):
    return (p - y) ** 2


def nll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# ------------------------------------------------------------------ forecasts
def load():
    ev = pd.read_csv(CACHE / "events.csv", parse_dates=["settle"])
    f = pd.read_csv(CACHE / "forecasts.csv")
    g = f.groupby("event_ticker").agg(pA=("pA", "mean"), pB=("pB", "mean"), n_persp=("target", "size"))
    d = ev.merge(g, left_on="event_ticker", right_index=True, how="inner")
    m = pd.read_pickle(M3 / "cache/matched.pkl").drop_duplicates("event_ticker").set_index("event_ticker")
    d["tourney"] = d.event_ticker.map(m["tourney"].astype(str) + "|" + m["tourney_start"].astype(str))
    cnt = pd.concat([d.key_a, d.key_b]).value_counts()
    top = set(cnt.index[:100])
    d["top100"] = d.key_a.isin(top) | d.key_b.isin(top)
    return d


def forecast_tests(d):
    rows = []
    subsets = {"all": d, "test": d[d.period == "test"], "train": d[d.period == "train"], "top100": d[d.top100]}
    for name, s in subsets.items():
        y = s.y.values
        for metric, fn in (("brier", brier), ("logloss", nll)):
            sc = {k: fn(s[c].values, y) for k, c in (("A", "pA"), ("B", "pB"), ("K", "mid"))}
            for lab, a, b in (("B-A", "B", "A"), ("A-Kalshi", "A", "K"), ("B-Kalshi", "B", "K")):
                diff = sc[a] - sc[b]
                m, lo, hi = boot_mean(diff)
                _, clo, chi = boot_mean(diff, cluster=s.tourney.values, seed=1)
                rows.append(dict(subset=name, n=len(s), metric=metric, comparison=lab, diff=m, ci_lo=lo, ci_hi=hi,
                                 tourney_ci_lo=clo, tourney_ci_hi=chi, score_first=sc[a].mean(),
                                 score_second=sc[b].mean()))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ market maker
_PREP = None


def _init(prep):
    global _PREP
    _PREP = prep


def _sim(args):
    """(gross, fee) per config for baseline (MID), filter-A, filter-B, in one window."""
    ev, y, pA, pB, win = args
    e = _PREP.get((ev, win))
    out = np.zeros((2, 3, len(FILTER)))
    if e is None or e["n"] == 0:
        return ev, out
    for j, s in enumerate(MID):
        fair, hb, ha = M.quote_params(e, {"p_ensemble": np.nan}, s)
        sm = M.summarize(e, M.simulate(e, fair, hb, ha, skew=s["skew"], max_inv=s["max_inv"], fill="base"), y)[0]
        out[:, 0, j] = sm["pnl"], sm["maker_fee"]
    for i, p in ((1, pA), (2, pB)):
        if i == 2 and pB == pA:
            out[:, 2] = out[:, 1]
            continue
        for j, s in enumerate(FILTER):
            fair, hb, ha = M.quote_params(e, {"p_ensemble": p}, s)
            sm = M.summarize(e, M.simulate(e, fair, hb, ha, skew=s["skew"], max_inv=s["max_inv"], fill="base"), y)[0]
            out[:, i, j] = sm["pnl"], sm["maker_fee"]
    return ev, out


def mm_tests(d, prep, win):
    tasks = [(r.event_ticker, r.y, r.pA, r.pB, win) for r in d.itertuples(index=False)]
    with Pool(8, initializer=_init, initargs=(prep,)) as pool:
        res = dict(pool.map(_sim, tasks, chunksize=20))
    R = np.stack([res[e] for e in d.event_ticker])           # (event, gross/fee, variant, config)
    tr, te = (d.period == "train").values, (d.period == "test").values
    names, grids = ["baseline", "filter_A", "filter_B"], [MID, FILTER, FILTER]
    rows, sel_rows = [], []
    for fees in ("before", "after"):
        pnl = R[:, 0] - (R[:, 1] if fees == "after" else 0.0)  # (event, variant, config)
        best = {}
        for i, n in enumerate(names):
            k = int(np.argmax(pnl[tr, i].mean(0)))
            best[n] = pnl[te, i, k]
            sel_rows.append(dict(window=win, fees=fees, variant=n, strategy=grids[i][k]["name"],
                                 train_pnl=pnl[tr, i, k].mean(), test_pnl=pnl[te, i, k].mean()))
        for n in names:
            m, lo, hi = boot_mean(best[n])
            rows.append(dict(window=win, fees=fees, comparison=n, n_test=int(te.sum()), pnl=m, ci_lo=lo, ci_hi=hi))
        for lab, a, b in (("M1 filter_A-baseline", "filter_A", "baseline"),
                          ("M2 filter_B-baseline", "filter_B", "baseline"),
                          ("M3 filter_B-filter_A", "filter_B", "filter_A")):
            m, lo, hi = boot_mean(best[a] - best[b])
            rows.append(dict(window=win, fees=fees, comparison=lab, n_test=int(te.sum()), pnl=m, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows), pd.DataFrame(sel_rows)


def main():
    d = load()
    log(f"events {len(d)} (train {(d.period == 'train').sum()}, test {(d.period == 'test').sum()}); "
        f"two perspectives {(d.n_persp == 2).mean():.3f}; top-100 events {d.top100.sum()}")
    ft = pd.read_csv(CACHE / "finetune_log.csv")
    log(f"fine-tunes (player x month) {len(ft)}; 0 steps (B = A) {(ft.steps == 0).mean():.3f}; "
        f"median steps {ft.steps.median():.0f}; events with |pB - pA| < 0.001 {((d.pB - d.pA).abs() < 1e-3).mean():.3f}; "
        f"mean |pB - pA| {(d.pB - d.pA).abs().mean():.4f}")
    f = forecast_tests(d)
    f.to_csv(OUT / "forecast_tests.csv", index=False)
    log("\n== forecasts: first minus second, mean [95% event CI] [95% tournament CI] ==\n",
        f.round(4).to_string(index=False))

    with open(M3 / "ws3_mm/cache/events.pkl", "rb") as fh:
        prep = pickle.load(fh)[2]
    mm, sel = [], []
    for win in ("early", "late"):
        a, b = mm_tests(d, prep, win)
        mm.append(a)
        sel.append(b)
    mm, sel = pd.concat(mm), pd.concat(sel)
    mm.to_csv(OUT / "mm_tests.csv", index=False)
    sel.to_csv(OUT / "mm_selected.csv", index=False)
    log("\n== market maker: configurations chosen on train ==\n", sel.round(3).to_string(index=False))
    log("\n== market maker: test-period $ per event [95% CI] ==\n", mm.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
