"""Is the early-window filter edge decaying? Per-quarter filter - baseline PnL and drift slope, plus a
linear time trend, all with tournament-edition cluster bootstrap CIs.

The trend test uses the TEST period only (settled 2026-03-01 on): the training months are where the
strategies were selected, so their PnL is biased upward and would manufacture a downward trend.

    python M3/ws3_mm/decay_check.py   # needs results/grid_per_event.csv.gz (run_grid.py)
                                      # -> results/decay_check.csv, results/decay_check_log.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmsim as M  # noqa: E402

sys.path.insert(0, str(M.ROOT / "M3"))
from kalshi_bench import kalshi  # noqa: E402

OUT = M.ROOT / "M3/ws3_mm/results"
WIN = "early"
BASE, FILT = "mid|h3|sk0.05|inv100", "mid|h2|sk0.05|inv100|d0.04-pull"  # results/selected_strategies.csv
NB = 4000
RNG = np.random.default_rng(0)
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def cluster_boot(d, stat, n=NB):
    """stat(d) with a bootstrap over tournament editions."""
    groups = [g for _, g in d.groupby("edition")]
    k = len(groups)
    bs = np.array([stat(pd.concat([groups[i] for i in RNG.integers(0, k, k)])) for _ in range(n)])
    return stat(d), np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5), np.nanmean(bs <= 0)


def drift_slope(d):
    """no-intercept OLS of mid(T-6h) - mid(T-24h) on model - mid(T-24h)."""
    x, y = d.gap.to_numpy(), d.move.to_numpy()
    return (x * y).sum() / (x * x).sum()


def asof_mid(g, t):
    g = g[(g.t <= t) & (g.yes_bid_close >= 0.01) & (g.yes_ask_close <= 0.99) & (g.yes_ask_close > g.yes_bid_close)]
    return np.nan if g.empty else 0.5 * (g.yes_bid_close.iloc[-1] + g.yes_ask_close.iloc[-1])


def main():
    df, _ = M.load_events()
    df["edition"] = df.tourney.astype(str) + " " + df.tourney_start.astype(str)
    df["quarter"] = df.settle.dt.to_period("Q").astype(str)
    df["t_years"] = (df.settle - M.SPLIT).dt.days / 365.25

    # ---------------------------------------------------------------- PnL: filter - baseline per event
    g = pd.read_csv(OUT / "grid_per_event.csv.gz", usecols=["event_ticker", "window", "strategy", "fill", "pnl"])
    g = g[(g.window == WIN) & (g.fill == "base") & g.strategy.isin([BASE, FILT])]
    w = g.pivot_table(index="event_ticker", columns="strategy", values="pnl")
    pnl = df.merge((w[FILT] - w[BASE]).rename("diff").reset_index(), on="event_ticker")

    # ---------------------------------------------------------------- drift: model - mid at T-24h -> T-6h
    candles = kalshi.load_candles(df.ticker)
    rows = []
    for r in df.itertuples(index=False):
        c = candles.get(r.ticker)
        if c is None:
            continue
        m24, m6 = asof_mid(c, r.T - pd.Timedelta(hours=24)), asof_mid(c, r.T - pd.Timedelta(hours=6))
        rows.append((r.event_ticker, r.p_ensemble - m24, m6 - m24))
    dr = df.merge(pd.DataFrame(rows, columns=["event_ticker", "gap", "move"]), on="event_ticker").dropna(subset=["gap", "move"])

    out = []
    log(f"== per quarter (early window; PnL in $/event, base fill, no fee; {NB} edition-cluster resamples)")
    for q in sorted(pnl.quarter.unique()):
        a, b = pnl[pnl.quarter == q], dr[dr.quarter == q]
        m, lo, hi, _ = cluster_boot(a, lambda x: x["diff"].mean())
        s, slo, shi, _ = cluster_boot(b, drift_slope) if len(b) >= 30 else (np.nan,) * 4
        per = "train" if a.settle.max() < M.SPLIT else ("test" if a.settle.min() >= M.SPLIT else "mixed")
        out.append(dict(quarter=q, period=per, n_pnl=len(a), filter_minus_baseline=m, pnl_lo=lo, pnl_hi=hi,
                        n_drift=len(b), drift_slope=s, drift_lo=slo, drift_hi=shi))
        log(f"  {q} ({per:5s}) n={len(a):4d}  filter-baseline {m:+.2f} [{lo:+.2f}, {hi:+.2f}]   "
            f"drift slope {s:.2f} [{slo:.2f}, {shi:.2f}] (n={len(b)})")
    pd.DataFrame(out).to_csv(OUT / "decay_check.csv", index=False)

    log("\n== linear trend per year, TEST period only (settled >= 2026-03-01); p = one-sided P(trend >= 0)")
    tp, td = pnl[pnl.settle >= M.SPLIT], dr[dr.settle >= M.SPLIT]

    def trend(x, col):
        t = x.t_years - x.t_years.mean()
        return (t * x[col]).sum() / (t * t).sum()

    def slope_trend(x):  # interaction: move ~ gap + gap*t, coefficient on gap*t
        X = np.c_[x.gap, x.gap * (x.t_years - tp.t_years.mean())]
        return np.linalg.lstsq(X, x.move.to_numpy(), rcond=None)[0][1]

    m, lo, hi, p = cluster_boot(tp, lambda x: trend(x, "diff"))
    log(f"  filter - baseline: {m:+.2f} $/event per year [{lo:+.2f}, {hi:+.2f}], p = {1 - p:.3f}  (n={len(tp)})")
    m, lo, hi, p = cluster_boot(td, slope_trend)
    log(f"  drift slope:       {m:+.2f} per year [{lo:+.2f}, {hi:+.2f}], p = {1 - p:.3f}  (n={len(td)})")
    h1, h2 = tp[tp.settle < "2026-08-01"], tp[tp.settle >= "2026-08-01"]
    for lab, x in (("Mar-Jul 2026", h1), ("Aug-Nov 2026", h2)):
        m, lo, hi, _ = cluster_boot(x, lambda y: y["diff"].mean())
        log(f"  {lab}: filter - baseline {m:+.2f} [{lo:+.2f}, {hi:+.2f}] (n={len(x)})")
    (OUT / "decay_check_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
