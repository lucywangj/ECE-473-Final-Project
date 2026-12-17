"""Confirmation test of 1c (late finish) on WTA (Kalshi) and Challenger (Polymarket) matches.

Pre-registered in PROTOCOL.md (addendum). Needs cache/edges.pkl (build.py), cache/wta_events.pkl
and cache/wta_markets.pkl (wta.py), M3/ws13_thin/cache/{joined,eval}.pkl and
data/polymarket/history_ext (fetch_pm_ext.py). Writes results/confirm_*.csv.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3"))
sys.path.insert(0, str(HERE))
from kalshi_bench import kalshi  # noqa: E402
from kalshi_bench.evaluate import logit  # noqa: E402
from kalshi_bench.features import name_key  # noqa: E402
from analyze import fit_logit  # noqa: E402
from pm_end import load_history, detect_end  # noqa: E402
import venues  # noqa: E402

OUT = HERE / "results"
GUARD = pd.Timedelta(minutes=20)


def end_index(pairs):
    """player key -> sorted array of match end times."""
    d = defaultdict(list)
    for k, t in pairs:
        if pd.notna(t):
            d[k].append(t)
    return {k: np.array(sorted(v), dtype="datetime64[ns]") for k, v in d.items()}


def late_finish(start: pd.Timestamp, ends: np.ndarray | None, tz: str) -> float:
    """1c: previous match ended 22:00-05:00 local (current venue) and this one starts within 36 h."""
    if ends is None or tz is None:
        return 0.0
    i = bisect_left(ends, np.datetime64(start - GUARD)) - 1
    if i < 0:
        return 0.0
    prev = pd.Timestamp(ends[i])
    if (start - prev) > pd.Timedelta(hours=36):
        return 0.0
    h = venues.local_hour(tz, prev.to_pydatetime())
    return float(h >= 22 or h < 5)


# ------------------------------------------------------------------ samples
def challenger_sample() -> pd.DataFrame:
    j = pd.read_pickle(ROOT / "M3/ws13_thin/cache/joined.pkl")
    j["end"] = [detect_end(load_history(t)) for t in j.pm_token0]
    pairs = [(name_key(p), e) for p, e in zip(j.p1, j.end)] + [(name_key(p), e) for p, e in zip(j.p2, j.end)]
    # a Challenger player's previous match may have been an ATP (qualifying) match on Kalshi
    m = kalshi.load_markets()
    m["close"] = pd.to_datetime(m.close_time, format="ISO8601", utc=True).dt.tz_localize(None)
    pairs += list(zip(m.k1, m.close)) + list(zip(m.k2, m.close))
    ends = end_index(pairs)
    e = pd.read_pickle(ROOT / "M3/ws13_thin/cache/eval.pkl")
    e = e[e.p_poly.between(0.01, 0.99)].copy()
    e["tz"] = e.tourney.map(venues.challenger_tz)
    e = e[e.tz.notna()]
    yes = np.where(e.yes_is_p1, e.p1, e.p2)
    no = np.where(e.yes_is_p1, e.p2, e.p1)
    e["late_yes"] = [late_finish(s, ends.get(name_key(p)), tz) for s, p, tz in zip(e.gs, yes, e.tz)]
    e["late_no"] = [late_finish(s, ends.get(name_key(p)), tz) for s, p, tz in zip(e.gs, no, e.tz)]
    e["measured_yes"] = [name_key(p) in ends for p in yes]
    return pd.DataFrame(dict(sample="Challenger (Polymarket)", y=e.y.astype(float), price=e.p_poly,
                             late_yes=e.late_yes, late_no=e.late_no, cluster=e.cluster, start=e.gs))


def wta_sample() -> pd.DataFrame:
    j = pd.read_pickle(HERE / "cache/wta_events.pkl")
    ms = pd.read_pickle(HERE / "cache/wta_markets.pkl")
    ms["k"] = ms.player.map(name_key)
    ends = end_index(zip(ms.k, ms.close))  # each market row is one player's match
    ok = (j.bid >= 0.01) & (j.ask <= 0.99) & (j.spread > 0) & (j.spread <= 0.10) & j.tz.notna()
    j = j[ok].copy()
    j["late_yes"] = [late_finish(s, ends.get(name_key(p)), tz) for s, p, tz in zip(j.start, j.player, j.tz)]
    j["late_no"] = [late_finish(s, ends.get(name_key(p)), tz) for s, p, tz in zip(j.start, j.opponent, j.tz)]
    wk = j.start.dt.to_period("W").astype(str)
    return pd.DataFrame(dict(sample="WTA (Kalshi)", y=j.y.astype(float), price=j.mid, late_yes=j.late_yes,
                             late_no=j.late_no, cluster=j.venue.astype(str) + "|" + wk, start=j.start))


def atp_sample() -> pd.DataFrame:
    e = pd.read_pickle(HERE / "cache/edges.pkl")
    wk = e.start.dt.to_period("W").astype(str)
    return pd.DataFrame(dict(sample="ATP (Kalshi, discovery)", y=e.y.astype(float), price=e.mid,
                             late_yes=e.late_finish_yes, late_no=e.late_finish_no,
                             cluster=e.tourney.astype(str) + "|" + wk, start=e.start))


# ------------------------------------------------------------------ test
def gaps(d: pd.DataFrame, a="late_yes", b="late_no") -> pd.DataFrame:
    """Matches where exactly one player has the flag, from that player's side."""
    x = d[a] - d[b]
    g = d[x != 0].copy()
    s = x[x != 0]
    g["won"] = np.where(s > 0, g.y, 1 - g.y)
    g["p"] = np.where(s > 0, g.price, 1 - g.price)
    g["gap"] = g.won - g.p
    return g


def boot(g: pd.DataFrame, n=5000, seed=0, cluster=False):
    rng = np.random.default_rng(seed)
    if not cluster:
        x = g.gap.to_numpy()
        m = rng.choice(x, size=(n, len(x))).mean(axis=1)
    else:
        cl = g.groupby("cluster").gap.agg(["sum", "size"])
        s, c = cl["sum"].to_numpy(), cl["size"].to_numpy()
        idx = rng.integers(0, len(cl), size=(n, len(cl)))
        m = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5), float((m >= 0).mean())


def summarize(name: str, d: pd.DataFrame, a="late_yes", b="late_no") -> dict:
    g = gaps(d, a, b)
    lo, hi, p1 = boot(g)
    clo, chi_, cp1 = boot(g, cluster=True)
    y, lm = d.y.to_numpy(), logit(d.price.to_numpy())
    x = (d[a] - d[b]).to_numpy()
    _, ll0 = fit_logit(lm[:, None], y)
    coef, ll1 = fit_logit(np.c_[lm, x], y)
    stat = 2 * (ll1 - ll0)
    return dict(sample=name, n_matches=len(d), n_flagged=len(g), flagged_share=len(g) / len(d),
                mean_price=g.p.mean(), win_rate=g.won.mean(), gap=g.gap.mean(), ci_lo=lo, ci_hi=hi,
                p_one_sided=p1, cluster_ci_lo=clo, cluster_ci_hi=chi_, cluster_p_one_sided=cp1,
                n_clusters=g.cluster.nunique(), lr_coef=coef[2], lr_p_two_sided=chi2.sf(stat, 1))


def main():
    pd.set_option("display.width", 220, "display.max_columns", 30)
    samples = {"WTA (Kalshi)": wta_sample(), "Challenger (Polymarket)": challenger_sample(),
               "ATP (Kalshi, discovery)": atp_sample()}
    samples["Confirmation: WTA + Challenger"] = pd.concat([samples["WTA (Kalshi)"],
                                                          samples["Challenger (Polymarket)"]], ignore_index=True)
    rows = [summarize(k, d) for k, d in samples.items()]
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "confirm_late_finish.csv", index=False)
    print("== Late-finish confirmation test (pre-registered; one-sided H0: gap >= 0) ==")
    print(res.round(4).T.to_string())
    pool = gaps(samples["Confirmation: WTA + Challenger"])
    pool.to_csv(OUT / "confirm_late_finish_matches.csv", index=False)
    by_bin = pool.assign(pbin=pd.cut(pool.p, [0, 0.35, 0.5, 0.65, 1])).groupby("pbin", observed=True).agg(
        n=("gap", "size"), price=("p", "mean"), won=("won", "mean"), gap=("gap", "mean"))
    print("\n== Pooled confirmation sample by the late-finish player's price ==\n", by_bin.round(3))


if __name__ == "__main__":
    main()
