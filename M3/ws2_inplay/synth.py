"""Synthetic validation of the aligner: simulate a Kalshi-like 1-minute tape from KNOWN point
times and check how well the alignment recovers them.

The synthetic market does NOT follow the generic model used for alignment: its belief is
the domain model's path (different serve strengths + in-play updating) plus persistent
AR(1) logit noise, reacting to each point after a random lag. Point durations, changeovers,
set breaks and occasional long interruptions are drawn at random; the window and
settlement lag mimic the real data.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from align import align, generic_path, point_minutes
from pipeline import prepare
from data import ROOT

OUT = ROOT / "M3/ws2_inplay/results"
SCEN = {
    "base": dict(sig=0.08, phi=0.9, lag=(3, 20), interrupt=0.01),
    "hard": dict(sig=0.15, phi=0.95, lag=(5, 45), interrupt=0.02),
    # noise level chosen so the synthetic tape's residual vs the generic path roughly matches
    # the real aligned residual (logit sd ~0.23-0.28, minute AC1 ~0.6)
    "calibrated": dict(sig=0.15, phi=0.6, lag=(3, 30), interrupt=0.015),
}
BREAK = {"set": (110, 40), "game_odd": (75, 20), "game": (15, 10), "tb6": (10, 5), "none": (0, 0), "end": (0, 0)}


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def simulate(m, sc, rng):
    N, kinds = m["N"], m["kinds"]
    dur = 18 + rng.gamma(2.0, 8.0, N)   # mean 34 s; overall pace matches real u_N / TML minutes
    brk = np.array([BREAK[k][0] + rng.uniform(0, BREAK[k][1]) for k in kinds])
    brk += (rng.random(N) < sc["interrupt"]) * rng.uniform(120, 480, N)
    # completion time of point k (s from start): sum of durations of points 1..k + breaks before k
    done = np.cumsum(dur + np.r_[0, brk[:-1]])
    W0 = pd.Timestamp(m["W0"]).ceil("min")
    start = 30 * 60 + rng.uniform(-5, 25) * 60          # seconds after W0 (T = W0 + 30 min)
    tdone = start + done
    end = tdone[-1]
    settle_s = end + rng.uniform(60, 900)
    M = int(settle_s // 60)
    tmin = (np.arange(M) + 1) * 60.0                       # minute END, seconds after W0
    lagk = rng.uniform(*sc["lag"], N)
    seen = np.searchsorted(np.sort(tdone + lagk), tmin, side="right")
    belief = m["preds"]["p_domain"][seen].copy()
    belief[seen >= N] = np.where(m["y"] == 1, 0.995, 0.005)
    e = np.zeros(M)
    for t in range(1, M):
        e[t] = sc["phi"] * e[t - 1] + sc["sig"] * rng.standard_normal()
    mid = 1 / (1 + np.exp(-(logit(belief) + e * (seen < N))))
    mid = np.round(mid * 200) / 200
    spread = np.where(rng.random(M) < 0.7, 0.01, rng.choice([0.02, 0.03, 0.04], M))
    mid[rng.random(M) < 0.03] = np.nan
    true_tau = np.searchsorted(tmin, tdone, side="left")   # minute index in which point k completes
    return mid, spread, true_tau, M


def run(n_matches=150, seed=0, grid=((0.1, 0.3), (0.3, 0.0), (0.3, 0.3), (0.3, 0.6), (1.0, 0.3))):
    ms = prepare()
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(ms), size=min(n_matches, len(ms)), replace=False)
    rows = []
    for sname, sc in SCEN.items():
        for i in pick:
            m = ms[i]
            mid, spread, tau, M = simulate(m, sc, rng)
            pre = mid[:30]
            m_pre = float(np.nanmedian(pre[-10:]))
            g = generic_path(m["pts"], m["fmt"], m_pre, m["y"])
            set_end = np.where(m["kinds"] == "set")[0]
            # naive baseline: start at T, constant 1.5 work units / minute
            naive = np.minimum(30 + np.floor(m["u"][1:] / 1.67).astype(int), M - 1)
            res = {"naive": naive}
            for w, kap in grid:
                n, _, _ = align(mid, spread, g, m["u"], w=w, kappa=kap)
                res[f"w{w}_k{kap}"] = point_minutes(n, m["N"])
            for k, est in res.items():
                err = est - tau
                nn = np.searchsorted(est, np.arange(M), side="right")  # points done by minute t (est)
                ip = (nn > 0) & (nn < m["N"]) & np.isfinite(mid)
                lr = np.log(np.clip(mid[ip], .005, .995) / (1 - np.clip(mid[ip], .005, .995))) - \
                    np.log(np.clip(g[nn[ip]], .005, .995) / (1 - np.clip(g[nn[ip]], .005, .995)))
                rows.append({"scenario": sname, "match_id": m["match_id"], "method": k,
                             "competitive": 0.15 <= m_pre <= 0.85, "resid_sd": np.std(lr),
                             "resid_ac1": np.corrcoef(lr[1:], lr[:-1])[0, 1] if len(lr) > 10 else np.nan,
                             "mae_min": np.abs(err).mean(), "med_abs": np.median(np.abs(err)),
                             "p90_abs": np.quantile(np.abs(err), 0.9),
                             "within1": (np.abs(err) <= 1).mean(), "bias": err.mean(),
                             "set_end_mae": np.abs(err[set_end]).mean() if len(set_end) else np.nan,
                             "dur_err": (est[-1] - est[0]) - (tau[-1] - tau[0])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "synthetic_per_match.csv", index=False)
    summ = df.groupby(["scenario", "method", "competitive"]).agg(
        resid_sd=("resid_sd", "median"), resid_ac1=("resid_ac1", "median"),
        mae_min=("mae_min", "mean"), median_abs_err=("med_abs", "median"), p90_abs=("p90_abs", "mean"),
        within_1min=("within1", "mean"), bias=("bias", "mean"), set_end_mae=("set_end_mae", "mean"),
        abs_dur_err=("dur_err", lambda x: np.abs(x).mean()), n=("mae_min", "size")).round(3)
    summ.to_csv(OUT / "synthetic_summary.csv")
    print(summ.to_string())
    return summ


if __name__ == "__main__":
    run()
