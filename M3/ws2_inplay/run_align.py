"""Align every matched match (generic-model signal only) and validate on real data.

Outputs (results/):
  alignment.pkl                 per match: n(t) per minute (full and two held-out-block fits)
  align_validation_matches.csv  per match: aligned vs TML duration, residuals, quality flags
  align_heldout_shift.csv       held-out-block test: corr(dMid, dG) vs time shift
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from align import align, point_minutes, LAMS
from pipeline import prepare
from data import ROOT

OUT = ROOT / "M3/ws2_inplay/results"
BLOCK = 10   # minutes


def logit(p):
    p = np.clip(p, 0.005, 0.995)
    return np.log(p / (1 - p))


def main():
    ms = prepare()
    res, rows, shift_rows = {}, [], []
    for m in ms:
        tp = m["tape"]
        mid, spr = tp.mid.values, tp.spread.values
        n, cost, lam = align(mid, spr, m["g"], m["u"])
        tau = point_minutes(n, m["N"])
        # held-out blocks: fit with alternate 10-min blocks masked, evaluate on the masked ones
        blk = (np.arange(len(mid)) // BLOCK) % 2
        n_ho = np.empty_like(n)
        for f in (0, 1):
            mm = mid.copy()
            mm[blk == f] = np.nan
            nf, _, _ = align(mm, spr, m["g"], m["u"])
            n_ho[blk == f] = nf[blk == f]
        res[m["match_id"]] = dict(n=n, n_heldout=n_ho, tau=tau)
        dur = tau[-1] - tau[0] + 1
        inplay = (n > 0) & (n < m["N"])
        r = logit(mid[inplay]) - logit(m["g"][n[inplay]])
        r = r[~np.isnan(r)]
        rd = logit(mid[inplay]) - logit(m["preds"]["p_domain"][n[inplay]])
        rd = rd[~np.isnan(rd)]
        ac = np.corrcoef(r[1:], r[:-1])[0, 1] if len(r) > 10 else np.nan
        start_min = (tp.t.iloc[tau[0]] - m["T"]).total_seconds() / 60
        end_to_settle = (m["settle"] - tp.t.iloc[tau[-1]]).total_seconds() / 60
        rows.append(dict(match_id=m["match_id"], source=m["source"], N=m["N"], m_pre=m["m_pre"],
                         competitive=0.15 <= m["m_pre"] <= 0.85,
                         tml_minutes=m["tml_minutes"], aligned_minutes=dur,
                         prior_minutes=m["u"][-1] / LAMS[0], start_after_T=start_min,
                         end_to_settle=end_to_settle, resid_sd_generic=np.std(r),
                         resid_sd_domain=np.std(rd), resid_ac1=ac,
                         mid_valid_frac=np.isfinite(mid[inplay]).mean() if inplay.any() else 0))
        # shift test on held-out minutes
        dmid = np.diff(mid)
        for s in range(-6, 7):
            ns = np.clip(np.roll(n_ho, s), 0, m["N"]) if s else n_ho
            if s > 0:
                ns[:s] = 0
            elif s < 0:
                ns[s:] = m["N"]
            dg = np.diff(m["g"][ns])
            ho = (blk[1:] == blk[:-1])  # both minutes in the same block -> held out for one fold
            ok = ho & np.isfinite(dmid)
            shift_rows.append(dict(match_id=m["match_id"], shift=s,
                                   sxy=np.sum(dmid[ok] * dg[ok]), sxx=np.sum(dmid[ok] ** 2),
                                   syy=np.sum(dg[ok] ** 2)))
            # in-sample (full fit) for comparison
            nsf = np.roll(n, s) if s else n.copy()
            if s > 0:
                nsf[:s] = 0
            elif s < 0:
                nsf[s:] = m["N"]
            dgf = np.diff(m["g"][nsf])
            ok2 = np.isfinite(dmid)
            shift_rows[-1].update(sxy_in=np.sum(dmid[ok2] * dgf[ok2]), sxx_in=np.sum(dmid[ok2] ** 2),
                                  syy_in=np.sum(dgf[ok2] ** 2))
    with open(OUT / "alignment.pkl", "wb") as f:
        pickle.dump(res, f)
    v = pd.DataFrame(rows)
    v.to_csv(OUT / "align_validation_matches.csv", index=False)
    sh = pd.DataFrame(shift_rows)
    sh.to_csv(OUT / "align_heldout_shift_raw.csv", index=False)
    g = sh.groupby("shift")[["sxy", "sxx", "syy", "sxy_in", "sxx_in", "syy_in"]].sum()
    tab = pd.DataFrame({"corr_heldout": g.sxy / np.sqrt(g.sxx * g.syy),
                        "corr_insample": g.sxy_in / np.sqrt(g.sxx_in * g.syy_in)})
    # match-clustered bootstrap CI of held-out corr
    rng = np.random.default_rng(0)
    ids = sh.match_id.unique()
    piv = {c: sh.pivot(index="match_id", columns="shift", values=c).loc[ids] for c in ("sxy", "sxx", "syy")}
    boots = []
    for _ in range(1000):
        b = rng.integers(0, len(ids), len(ids))
        sxy, sxx, syy = (piv[c].values[b].sum(0) for c in ("sxy", "sxx", "syy"))
        boots.append(sxy / np.sqrt(sxx * syy))
    boots = np.array(boots)
    tab["ci_lo"], tab["ci_hi"] = np.quantile(boots, 0.025, 0), np.quantile(boots, 0.975, 0)
    tab.round(4).to_csv(OUT / "align_heldout_shift.csv")
    print(tab.round(3).to_string())
    for name, d in [("all", v), ("paris2026", v[v.source == "paris2026"]), ("competitive", v[v.competitive])]:
        e_al = (d.aligned_minutes - d.tml_minutes).abs()
        e_pr = (d.prior_minutes - d.tml_minutes).abs()
        print(f"{name:12s} n={len(d)} |aligned-TML| med {e_al.median():.1f} mean {e_al.mean():.1f}  "
              f"|prior-TML| med {e_pr.median():.1f} mean {e_pr.mean():.1f}  corr(aligned,TML)={np.corrcoef(d.aligned_minutes, d.tml_minutes)[0,1]:.3f} "
              f"corr(prior,TML)={np.corrcoef(d.prior_minutes, d.tml_minutes)[0,1]:.3f}")
    print(v[["start_after_T", "end_to_settle", "resid_sd_generic", "resid_sd_domain", "resid_ac1"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
