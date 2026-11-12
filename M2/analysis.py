from __future__ import annotations

import numpy as np
import pandas as pd

SLAMS = {"Australian Open", "Roland Garros", "Wimbledon", "US Open"}


def bootstrap_mean(d: np.ndarray, n_boot=4000, seed=0, ci=0.95) -> tuple[float, float]:
    if len(d) == 0:
        return np.nan, np.nan
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    b = d[idx].mean(1)
    lo, hi = np.quantile(b, [(1 - ci) / 2, (1 + ci) / 2])
    return float(lo), float(hi)


def paired_pnl_diff(pnl: pd.DataFrame, a: str, b: str, n_boot=4000) -> dict:
    d = (pnl[a] - pnl[b]).to_numpy(float)
    lo, hi = bootstrap_mean(d, n_boot)
    return {"model": a, "vs": b, "mean_diff_per_match": float(d.mean()), "ci_lo": lo, "ci_hi": hi,
            "a_better_share": float((d > 0).mean()), "significant": bool(lo > 0 or hi < 0)}


def match_info(points: pd.DataFrame, prematch_price: pd.Series) -> pd.DataFrame:
    m = points.drop_duplicates("match_id").set_index("match_id")
    info = pd.DataFrame(index=m.index)
    info["indoor"] = np.where(m["indoor"], "indoor", "outdoor")
    info["tier"] = np.select(
        [m["tournament"].isin(SLAMS), m["tournament"].str.contains("Masters|Tour Finals")],
        ["Grand Slam", "Masters / Finals"], "ATP 250/500 + team")
    info["stage"] = np.where(m["round"].isin(["QF", "SF", "F"]), "QF-F", "earlier / RR")
    fav = np.maximum(prematch_price, 1 - prematch_price).reindex(info.index)
    info["favourite"] = pd.cut(fav, [0.5, 0.65, 0.8, 1.0], include_lowest=True,
                               labels=["close (<65%)", "65-80%", "heavy (>80%)"]).astype(str)
    info["period"] = m["date"].dt.year.astype(str) + "-H" + np.where(m["date"].dt.month <= 6, "1", "2")
    info["paris"] = np.where(m["tournament"] == "Paris Masters", "Paris Masters", "other")
    return info


def seed_consistency(seed_pnl: pd.DataFrame, a: str, others) -> pd.DataFrame:
    rows = []
    for b in others:
        d = seed_pnl[a] - seed_pnl[b]
        rows.append({"vs": b, "n_seeds": len(d), "mean_diff": float(d.mean()),
                     "min_diff": float(d.min()), "max_diff": float(d.max()),
                     "domain_better_share": float((d > 0).mean())})
    return pd.DataFrame(rows)


def pnl_consistency(pnl: pd.DataFrame, info: pd.DataFrame, a: str, others) -> pd.DataFrame:
    rows = []
    for b in others:
        d = pnl[a] - pnl[b]
        groups = [("all", "all", d.index)]
        groups += [(c, v, idx) for c in info.columns
                   for v, idx in info.loc[d.index].groupby(c).groups.items()]
        for col, val, idx in groups:
            x = d.loc[idx].to_numpy(float)
            lo, hi = bootstrap_mean(x)
            rows.append({"vs": b, "group": col, "value": val, "n": len(x), "mean_diff": float(x.mean()),
                         "ci_lo": lo, "ci_hi": hi, "domain_better_share": float((x > 0).mean())})
    return pd.DataFrame(rows)
