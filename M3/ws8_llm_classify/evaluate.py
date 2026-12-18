"""Evaluate the LLM-label features exactly as the README's fixed analysis plan says (no API calls).

1. Coverage per horizon and split.
2. Primary tests: y ~ logit(mid_H) + z(signal), LR test, signals d_bad_new, d_recovered, d_mental_neg,
   H in {T - 24 h, T}; Bonferroni alpha = 0.05 / 6. Secondary: + logit(p_ensemble) in the base.
3. Family ablations per horizon: L2 logistic (C = 1, standardised on the fit split),
   y ~ logit(mid_H) + logit(p_ensemble) + family features; fit Sep 2025 - Mar 2026, choose on Apr - Jul 2026,
   score the winner once on Aug - Nov 2026.
4. Market maker: ws3's early-window filter (via ws6's simulation code) with the T - 24 h winner's features
   turned into a price adjustment by the drift regression fit on the fit split; filter strategy chosen on val;
   scored once on test vs the model-only filter; 10 within-month shuffle placebos.

    python M3/ws8_llm_classify/evaluate.py
"""
from __future__ import annotations

import pickle
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3/ws6_early_news"))
sys.path.insert(0, str(ROOT / "M3/ws3_mm"))
import evaluate as E6  # noqa: E402  (ws6: MM simulation helpers)

OUT = HERE / "results"

IN = OUT  # inputs are always read from results/
NET = os.environ.get("MM_FEE") == "net"  # MM PnL after Kalshi's maker fee (0.0175*P*(1-P) per contract)
if NET:
    OUT = HERE / "results_net"
    OUT.mkdir(exist_ok=True)
PRIMARY = ["d_bad_new", "d_recovered", "d_mental_neg"]
FAMILIES = {
    "fitness": ["d_bad_new", "d_recovered"],
    "form": ["d_form_pos", "d_form_neg"],
    "mental": ["d_mental_pos", "d_mental_neg"],
    "motivation": ["d_motivation_pos"],
    "conditions": ["d_conditions"],
    "attention": ["d_n_units"],
}
MIDCOL = {"H24": "m24", "T": "mid"}
ALPHA = 0.05
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot(x, n=4000, seed=0):
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fit_mle(X, y):
    m = LogisticRegression(penalty=None, max_iter=2000).fit(X, y)
    Xc = np.c_[np.ones(len(X)), X]
    b = np.r_[m.intercept_, m.coef_[0]]
    p = 1 / (1 + np.exp(-Xc @ b))
    cov = np.linalg.inv(Xc.T @ (Xc * (p * (1 - p))[:, None]))
    return m, b, np.sqrt(np.diag(cov)), -ll(m.predict_proba(X)[:, 1], y).sum()


# ------------------------------------------------------------------ 1. coverage
def coverage(F):
    rows = []
    for hz, f in F.items():
        for sp in ("fit", "val", "test", "all"):
            g = f if sp == "all" else f[f.split == sp]
            v = g[g[MIDCOL[hz]].notna()]
            rows.append(dict(horizon=hz, split=sp, events=len(g), valid_mid=len(v),
                             any_unit=int((v.n_news_units + v.n_bsky_units > 0).sum()),
                             any_bad_new=int(v.any_bad_new.sum()), any_recovered=int(v.any_recovered.sum()),
                             any_mental_neg=int(v.any_mental_neg.sum()),
                             nonzero_d_bad_new=int((v.d_bad_new != 0).sum())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. primary tests
def primary(F):
    rows = []
    for hz, f in F.items():
        s = f[f[MIDCOL[hz]].notna()]
        y = s.y.values
        for base, bX in (("market", logit(s[MIDCOL[hz]])[:, None]),
                         ("market+model", np.c_[logit(s[MIDCOL[hz]]), logit(s.p_ensemble)])):
            *_, l0 = fit_mle(bX, y)
            for sig in PRIMARY:
                x = s[sig].values.astype(float)
                zx = (x - x.mean()) / x.std()
                _, b, se, l1 = fit_mle(np.c_[bX, zx], y)
                st = 2 * (l1 - l0)
                rows.append(dict(horizon=hz, base=base, signal=sig, n=len(s), n_nonzero=int((x != 0).sum()),
                                 coef_per_sd=b[-1], ci_lo=b[-1] - 1.96 * se[-1], ci_hi=b[-1] + 1.96 * se[-1],
                                 lr_stat=st, p_value=chi2.sf(st, 1)))
    r = pd.DataFrame(rows)
    r["bonferroni_sig"] = (r.base == "market") & (r.p_value < ALPHA / 6)
    return r


# ------------------------------------------------------------------ 3. ablations
def configs():
    fam = list(FAMILIES)
    c = {"base": []}
    c.update({f"+{k}": [k] for k in fam})
    c["all"] = fam
    c.update({f"all-{k}": [x for x in fam if x != k] for k in fam})
    return c


def fit_predict(tr, te, cols):
    sc = StandardScaler().fit(tr[cols])
    m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(tr[cols]), tr.y)
    return m.predict_proba(sc.transform(te[cols]))[:, 1]


def ablations(F):
    rows, chosen = [], {}
    for hz, f in F.items():
        mc = MIDCOL[hz]
        s = f[f[mc].notna()].copy()
        s["l_mid"], s["l_model"] = logit(s[mc]), logit(s.p_ensemble)
        tr, va, te = (s[s.split == k] for k in ("fit", "val", "test"))
        base_cols = ["l_mid", "l_model"]
        pv = {}
        for name, fams in configs().items():
            cols = base_cols + [c for k in fams for c in FAMILIES[k]]
            pv[name] = (cols, fit_predict(tr, va, cols))
        lb = ll(pv["base"][1], va.y.values)
        for name, (cols, p) in pv.items():
            d = ll(p, va.y.values) - lb
            m, lo, hi = boot(d)
            rows.append(dict(horizon=hz, config=name, n_fit=len(tr), n_val=len(va), val_ll=float(ll(p, va.y.values).mean()),
                             val_delta_vs_base=m, ci_lo=lo, ci_hi=hi))
        r = pd.DataFrame([x for x in rows if x["horizon"] == hz])
        win = r.sort_values("val_ll").config.iloc[0]
        cols = pv[win][0]
        pt, pb = fit_predict(tr, te, cols), fit_predict(tr, te, base_cols)
        d = ll(pt, te.y.values) - ll(pb, te.y.values)
        dm = ll(pt, te.y.values) - ll(te[mc].clip(1e-6, 1 - 1e-6).values, te.y.values)
        chosen[hz] = dict(horizon=hz, winner=win, features=cols, n_test=len(te),
                          test_ll_winner=float(ll(pt, te.y.values).mean()), test_ll_base=float(ll(pb, te.y.values).mean()),
                          test_ll_market=float(ll(te[mc].values, te.y.values).mean()),
                          test_delta_vs_base=boot(d), test_delta_vs_market=boot(dm))
    return pd.DataFrame(rows), chosen


# ------------------------------------------------------------------ 4. market maker (T - 24 h)
def mm(F, feats, prep, label):
    d = F["H24"].copy()
    d = d[d.m24.notna()].reset_index(drop=True)  # same valid-book rule as the ablation sample
    tr = d[d.split == "fit"]
    std = {c: (tr[c].mean(), tr[c].std() if tr[c].std() > 0 else 1.0) for c in feats}
    variants = {"model_only": d.p_ensemble.values}
    if feats:
        b1, beta = E6.fit_beta(tr, feats, std)
        variants[label] = E6.p_eff(d, feats, std, b1, beta)
        rng = np.random.default_rng(473)
        for k in range(10):
            sh = d.copy()
            for _, g in sh.groupby("month"):
                idx = g.index.values
                sh.loc[idx, feats] = sh.loc[rng.permutation(idx), feats].values
            b1p, betap = E6.fit_beta(sh[sh.split == "fit"], feats, std)
            variants[f"placebo_{k}"] = E6.p_eff(sh, feats, std, b1p, betap)
    names = list(variants)
    P = np.column_stack([variants[n] for n in names])
    tasks = [(r.event_ticker, r.y, list(P[i])) for i, r in enumerate(d.itertuples(index=False))]
    with Pool(8, initializer=E6._init, initargs=(prep,)) as pool:
        res = dict(pool.map(E6._sim_event, tasks, chunksize=20))
    pnl = np.stack([res[e] for e in d.event_ticker])  # (events, variants, strategies)
    is_va, is_te = (d.split == "val").values, (d.split == "test").values
    sel = {n: int(np.argmax(pnl[is_va, j].mean(0))) for j, n in enumerate(names)}
    ref = pnl[is_te, 0, sel["model_only"]]
    out = []
    for j, n in enumerate(names):
        x = pnl[is_te, j, sel[n]]
        out.append(dict(variant=n, strategy=E6.FILTER_GRID[sel[n]]["name"], val_pnl=float(pnl[is_va, j, sel[n]].mean()),
                        test_n=int(is_te.sum()), test=boot(x), diff_vs_model_only=boot(x - ref),
                        share_test_events_changed=float((np.abs(variants[n] - variants["model_only"]) > 1e-12)[is_te].mean())))
    return pd.DataFrame(out)


def main():
    F = {hz: pd.read_csv(IN / f"features_{hz}.csv.gz", parse_dates=["settle", "T"]) for hz in ("H24", "T")}
    for f in F.values():
        f["month"] = f.settle.dt.to_period("M").astype(str)

    cov = coverage(F)
    cov.to_csv(OUT / "coverage.csv", index=False)
    log("== 1. coverage (events with a valid book at H) ==\n" + cov.to_string(index=False))

    pr = primary(F)
    pr.to_csv(OUT / "primary_tests.csv", index=False)
    log(f"\n== 2. primary tests (Bonferroni alpha = {ALPHA / 6:.4f}, applies to base = market) ==\n"
        + pr.round(4).to_string(index=False))

    ab, chosen = ablations(F)
    ab.to_csv(OUT / "ablations_val.csv", index=False)
    log("\n== 3. ablations: validation (Apr-Jul 2026) delta log-loss vs market+model ==\n"
        + ab.round(4).to_string(index=False))
    ch = pd.DataFrame(chosen.values())
    ch.to_csv(OUT / "ablations_test.csv", index=False)
    for c in chosen.values():
        log(f"{c['horizon']}: winner {c['winner']} -> TEST (Aug-Nov, n={c['n_test']}) delta vs market+model "
            f"{c['test_delta_vs_base'][0]:+.4f} [{c['test_delta_vs_base'][1]:+.4f}, {c['test_delta_vs_base'][2]:+.4f}]; "
            f"vs market {c['test_delta_vs_market'][0]:+.4f} [{c['test_delta_vs_market'][1]:+.4f}, {c['test_delta_vs_market'][2]:+.4f}]")

    with open(ROOT / "M3/ws3_mm/cache/events.pkl", "rb") as fh:
        _, _, prep = pickle.load(fh)
    win = chosen["H24"]
    feats = [c for c in win["features"] if c.startswith("d_")]
    m = mm(F, feats, prep, f"model+{win['winner']}")
    m.to_csv(OUT / "mm_test.csv", index=False)
    log(f"\n== 4. MM early window, test period (plan: T-24h winner = {win['winner']}) ==\n" + m.to_string(index=False))
    if not feats:
        log("T-24h winner has no LLM features: the planned MM test equals model-only. "
            "EXPLORATORY (not in the plan): same test with the fitness family.")
        mx = mm(F, FAMILIES["fitness"], prep, "model+fitness (exploratory)")
        mx.to_csv(OUT / "mm_exploratory_fitness.csv", index=False)
        log(mx.to_string(index=False))

    rare = []
    for hz, f in F.items():
        for c in ("practice_any", "schedule", "offcourt", "coaching"):
            rare.append(dict(horizon=hz, field=c, events_any_side=int(f[f"any_{c}"].sum()),
                             events_nonzero_diff=int((f[f"d_{c}"] != 0).sum())))
    rare = pd.DataFrame(rare)
    rare.to_csv(OUT / "rare_fields.csv", index=False)
    log("\n== rare fields (descriptive) ==\n" + rare.to_string(index=False))
    (OUT / "evaluate_log.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
