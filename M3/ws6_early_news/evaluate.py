"""Pre-registered tests (a) drift, (b) outcome residual, (c) early-window market maker. See README.

Inputs: results/events_h24.csv.gz (signals.py), M3/ws3_mm/cache/events.pkl (ws3's prepared tape).
Outputs: results/drift_tests.csv, residual_tests.csv, llm_pilot.csv, mm_grid_train.csv, mm_test.csv,
mm_placebo.csv, betas.csv, evaluate_log.txt.
Run from the repo root:  .venv/bin/python M3/ws6_early_news/evaluate.py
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3/ws3_mm"))
import mmsim as M  # noqa: E402

OUT = HERE / "results"

IN = OUT  # inputs are always read from results/
NET = os.environ.get("MM_FEE") == "net"  # MM PnL after Kalshi's maker fee (0.0175*P*(1-P) per contract)
if NET:
    OUT = HERE / "results_net"
    OUT.mkdir(exist_ok=True)
REGEX = ["d_n_art", "d_injury", "d_withdrawal", "d_fatigue", "d_pos_form", "d_neg_form", "d_coaching"]
BSKY = ["d_bsky_all", "d_bsky_inj"]
SIGS = REGEX + BSKY
ALPHA = 0.05
NB = 2000
N_PLACEBO = 10
LOG = []
pd.set_option("display.width", 220, "display.max_columns", 30)


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def z(x):
    x = np.asarray(x, float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x * 0


def ols_hc1(X, y):
    X = np.column_stack([np.ones(len(y)), X])
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    e = y - X @ b
    n, k = X.shape
    V = XtX @ (X.T * e ** 2) @ X @ XtX * n / (n - k)
    return b, np.sqrt(np.diag(V))


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# ------------------------------------------------------------------ (a) drift
def drift_tests(d):
    rows = []
    for end, lab in (("m6", "D6 (T-24h -> T-6h)"), ("mT", "DT (T-24h -> T)")):
        s = d[d.m24.notna() & d[end].notna()]
        D = (s[end] - s.m24).values
        x1 = (s.p_ensemble - s.m24).values
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(s), (NB, len(s)))
        for sig in SIGS:
            zz = z(s[sig])
            if zz.std() == 0:
                continue
            b, se = ols_hc1(np.c_[x1, zz], D)
            bb = np.array([np.linalg.lstsq(np.c_[np.ones(len(i)), x1[i], zz[i]], D[i], rcond=None)[0][2] for i in idx])
            rows.append(dict(endpoint=lab, signal=sig, n=len(s), n_nonzero=int((s[sig] != 0).sum()),
                             model_slope=b[1], b_signal_cents_per_sd=100 * b[2],
                             ci_lo=100 * np.percentile(bb, 2.5), ci_hi=100 * np.percentile(bb, 97.5),
                             p_value=2 * norm.sf(abs(b[2] / se[2]))))
    r = pd.DataFrame(rows)
    r["bonferroni_sig"] = r.p_value < ALPHA / len(SIGS)
    return r


# ------------------------------------------------------------------ (b) residual
def lr_test(base_X, x, y):
    b0 = LogisticRegression(C=np.inf, max_iter=1000).fit(base_X, y)
    l0 = -ll(b0.predict_proba(base_X)[:, 1], y).sum()
    X = np.c_[base_X, x]
    b1 = LogisticRegression(C=np.inf, max_iter=1000).fit(X, y)
    l1 = -ll(b1.predict_proba(X)[:, 1], y).sum()
    st = 2 * (l1 - l0)
    return b1.coef_[0][-1], st, chi2.sf(st, 1)


def residual_tests(d, sigs, label):
    s = d[d.m24.notna()]
    y = s.y.values
    rows = []
    for base, bX in (("market", logit(s.m24)[:, None]), ("market+model", np.c_[logit(s.m24), logit(s.p_ensemble)])):
        for sig in sigs:
            zz = z(s[sig])
            if zz.std() == 0:
                continue
            c, st, p = lr_test(bX, zz, y)
            rows.append(dict(sample=label, base=base, signal=sig, n=len(s), n_nonzero=int((s[sig] != 0).sum()),
                             coef_per_sd=c, lr_stat=st, p_value=p))
    r = pd.DataFrame(rows)
    r["bonferroni_sig"] = r.p_value < ALPHA / len(SIGS)
    return r


# ------------------------------------------------------------------ (c) market maker
FILTER_GRID = [s for s in M.strategy_grid() if s["family"] == "filter"]
_PREP = None


def _init(prep):
    global _PREP
    _PREP = prep


def _sim_event(args):
    ev, y, p_vec = args  # p_vec: list of p_eff values to evaluate (one per variant)
    e = _PREP.get((ev, "early"))
    out = np.zeros((len(p_vec), len(FILTER_GRID)))
    if e is None or e["n"] == 0:
        return ev, out
    for i, p in enumerate(p_vec):
        row = {"p_ensemble": p}
        for j, s in enumerate(FILTER_GRID):
            fair, hb, ha = M.quote_params(e, row, s)
            fl = M.simulate(e, fair, hb, ha, skew=s["skew"], max_inv=s["max_inv"], fill="base")
            sm = M.summarize(e, fl, y)[0]
            out[i, j] = sm["pnl"] - (sm["maker_fee"] if NET else 0.0)
    return ev, out


def fit_beta(tr, cols, std):
    """D6 ~ (p - m24) + sum_k z_k on training events; returns b1 and beta (per z unit)."""
    s = tr[tr.m24.notna() & tr.m6.notna()]
    Z = np.column_stack([(s[c] - std[c][0]) / std[c][1] for c in cols])
    b, _ = ols_hc1(np.c_[s.p_ensemble - s.m24, Z], (s.m6 - s.m24).values)
    return b[1], b[2:]


def p_eff(d, cols, std, b1, beta):
    Z = np.column_stack([(d[c] - std[c][0]) / std[c][1] for c in cols])
    return np.clip(d.p_ensemble.values + Z @ beta / b1, 0.001, 0.999)


def boot(x, n=4000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def mm_tests(d, prep):
    tr = d[d.period == "train"]
    std = {c: (tr[c].mean(), tr[c].std() if tr[c].std() > 0 else 1.0) for c in SIGS}
    variants = {"model_only": d.p_ensemble.values}
    betas = []
    for name, cols in (("model+regex", REGEX), ("model+bluesky", BSKY)):
        b1, beta = fit_beta(tr, cols, std)
        variants[name] = p_eff(d, cols, std, b1, beta)
        betas.append(dict(variant=name, b1=b1, **{f"beta_{c}": v for c, v in zip(cols, beta)}))
    rng = np.random.default_rng(473)
    for k in range(N_PLACEBO):
        for name, cols in (("placebo_regex", REGEX), ("placebo_bluesky", BSKY)):
            sh = d.copy()
            for m, g in sh.groupby("month"):
                idx = g.index.values
                sh.loc[idx, cols] = sh.loc[rng.permutation(idx), cols].values
            b1, beta = fit_beta(sh[sh.period == "train"], cols, std)
            variants[f"{name}_{k}"] = p_eff(sh, cols, std, b1, beta)
    pd.DataFrame(betas).to_csv(OUT / "betas.csv", index=False)
    log("\n== (c) drift betas fit on train (b1 = model slope; beta per train-SD) ==\n",
        pd.DataFrame(betas).round(4).to_string(index=False))

    names = list(variants)
    P = np.column_stack([variants[n] for n in names])
    tasks = []
    base = variants["model_only"]
    for i, r in enumerate(d.itertuples(index=False)):
        # variants identical to model_only for this event are not re-simulated
        uniq = [base[i]] + [P[i, j] for j in range(1, len(names)) if P[i, j] != base[i]]
        tasks.append((r.event_ticker, r.y, uniq))
    with Pool(8, initializer=_init, initargs=(prep,)) as pool:
        res = dict(pool.map(_sim_event, tasks, chunksize=20))
    # expand back to (event, variant, config)
    pnl = np.zeros((len(d), len(names), len(FILTER_GRID)))
    for i, r in enumerate(d.itertuples(index=False)):
        out = res[r.event_ticker]
        k = 1
        pnl[i, 0] = out[0]
        for j in range(1, len(names)):
            if P[i, j] != base[i]:
                pnl[i, j] = out[k]
                k += 1
            else:
                pnl[i, j] = out[0]
    is_tr = (d.period == "train").values
    sel, rows = {}, []
    for j, n in enumerate(names):
        tm = pnl[is_tr, j].mean(0)
        sel[n] = int(np.argmax(tm))
        if not n.startswith("placebo"):
            for c, s in enumerate(FILTER_GRID):
                rows.append(dict(variant=n, strategy=s["name"], train_pnl=tm[c]))
    pd.DataFrame(rows).to_csv(OUT / "mm_grid_train.csv", index=False)
    te = ~is_tr
    ref = pnl[te, 0, sel["model_only"]]
    out = []
    for j, n in enumerate(names):
        x = pnl[te, j, sel[n]]
        m, lo, hi = boot(x)
        dm, dlo, dhi = boot(x - ref)
        dd = x - ref
        bm = dd[np.random.default_rng(1).integers(0, len(dd), (4000, len(dd)))].mean(1)
        blo, bhi = np.percentile(bm, 100 * ALPHA / 4), np.percentile(bm, 100 - 100 * ALPHA / 4)
        out.append(dict(variant=n, strategy=FILTER_GRID[sel[n]]["name"], train_pnl=pnl[is_tr, j, sel[n]].mean(),
                        test_n=int(te.sum()), test_pnl=m, ci_lo=lo, ci_hi=hi, diff_vs_model_only=dm,
                        diff_lo=dlo, diff_hi=dhi, diff_lo_bonf=blo, diff_hi_bonf=bhi,
                        bonferroni_sig=bool(n != "model_only" and (blo > 0 or bhi < 0)),
                        share_events_changed=float((np.abs(variants[n] - base) > 1e-12)[te].mean())))
    out = pd.DataFrame(out)
    real = out[~out.variant.str.startswith("placebo")].copy()
    plc = out[out.variant.str.startswith("placebo")].copy()
    plc["source"] = plc.variant.str.extract(r"placebo_(\w+)_\d+")[0]
    return real, plc


def main():
    d = pd.read_csv(IN / "events_h24.csv.gz", parse_dates=["settle", "T", "H"])
    if "month" not in d or d.month.isna().any():
        d["month"] = d.settle.dt.to_period("M").astype(str)
    for c in SIGS:
        d[c] = d[c].fillna(0.0)
    log(f"events {len(d)}; valid mid at T-24h {d.m24.notna().sum()}; with T-6h {(d.m24.notna() & d.m6.notna()).sum()}")

    a = drift_tests(d)
    a.to_csv(OUT / "drift_tests.csv", index=False)
    log("\n== (a) drift: b2 in cents per SD [95% CI], HC1 p; Bonferroni alpha = 0.05/9 ==\n",
        a.round(4).to_string(index=False))

    b = residual_tests(d, SIGS, "all")
    b.to_csv(OUT / "residual_tests.csv", index=False)
    log("\n== (b) outcome residual at T-24h (LR test) ==\n", b.round(4).to_string(index=False))

    pil = d[d.in_llm_pilot.fillna(False).astype(bool)].copy()
    pil["llm_d_score"] = pil.llm_d_score.fillna(0.0)
    rows = []
    s = pil[pil.m24.notna()]
    if len(s) > 10 and s.llm_d_score.std() > 0:
        c, st, p = lr_test(logit(s.m24)[:, None], z(s.llm_d_score), s.y.values)
        rows.append(dict(test="residual y~logit(m24)+d_score", n=len(s), n_nonzero=int((s.llm_d_score != 0).sum()),
                         coef=c, p_value=p))
        s2 = s[s.m6.notna()]
        bb, se = ols_hc1(np.c_[s2.p_ensemble - s2.m24, z(s2.llm_d_score)], (s2.m6 - s2.m24).values)
        rows.append(dict(test="drift D6 ~ (p-m24) + d_score (cents/SD)", n=len(s2),
                         n_nonzero=int((s2.llm_d_score != 0).sum()), coef=100 * bb[2],
                         p_value=2 * norm.sf(abs(bb[2] / se[2]))))
    lp = pd.DataFrame(rows)
    lp.to_csv(OUT / "llm_pilot.csv", index=False)
    log("\n== LLM pilot d_score at T-24h (not in the Bonferroni family) ==\n", lp.round(4).to_string(index=False))

    with open(ROOT / "M3/ws3_mm/cache/events.pkl", "rb") as f:
        _, _, prep = pickle.load(f)
    real, plc = mm_tests(d, prep)
    real.to_csv(OUT / "mm_test.csv", index=False)
    plc.to_csv(OUT / "mm_placebo.csv", index=False)
    log("\n== (c) early-window MM, TEST period, strategy chosen on train ==\n", real.round(3).to_string(index=False))
    summ = plc.groupby("source").diff_vs_model_only.describe()
    log("\n== (c) placebo: test diff vs model-only filter over 10 shuffles ==\n", summ.round(3).to_string())
    for src, n in (("regex", "model+regex"), ("bluesky", "model+bluesky")):
        v = real.loc[real.variant == n, "diff_vs_model_only"].iloc[0]
        pl = plc[plc.source == src].diff_vs_model_only
        log(f"{n}: real diff {v:+.3f}; placebo rank: {int((pl >= v).sum())} of {len(pl)} placebos >= real")
    (OUT / "evaluate_log.txt").write_text("\n".join(LOG))


if __name__ == "__main__":
    main()
