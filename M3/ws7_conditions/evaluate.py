"""Pre-registered tests (README): (a) residual LR tests, (b) rolling stacks, (c) heat on TML 2024.
Test (d), the taker backtest, runs only if something survives (a) or (b); see the README.

    python M3/ws7_conditions/evaluate.py   ->  M3/ws7_conditions/results/*.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3/ws1_news"))
sys.path.insert(0, str(ROOT / "M3"))
import link_news as L  # noqa: E402
from kalshi_bench import evaluate as ev  # noqa: E402
from kalshi_bench.models import _augment, _prep, _swap, make_models  # noqa: E402

W = ROOT / "data/weather"
RES = HERE / "results"
FEATS = ["heat_daily", "heat_start", "d_turn", "d_late", "d_consec", "d_prevlen"]
FAMILIES = {"heat": FEATS[:2], "schedule": FEATS[2:], "all": FEATS}
ALPHA = 0.05 / len(FEATS)
VAL_LEVELS = {"G", "M", "500", "250", "F", "Q"}


def asof(g, t):
    g = g[(g.t <= t) & (g.yes_bid_close >= 0.01) & (g.yes_ask_close <= 0.99) & (g.yes_ask_close > g.yes_bid_close)]
    if len(g) == 0:
        return np.nan
    r = g.iloc[-1]
    return 0.5 * (r.yes_bid_close + r.yes_ask_close)


def loglik(X, y):
    lr = LogisticRegression(penalty=None, max_iter=2000).fit(X, y)
    p = np.clip(lr.predict_proba(X)[:, 1], 1e-9, 1 - 1e-9)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))), lr


def lr_test(base: np.ndarray, f: np.ndarray, y: np.ndarray):
    if np.nanstd(f) == 0:
        return dict(coef_per_sd=np.nan, lr=np.nan, p=np.nan, n_nonzero=int((f != 0).sum()))
    z = (f - f.mean()) / f.std()
    l0, _ = loglik(base, y)
    l1, m = loglik(np.c_[base, z], y)
    stat = 2 * (l1 - l0)
    return dict(coef_per_sd=float(m.coef_[0][-1]), lr=stat, p=float(chi2.sf(stat, 1)), n_nonzero=int((f != 0).sum()))


def rolling(df, mid_col, cols, min_train=600):
    out = pd.Series(np.nan, index=df.index)
    for m in sorted(df.month.unique()):
        tr, te = df[df.month < m], df[df.month == m]
        if len(tr) < min_train or len(te) == 0:
            continue
        mu, sd = tr[cols].mean(), tr[cols].std().replace(0, 1)
        Xtr = np.c_[ev.logit(tr[mid_col]), (tr[cols] - mu) / sd]
        Xte = np.c_[ev.logit(te[mid_col]), (te[cols] - mu) / sd]
        out[te.index] = LogisticRegression(C=10.0, max_iter=2000).fit(Xtr, tr.y).predict_proba(Xte)[:, 1]
    return out


def kalshi_tests():
    e = L.load_events()
    k = pd.read_pickle(W / "kalshi_feats.pkl")
    df = e.merge(k, on="event_ticker", how="left")
    candles = L.load_candles_all()
    df["mid24"] = [asof(candles[t], T - pd.Timedelta(hours=24)) if t in candles else np.nan
                   for t, T in zip(df.ticker, df["T"])]
    y = df.y.values.astype(int)
    rows = []
    for f in FEATS:
        for spec, base_cols, hz in (("mid_T", ["mid"], "T"), ("mid_T + model", ["mid", "p_ensemble"], "T"),
                                    ("mid_T-24h", ["mid24"], "T24")):
            s = df[df[base_cols].notna().all(axis=1)]
            base = np.column_stack([ev.logit(s[c]) for c in base_cols])
            r = lr_test(base, s[f"{f}_{hz}"].values.astype(float), s.y.values.astype(int))
            rows.append(dict(feature=f, spec=spec, n=len(s), **r))
    a = pd.DataFrame(rows)
    a["bonferroni"] = a.p < ALPHA
    a.to_csv(RES / "residual_tests.csv", index=False)

    rows = []
    for hz, mid_col in (("T", "mid"), ("T-24h", "mid24")):
        s = df[df[mid_col].notna()].copy()
        sfx = "T" if hz == "T" else "T24"
        for fam, cols in FAMILIES.items():
            c = [f"{x}_{sfx}" for x in cols]
            p = rolling(s, mid_col, c)
            ok = p.notna()
            d = ev.logloss(p[ok], s.y[ok]) - ev.logloss(s[mid_col][ok], s.y[ok])
            m, lo, hi = ev.boot_ci(d)
            rows.append(dict(horizon=hz, family=fam, n=int(ok.sum()), dlogloss_vs_market=m, ci_lo=lo, ci_hi=hi))
    b = pd.DataFrame(rows)
    b.to_csv(RES / "stacks.csv", index=False)

    out = df[df.indoor_y == 0] if "indoor_y" in df else df[df.indoor == 0]
    cov = dict(events=len(df), outdoor=int(len(out)), with_forecast=int(df.app_max.notna().sum()),
               hot_daily=int(df.hot_daily.sum()), hot_start=int(df.hot_start.sum()),
               night=int(df.night.sum()), with_mid24=int(df.mid24.notna().sum()),
               prev_within_96h_T=int(df.has_prev_T.sum()), prev_within_96h_T24=int(df.has_prev_T24.sum()),
               d_late_nonzero_T=int((df.d_late_T != 0).sum()), d_consec_nonzero_T=int((df.d_consec_T != 0).sum()))
    return a, b, cov, df


def tml_2024():
    heat = pd.read_pickle(W / "tml_heat.pkl")
    f = pd.read_pickle(ROOT / "M3/cache/features_tuned.pkl")
    hp = json.loads((ROOT / "M3/results/tuning/tuned_params.json").read_text())["model_params"]
    tr = f[(f.date >= "2016-01-01") & (f.date < "2023-12-25")]
    va = f[(f.date >= "2024-01-01") & (f.date < "2025-01-01")].copy()
    ps = []
    for name, (cols, mk) in make_models(hp=hp).items():
        if name not in ("logistic_full", "gbm", "mlp"):
            continue
        X, yy = _augment(_prep(tr, cols), tr.y.values.astype(int))
        mdl = mk().fit(X, yy)
        Xv = _prep(va, cols)
        ps.append(0.5 * (mdl.predict_proba(Xv)[:, 1] + 1 - mdl.predict_proba(_swap(Xv))[:, 1]))
    va["p_m3"] = np.mean(ps, axis=0)
    h = heat.set_index("match_key")
    va["F1"] = (h.hot * (h.resp_1 - h.resp_2)).reindex(va.match_key).fillna(0).values
    va = va[va.level.isin(VAL_LEVELS)]
    y = va.y.values.astype(int)
    rows = [dict(spec="y ~ logit(p_elo) + F1", n=len(va), **lr_test(ev.logit(va.p_elo.values)[:, None], va.F1.values, y)),
            dict(spec="y ~ logit(p_M3) + F1", n=len(va), **lr_test(ev.logit(va.p_m3.values)[:, None], va.F1.values, y))]
    # out of sample: fit on 2019-2023, score 2024 against recalibrated Elo fit on the same years
    t = heat[(heat.date >= "2019-01-01") & (heat.date < "2023-12-25") & heat.level.isin(VAL_LEVELS)].copy()
    t["F1"] = t.hot * (t.resp_1 - t.resp_2)
    v = heat.set_index("match_key").loc[va.match_key]
    vF1 = (v.hot * (v.resp_1 - v.resp_2)).values
    sd = t.F1.std()
    m0 = LogisticRegression(penalty=None).fit(ev.logit(t.p_elo.values)[:, None], t.y)
    m1 = LogisticRegression(penalty=None).fit(np.c_[ev.logit(t.p_elo.values), t.F1 / sd], t.y)
    p0 = m0.predict_proba(ev.logit(va.p_elo.values)[:, None])[:, 1]
    p1 = m1.predict_proba(np.c_[ev.logit(va.p_elo.values), vF1 / sd])[:, 1]
    m, lo, hi = ev.boot_ci(ev.logloss(p1, y) - ev.logloss(p0, y))
    oos = dict(spec="OOS: Elo + F1 fit 2019-2023, scored 2024, minus Elo alone", n=len(va),
               coef_per_sd=float(m1.coef_[0][1]), dlogloss=m, ci_lo=lo, ci_hi=hi,
               hot_matches_2024=int((v.hot == 1).sum()))
    c = pd.DataFrame(rows + [oos])
    c.to_csv(RES / "tml2024_heat.csv", index=False)
    return c


def main():
    pd.set_option("display.width", 200)
    a, b, cov, _ = kalshi_tests()
    print("coverage", json.dumps(cov))
    (RES / "coverage.json").write_text(json.dumps(cov, indent=2))
    print(a.round(4).to_string(index=False))
    print(b.round(4).to_string(index=False))
    print(tml_2024().round(4).to_string(index=False))


if __name__ == "__main__":
    main()
