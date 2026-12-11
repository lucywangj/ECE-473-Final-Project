"""ws11 add-on: one shared LLM-news adjustment on top of Josh's network's pre-match forecast.

logit(p_news) = logit(p_network) + beta . (d_bad_new, d_recovered, d_mental_neg), no intercept, fit on train.
Plan in README.md ("Add-on: LLM news signals").

    .venv/bin/python -I M3/ws11_tour_finetune/news.py
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import evaluate as E  # noqa: E402

SIGS = ["d_bad_new", "d_recovered", "d_mental_neg"]
LLM = E.M3 / "ws8_llm_classify/results"
OUT = E.OUT / "news"
OUT.mkdir(exist_ok=True)
LOGF = open(OUT / "log.txt", "w")


def log(*a):
    print(*a, flush=True)
    print(*a, file=LOGF, flush=True)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_offset(off, X, y, iters=50):
    """Logistic regression with a fixed offset and no intercept (Newton). Returns beta and Wald SEs."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(off + X @ b)))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-8 * np.eye(len(b))
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


def main():
    d = E.load()
    tr, te = (d.period == "train").values, (d.period == "test").values
    rows, betas = [], []
    for hz in ("T", "H24"):
        f = pd.read_csv(LLM / f"features_{hz}.csv.gz").set_index("event_ticker")[SIGS]
        X = f.reindex(d.event_ticker).fillna(0.0).values
        log(f"[{hz}] events with any news signal: train {int((X[tr] != 0).any(1).sum())}, "
            f"test {int((X[te] != 0).any(1).sum())}")
        for net in ("pA", "pB"):
            off = logit(d[net].values)
            b, se = fit_offset(off[tr], X[tr], d.y.values[tr])
            betas.append(dict(horizon=hz, network=net, **{f"b_{s}": v for s, v in zip(SIGS, b)},
                              **{f"se_{s}": v for s, v in zip(SIGS, se)}))
            pn = 1 / (1 + np.exp(-(off + X @ b)))
            d[f"{net}_news_{hz}"] = pn
            s = d[te]
            for metric, fn in (("brier", E.brier), ("logloss", E.nll)):
                base, new, kal = fn(s[net].values, s.y.values), fn(pn[te], s.y.values), fn(s.mid.values, s.y.values)
                for lab, x in (("network+news - network", new - base), ("network+news - Kalshi", new - kal)):
                    m, lo, hi = E.boot_mean(x)
                    rows.append(dict(test="N1" if hz == "T" else "N2", horizon=hz, network=net, metric=metric,
                                     comparison=lab, n_test=int(te.sum()), diff=m, ci_lo=lo, ci_hi=hi,
                                     events_changed=int((np.abs(pn[te] - s[net].values) > 1e-9).sum())))
    betas, fc = pd.DataFrame(betas), pd.DataFrame(rows)
    betas.to_csv(OUT / "betas.csv", index=False)
    fc.to_csv(OUT / "forecast_tests.csv", index=False)
    log("\n== shared news coefficients (log-odds per item, fit on train) ==\n", betas.round(4).to_string(index=False))
    log("\n== forecasts, test period: mean difference [95% CI] ==\n", fc.round(4).to_string(index=False))

    # N3: market maker, early window, network A vs network A + news at T-24h
    with open(E.M3 / "ws3_mm/cache/events.pkl", "rb") as fh:
        prep = pickle.load(fh)[2]
    dm = d.assign(pA=d["pA"], pB=d["pA_news_H24"])
    mm, sel = E.mm_tests(dm, prep, "early")
    ren = {"filter_A": "filter_network", "filter_B": "filter_network+news",
           "M1 filter_A-baseline": "filter_network - baseline", "M2 filter_B-baseline": "filter_network+news - baseline",
           "M3 filter_B-filter_A": "N3 filter_network+news - filter_network"}
    mm["comparison"], sel["variant"] = mm.comparison.replace(ren), sel.variant.replace(ren)
    mm.to_csv(OUT / "mm_tests.csv", index=False)
    sel.to_csv(OUT / "mm_selected.csv", index=False)
    log("\n== market maker, early window: configurations chosen on train ==\n", sel.round(3).to_string(index=False))
    log("\n== market maker, early window: test $ per event [95% CI] ==\n", mm.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
