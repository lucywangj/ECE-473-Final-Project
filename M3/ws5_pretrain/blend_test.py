"""Does the transformer add information beyond M3? 2024 validation only (no Kalshi data).

Blend: P = sigma(a + b*logit(p_M3) + c*logit(p_transformer)), compared with the same recalibration of M3 alone,
sigma(a + b*logit(p_M3)). Two-fold time cross-fit (fit Jan-Jun -> score Jul-Dec, and the reverse), so every
match is scored by a blend fit on the other half-year. Also the in-sample encompassing test (likelihood ratio
for c = 0). Kalshi-like levels only (G, M, 500, 250, F, Q), n = 4,189.

    python M3/ws5_pretrain/blend_test.py exp1b_tml_noctx_h40 exp1_tml_noctx
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parents[1] / "M3/cache/ws5_corpus"
LEVELS = {"G", "M", "500", "250", "F", "Q"}
EPS = 1e-6


def lg(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def ll(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


class Logit:
    """Unpenalised logistic regression with an intercept, log-likelihood and Wald CIs."""

    def __init__(self, y, X):
        self.m = LogisticRegression(penalty=None, max_iter=5000).fit(X, y)
        self.params = np.r_[self.m.intercept_, self.m.coef_.ravel()]
        p = self.m.predict_proba(X)[:, 1]
        self.llf = -ll(p, y).sum()
        Xc = np.c_[np.ones(len(X)), X]
        cov = np.linalg.inv(Xc.T @ (Xc * (p * (1 - p))[:, None]))
        se = np.sqrt(np.diag(cov))
        self.ci = np.c_[self.params - 1.96 * se, self.params + 1.96 * se]

    def predict(self, X):
        return self.m.predict_proba(X)[:, 1]


def fit_pred(Xtr, ytr, Xte):
    m = Logit(ytr, Xtr)
    return m.predict(Xte), m


def boot(x, n=4000, seed=0):
    x = np.asarray(x)
    b = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def main():
    m3 = pd.read_csv(CORPUS / "m3_val_preds.csv", parse_dates=["date"])
    m3 = m3[m3.level.isin(LEVELS)].set_index("match_key")
    lines = []
    for run in sys.argv[1:]:
        tf = pd.read_csv(HERE / "runs" / run / "val_tml_preds.csv").set_index("key").p_tf
        d = m3.join(tf, how="inner")
        y = d.y.values
        x_m3, x_tf = lg(d.p_m3.values), lg(d.p_tf.values)
        h1 = (d.date < "2024-07-01").values
        p_base, p_blend = np.zeros(len(d)), np.zeros(len(d))
        coefs = []
        for tr in (h1, ~h1):
            te = ~tr
            p_base[te], _ = fit_pred(x_m3[tr][:, None], y[tr], x_m3[te][:, None])
            p_blend[te], mb = fit_pred(np.c_[x_m3[tr], x_tf[tr]], y[tr], np.c_[x_m3[te], x_tf[te]])
            coefs.append(mb.params)
        dl = ll(p_blend, y) - ll(p_base, y)
        # in-sample encompassing test on all 2024
        m0 = Logit(y, x_m3[:, None])
        m1 = Logit(y, np.c_[x_m3, x_tf])
        lr = 2 * (m1.llf - m0.llf)
        c, (clo, chi) = m1.params[2], m1.ci[2]
        mb, lo, hi = boot(dl)
        lines += [f"## {run} (n = {len(d)})",
                  f"- raw log-loss: M3 {ll(d.p_m3, y).mean():.4f}, transformer {ll(d.p_tf, y).mean():.4f}, "
                  f"correlation of logits {np.corrcoef(x_m3, x_tf)[0, 1]:.3f}",
                  f"- cross-fit blend vs recalibrated M3: Δ log-loss {mb:+.4f} [{lo:+.4f}, {hi:+.4f}] "
                  f"(blend {ll(p_blend, y).mean():.4f}, M3 recalibrated {ll(p_base, y).mean():.4f})",
                  f"- blend weights by fold (const, M3, transformer): "
                  + "; ".join("(" + ", ".join(f"{v:+.3f}" for v in cf) + ")" for cf in coefs),
                  f"- in-sample encompassing: transformer coefficient {c:+.3f} [{clo:+.3f}, {chi:+.3f}], "
                  f"M3 coefficient {m1.params[1]:+.3f}, LR = {lr:.2f}, p = {chi2.sf(lr, 1):.4f}", ""]
    txt = "\n".join(lines)
    print(txt)
    (HERE / "runs" / "blend_test.md").write_text(txt)


if __name__ == "__main__":
    main()
