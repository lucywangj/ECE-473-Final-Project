"""Non-agent comparators, fit on train only and frozen (see PROTOCOL.md).

* simple: Gaussian around the mean available NWP forecast, with per-(station, kind, month)
  linear bias and residual sd fit on train target dates
* recal:  logistic recalibration of logit(mid), fit on train buckets (Mar–Jun 2026)

    python M3/ws14_agent/baselines.py  -> results/preds_simple.csv, results/preds_recal.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from common import DATA, HERE, TEST_END, TEST_START, TRAIN_END

FC = ["fc_ecmwf_ifs025", "fc_gfs_seamless", "fc_icon_seamless", "fc_gem_seamless", "fc_ncep_nbm_conus"]


def logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def mid(b):
    return (b.bid + b.ask) / 2


def simple(f, b):
    f = f.copy()
    f["m"] = f[FC].mean(axis=1)
    f["month"] = pd.to_datetime(f.date).dt.month
    tr = f[(f.date <= TRAIN_END) & f.m.notna() & f.y.notna()]
    params = {}
    for (st, k), g in tr.groupby(["station", "kind"]):
        a, c = np.polyfit(g.m, g.y, 1)
        res = g.y - (a * g.m + c)
        params[(st, k)] = (a, c, res.std())
    te = f[(f.date >= TEST_START) & (f.date <= TEST_END)].set_index(["station", "kind", "date"])
    out = {}
    for r in b.itertuples():
        key = (r.station, r.kind, r.date)
        a, c, s = params[(r.station, r.kind)]
        m = te.m.get(key, np.nan)
        if np.isnan(m):
            out[r.ticker] = np.nan
            continue
        mu = a * m + c
        out[r.ticker] = norm.cdf((r.hi + 0.5 - mu) / s) - norm.cdf((r.lo - 0.5 - mu) / s)
    return pd.Series(out)


def recal(b):
    tr = b[(b.date <= TRAIN_END) & b.bid.notna() & b.ask.notna() & (b.ask - b.bid <= 0.10)]
    lr = LogisticRegression(C=1e6).fit(logit(mid(tr)).to_frame(), (tr.result == "yes").astype(int))
    te = b[(b.date >= TEST_START) & (b.date <= TEST_END)]
    return pd.Series(lr.predict_proba(logit(mid(te)).fillna(0).to_frame())[:, 1], index=te.ticker.values), lr


if __name__ == "__main__":
    f = pd.read_csv(DATA / "built/features.csv")
    b = pd.read_csv(DATA / "built/buckets.csv")
    te = b[(b.date >= TEST_START) & (b.date <= TEST_END)]
    simple(f, te).rename("p").rename_axis("ticker").reset_index().to_csv(HERE / "results/preds_simple.csv", index=False)
    p, lr = recal(b)
    print("recal coef", lr.coef_, lr.intercept_)
    p.rename("p").rename_axis("ticker").reset_index().to_csv(HERE / "results/preds_recal.csv", index=False)
