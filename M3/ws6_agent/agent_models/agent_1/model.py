"""Kalshi daily temperature forecaster (agent_1).

Per-station EMOS-style model:
  mean  = ridge regression of CLI value on bias-corrected NWP forecasts (+ seasonal
          interactions, persistence)
  scale = ridge regression of log|residual| (out-of-fold) on model spread + season
  distribution = Student-t(mu, sigma, df) discretised on integers, integrated per bucket.
Optionally pooled in logit space with the market mid when a fresh two-sided quote exists.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge

MODELS = ["ecmwf_ifs025", "gfs_seamless", "icon_seamless", "gem_seamless", "ncep_nbm_conus"]
FC = ["fc_" + m for m in MODELS]
DF_T = 6.0            # Student-t degrees of freedom (tuned on holdout)
SIG_INFL = 1.0        # scale inflation (tuned on holdout)
HALF_LIFE = 730.0
W_MKT = 0.5           # logit-pool weight on market mid (tuned on holdout)
CLIP = (0.01, 0.99)
# kind -> (weight of market-implied mean, logit-pool weight of mid); tuned on Mar-Jun 2026 holdout
MKT_PARAMS = {"high": (0.9, 0.7), "low": (0.5, 0.4)}


def _num(df, c):
    return pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series(np.nan, index=df.index)


class StationModel:
    def __init__(self, alpha=3.0, half_life=HALF_LIFE):
        self.alpha = alpha
        self.half_life = half_life

    def _design(self, d, fit=False):
        F = pd.DataFrame({c: _num(d, c) for c in FC}, index=d.index)
        if fit:
            age = (pd.to_datetime(d["date"]).max() - pd.to_datetime(d["date"])).dt.days.values
            w = 0.5 ** (age / self.half_life) if self.half_life else np.ones(len(d))
            self.bias = {}
            for c in FC:
                e = (F[c] - d["y"]).values
                ok = np.isfinite(e)
                self.bias[c] = float(np.average(e[ok], weights=w[ok])) if ok.sum() > 30 else 0.0
        Fc = F - pd.Series(self.bias)          # bias-corrected
        ens = Fc.mean(axis=1)                   # mean of available models
        if fit:
            self.ens_fill = float(np.nanmean(d["y"]))
        ens = ens.fillna(self.ens_fill)
        Fi = Fc.apply(lambda col: col.fillna(ens))  # impute missing model with ensemble mean
        spread = Fc.std(axis=1).fillna(Fc.std(axis=1).median() if fit else self.spread_fill)
        if fit:
            self.spread_fill = float(np.nanmedian(spread)) if spread.notna().any() else 2.0
        spread = spread.fillna(self.spread_fill)
        doy = _num(d, "doy").fillna(180)
        s, c = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        last = _num(d, "last_cli_" + self.kind).fillna(ens)
        X = pd.DataFrame(index=d.index)
        for col in FC:
            X[col] = Fi[col] - ens
        X["ens"] = ens
        X["ens_s"] = ens * s
        X["ens_c"] = ens * c
        X["s"] = s * 10
        X["c"] = c * 10
        X["last"] = last - ens
        Z = pd.DataFrame({"sp": np.log1p(spread), "s": s, "c": c,
                          "nan": F.isna().sum(axis=1)}, index=d.index)
        return X.values.astype(float), Z.values.astype(float), ens.values

    def fit(self, d, kind):
        self.kind = kind
        d = d[d["y"].notna()]
        d = d[d[FC[:4]].notna().any(axis=1)]
        X, Z, ens = self._design(d, fit=True)
        y = d["y"].values
        age = (pd.to_datetime(d["date"]).max() - pd.to_datetime(d["date"])).dt.days.values
        w = 0.5 ** (age / self.half_life) if self.half_life else np.ones(len(y))
        self.mu_m = Ridge(alpha=self.alpha).fit(X, y - ens, sample_weight=w)
        # out-of-fold residuals (5 blocks in time) for the scale model
        res = np.zeros(len(y))
        folds = np.array_split(np.arange(len(y)), 5)
        for idx in folds:
            tr = np.setdiff1d(np.arange(len(y)), idx)
            m = Ridge(alpha=self.alpha).fit(X[tr], y[tr] - ens[tr], sample_weight=w[tr])
            res[idx] = y[idx] - ens[idx] - m.predict(X[idx])
        # E|t| for student t scale: regress log|res| then calibrate constant
        self.sd_m = Ridge(alpha=1.0).fit(Z, np.log(np.abs(res) + 0.5), sample_weight=w)
        raw = np.exp(self.sd_m.predict(Z))
        # choose multiplier so standardized residual matches t(df) via MLE grid
        ks = np.exp(np.linspace(-1.5, 1.5, 121))
        ll = [(w * (stats.t.logpdf(res / (k * raw), DF_T) - np.log(k))).sum() for k in ks]
        self.k = ks[int(np.argmax(ll))]
        return self

    def predict(self, d):
        X, Z, ens = self._design(d)
        mu = ens + self.mu_m.predict(X)
        sig = np.clip(self.k * np.exp(self.sd_m.predict(Z)) * SIG_INFL, 0.8, 15)
        return mu, sig


def _bucket_prob(mu, sig, lo, hi):
    lo = np.where(np.isfinite(lo), lo - 0.5, -np.inf)
    hi = np.where(np.isfinite(hi), hi + 0.5, np.inf)
    return stats.t.cdf((hi - mu) / sig, DF_T) - stats.t.cdf((lo - mu) / sig, DF_T)


def fit_models(feat):
    feat = feat.copy()
    models = {}
    for (st, kind), d in feat.groupby(["station", "kind"]):
        d = d.sort_values("date")
        if d["y"].notna().sum() >= 60:
            models[(st, kind)] = StationModel().fit(d, kind)
    return models


def predict_model(models, features, buckets, fallback_sigma=4.0, return_dist=False):
    """Weather-only P(yes) per bucket row (array aligned with buckets)."""
    f = features.copy()
    f["_key"] = f["station"].astype(str) + "|" + f["kind"].astype(str) + "|" + f["date"].astype(str)
    mu = pd.Series(np.nan, index=f.index)
    sg = pd.Series(np.nan, index=f.index)
    for (st, kind), d in f.groupby(["station", "kind"]):
        m = models.get((st, kind))
        try:
            if m is not None:
                a, b = m.predict(d)
            else:
                F = d[[c for c in FC if c in d]].apply(pd.to_numeric, errors="coerce")
                a = F.mean(axis=1).fillna(_num(d, "last_cli_" + kind)).values
                b = np.full(len(d), fallback_sigma)
            mu.loc[d.index], sg.loc[d.index] = a, b
        except Exception:
            pass
    mmap = dict(zip(f["_key"], mu))
    smap = dict(zip(f["_key"], sg))
    key = buckets["station"].astype(str) + "|" + buckets["kind"].astype(str) + "|" + buckets["date"].astype(str)
    bm = key.map(mmap).astype(float).values
    bs = key.map(smap).astype(float).fillna(fallback_sigma).values
    lo = pd.to_numeric(buckets["lo"], errors="coerce").fillna(-np.inf).values
    hi = pd.to_numeric(buckets["hi"], errors="coerce").fillna(np.inf).values
    p = _bucket_prob(bm, bs, lo, hi)
    # no forecast at all: uniform over buckets of the event
    n_ev = buckets.groupby("event_ticker")["ticker"].transform("size").values if "event_ticker" in buckets else np.full(len(buckets), 6)
    p = np.where(np.isfinite(p), p, 1.0 / np.maximum(n_ev, 1))
    if return_dist:
        return p, bm, bs
    return p


def _quote_ok(buckets):
    bid = pd.to_numeric(buckets["bid"], errors="coerce").values if "bid" in buckets else np.full(len(buckets), np.nan)
    ask = pd.to_numeric(buckets["ask"], errors="coerce").values if "ask" in buckets else np.full(len(buckets), np.nan)
    mid = (bid + ask) / 2
    return np.isfinite(mid) & (ask - bid <= 0.25) & (ask >= bid), mid


def _fit_market_dist(lo, hi, mid, mu0):
    """Fit (mu, sigma) of a t(DF_T) integer distribution to the quoted bucket mids."""
    lo = np.where(np.isfinite(lo), lo - 0.5, -np.inf)
    hi = np.where(np.isfinite(hi), hi + 0.5, np.inf)
    m = np.clip(mid, 0.01, 0.99)
    mg = np.arange(mu0 - 25, mu0 + 25, 0.1)[:, None]
    best = None
    for s in [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]:
        P = np.clip(stats.t.cdf((hi - mg) / s, DF_T) - stats.t.cdf((lo - mg) / s, DF_T), 1e-4, 1 - 1e-4)
        L = -(m * np.log(P) + (1 - m) * np.log(1 - P)).sum(1)
        i = int(np.argmin(L))
        if best is None or L[i] < best[0]:
            best = (L[i], float(mg[i, 0]), s)
    return best[1], best[2]


def predict_full(models, features, buckets, params=None):
    """Weather model -> shift toward market-implied distribution -> logit pool with mid."""
    params = params or MKT_PARAMS
    p, bm, bs = predict_model(models, features, buckets, return_dist=True)
    ok, mid = _quote_ok(buckets)
    lo = pd.to_numeric(buckets["lo"], errors="coerce").fillna(-np.inf).values
    hi = pd.to_numeric(buckets["hi"], errors="coerce").fillna(np.inf).values
    kind = buckets["kind"].astype(str).values if "kind" in buckets else np.array(["high"] * len(buckets))
    ev = buckets["event_ticker"].astype(str).values if "event_ticker" in buckets else np.arange(len(buckets)).astype(str)
    out = p.copy()
    W = np.zeros(len(buckets))
    for e in pd.unique(ev):
        idx = np.where(ev == e)[0]
        q = idx[ok[idx]]
        a, w = params.get(kind[idx[0]], params["high"])
        W[idx] = w
        if len(q) < 2 or not np.isfinite(bm[idx[0]]):
            continue
        try:
            mum, sgm = _fit_market_dist(lo[q], hi[q], mid[q], bm[idx[0]])
            mu = a * mum + (1 - a) * bm[idx]
            out[idx] = _bucket_prob(mu, np.full(len(idx), sgm), lo[idx], hi[idx])
        except Exception:
            pass
    # per-bucket logit pool with the mid where quoted
    pc = np.clip(out, 1e-4, 1 - 1e-4)
    mm = np.clip(np.where(ok, mid, 0.5), 0.01, 0.99)
    lg = (1 - W) * np.log(pc / (1 - pc)) + W * np.log(mm / (1 - mm))
    return np.where(ok, 1 / (1 + np.exp(-lg)), out)


def combine_market(p, buckets, w=W_MKT):
    bid = pd.to_numeric(buckets.get("bid"), errors="coerce").values if "bid" in buckets else np.full(len(p), np.nan)
    ask = pd.to_numeric(buckets.get("ask"), errors="coerce").values if "ask" in buckets else np.full(len(p), np.nan)
    mid = (bid + ask) / 2
    ok = np.isfinite(mid) & (ask - bid <= 0.25)
    m = np.clip(np.where(ok, mid, 0.5), 0.01, 0.99)
    pc = np.clip(p, 1e-4, 1 - 1e-4)
    lg = (1 - w) * np.log(pc / (1 - pc)) + w * np.log(m / (1 - m))
    out = np.where(ok, 1 / (1 + np.exp(-lg)), p)
    return out


def build(train_dir: str):
    feat = pd.read_csv(os.path.join(train_dir, "features.csv"))
    models = fit_models(feat)

    def predict(features: pd.DataFrame, buckets: pd.DataFrame) -> pd.Series:
        try:
            p = predict_model(models, features, buckets)
            try:
                p = predict_full(models, features, buckets)
            except Exception:
                p = combine_market(p, buckets)
        except Exception:
            n = buckets.groupby("event_ticker")["ticker"].transform("size").values
            p = 1.0 / np.maximum(n, 1)
        p = np.clip(np.nan_to_num(p, nan=0.15), *CLIP)
        return pd.Series(p, index=buckets["ticker"].values, name="p_yes")

    return predict
