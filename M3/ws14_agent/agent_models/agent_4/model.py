"""Kalshi daily temperature forecaster (agent_4).

Per-station ridge regression of the CLI value on NWP forecasts (bias-corrected
ensemble), seasonal terms and the last CLI report; heteroscedastic Student-t
predictive distribution (scale depends on season and ensemble spread),
discretised to integer degF and integrated over each bucket. Optionally pooled
in logit space with the market mid when a fresh two-sided quote exists.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge

MODELS = ["ecmwf_ifs025", "gfs_seamless", "icon_seamless", "gem_seamless", "ncep_nbm_conus"]
FC = ["fc_" + m for m in MODELS]
DF_T = 5.0          # Student-t degrees of freedom for standardized residuals
W_MKT = 0.6         # logit-pool weight on market mid (set by validation)
INFLATE = 1.1       # out-of-sample scale inflation (set by validation)
MIN_P = 1e-4


def _season(doy):
    a = 2 * np.pi * np.asarray(doy, float) / 365.25
    return np.sin(a), np.cos(a)


class StationModel:
    def fit(self, g):
        g = g.dropna(subset=["y"])
        g = g[g[FC].notna().sum(axis=1) >= 2]
        ens = g[FC].mean(axis=1)
        # offset of each model vs. mean of the others (for imputation)
        self.off = {}
        for c in FC:
            others = g[[o for o in FC if o != c]].mean(axis=1)
            d = (g[c] - others).dropna()
            self.off[c] = float(d.mean()) if len(d) > 30 else 0.0
        X = self._X(g)
        y = g["y"].values - ens.values
        w = self._weights(g)
        self.reg = Ridge(alpha=5.0).fit(X, y, sample_weight=w)
        r = y - self.reg.predict(X)
        # inflate in-sample residuals slightly (dof correction)
        r = r * np.sqrt(len(r) / max(len(r) - X.shape[1] - 1, 1))
        Z = self._Z(g)
        self.sreg = Ridge(alpha=1.0).fit(Z, np.log(np.abs(r) + 0.3), sample_weight=w)
        lsc = self.sreg.predict(Z)
        # calibrate scale so that the standardized residuals fit a t(DF) by ML
        z = r / np.exp(lsc)
        cs = np.linspace(0.3, 3, 271)
        ll = [stats.t.logpdf(z / c, DF_T).sum() - len(z) * np.log(c) for c in cs]
        self.c = float(cs[int(np.argmax(ll))]) * INFLATE
        return self

    @staticmethod
    def _weights(g):
        # mild recency weighting (half-life ~ 1 year)
        d = pd.to_datetime(g["date"])
        age = (d.max() - d).dt.days.values
        return 0.5 ** (age / 365.0)

    def _filled(self, g):
        F = g[FC].copy()
        for c in FC:
            others = g[[o for o in FC if o != c]].mean(axis=1)
            F[c] = F[c].fillna(others + self.off[c])
        return F

    def _X(self, g):
        F = self._filled(g)
        ens = g[FC].mean(axis=1)
        s, c = _season(g["doy"])
        col = "last_cli_high" if g["kind"].iloc[0] == "high" else "last_cli_low"
        last = (g[col] - ens).fillna(0).clip(-25, 25).values
        dev = F.values - ens.values[:, None]
        return np.column_stack([dev, s, c, last, s * 0 + 1 * (ens.values - 60) / 20,
                                s * (ens.values - 60) / 20, c * (ens.values - 60) / 20])

    def _Z(self, g):
        s, c = _season(g["doy"])
        spread = g[FC].std(axis=1).fillna(2.0).clip(0, 15).values
        return np.column_stack([s, c, np.log1p(spread)])

    def predict(self, g):
        ens = g[FC].mean(axis=1)
        col = "last_cli_high" if g["kind"].iloc[0] == "high" else "last_cli_low"
        ens = ens.fillna(g[col]).fillna(60.0)
        g = g.copy()
        mu = ens.values + self.reg.predict(self._X(g.assign(**{FC[0]: g[FC[0]].where(g[FC].notna().any(axis=1), ens)})))
        sc = np.exp(self.sreg.predict(self._Z(g))) * self.c
        return mu, sc


def _bucket_probs(mu, sc, lo, hi):
    lo = np.where(np.isfinite(lo), lo - 0.5, -np.inf)
    hi = np.where(np.isfinite(hi), hi + 0.5, np.inf)
    p = stats.t.cdf((hi - mu) / sc, DF_T) - stats.t.cdf((lo - mu) / sc, DF_T)
    return np.clip(p, MIN_P, 1 - MIN_P)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_models(f):
    f = f.copy()
    models = {}
    for (st, k), g in f.groupby(["station", "kind"]):
        if g["y"].notna().sum() > 60:
            models[(st, k)] = StationModel().fit(g)
    pooled = {}
    for k, g in f.groupby("kind"):
        pooled[k] = StationModel().fit(g)
    return models, pooled


def make_predict(models, pooled, w_mkt=W_MKT):
    def predict(features, buckets):
        try:
            return _predict(features, buckets)
        except Exception:
            # never fail: fall back to mid or uniform
            b = buckets
            mid = (b["bid"] + b["ask"]) / 2
            n = b.groupby("event_ticker")["ticker"].transform("size").clip(lower=1)
            return pd.Series(mid.fillna(1.0 / n).clip(0.01, 0.99).values, index=b["ticker"].values)

    def _predict(features, buckets):
        feat = features.copy()
        for c in FC + ["last_cli_high", "last_cli_low", "doy"]:
            if c not in feat:
                feat[c] = np.nan
        feat["doy"] = feat["doy"].fillna(pd.to_datetime(feat["date"]).dt.dayofyear)
        feat["kind"] = feat["kind"].astype(str).str.lower()
        mus, scs = {}, {}
        for (st, k), g in feat.groupby(["station", "kind"]):
            m = models.get((st, k)) or pooled.get(k) or next(iter(pooled.values()))
            mu, sc = m.predict(g)
            for d, a, b_ in zip(g["date"].values, mu, sc):
                mus[(st, k, d)] = a
                scs[(st, k, d)] = b_
        b = buckets.copy()
        b["kind"] = b["kind"].astype(str).str.lower()
        key = list(zip(b["station"], b["kind"], b["date"]))
        mu = np.array([mus.get(x, np.nan) for x in key], float)
        sc = np.array([scs.get(x, np.nan) for x in key], float)
        lo = pd.to_numeric(b["lo"], errors="coerce").values.astype(float)
        hi = pd.to_numeric(b["hi"], errors="coerce").values.astype(float)
        p = _bucket_probs(np.nan_to_num(mu, nan=60.0), np.where(np.isfinite(sc), sc, 6.0), lo, hi)
        n = b.groupby("event_ticker")["ticker"].transform("size").clip(lower=1).values
        p = np.where(np.isfinite(mu), p, 1.0 / n)
        # pool with market mid where a reasonably fresh two-sided quote exists
        bid, ask = b["bid"].values.astype(float), b["ask"].values.astype(float)
        mid = (bid + ask) / 2
        age = b["quote_age_min"].fillna(1e9).values.astype(float) if "quote_age_min" in b else np.full(len(b), 1e9)
        ok = np.isfinite(mid) & (ask - bid <= 0.15) & (age <= 180) & np.isfinite(mu)
        if w_mkt > 0:
            lp = (1 - w_mkt) * _logit(p) + w_mkt * _logit(np.clip(mid, 0.01, 0.99))
            p = np.where(ok, 1 / (1 + np.exp(-lp)), p)
            # renormalise within events so buckets sum to ~1
            s = pd.Series(p).groupby(b["event_ticker"].values).transform("sum").values
            p = np.where(s > 0, p / s, p)
        p = np.clip(np.nan_to_num(p, nan=0.5), 0.001, 0.999)
        return pd.Series(p, index=b["ticker"].values)

    return predict


def build(train_dir: str):
    f = pd.read_csv(os.path.join(train_dir, "features.csv"))
    models, pooled = fit_models(f)
    return make_predict(models, pooled)
