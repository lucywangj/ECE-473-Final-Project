"""Kalshi daily high/low temperature forecaster.

Per-station ridge regression on NWP forecasts (+ persistence, seasonality) for the
mean, a heteroscedastic scale model fit on out-of-fold residuals, and a Student-t
predictive distribution integrated over integer buckets. Optional logit-space
blend with the market mid when a fresh quote exists.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge

FC = ["fc_ecmwf_ifs025", "fc_gfs_seamless", "fc_icon_seamless",
      "fc_gem_seamless", "fc_ncep_nbm_conus"]

CFG = dict(alpha=5.0, df=6.0, blend_w=0.85, min_rows=150, recent=True)


def _prep(f):
    f = f.copy()
    for c in FC:
        if c not in f:
            f[c] = np.nan
    F = f[FC].astype(float)
    ens = F.mean(axis=1)
    # impute each missing model with ensemble mean of available ones
    F = F.apply(lambda col: col.fillna(ens))
    f[FC] = F.values
    f["ens"] = ens
    f["spread"] = F.std(axis=1).fillna(2.0)
    kind_low = (f["kind"] == "low").values
    lc = np.where(kind_low, f.get("last_cli_low", np.nan), f.get("last_cli_high", np.nan))
    lc = pd.Series(lc, index=f.index).astype(float)
    f["pers"] = (lc - f["ens"]).fillna(0.0)
    d = pd.to_numeric(f.get("doy", pd.to_datetime(f["date"]).dt.dayofyear), errors="coerce").fillna(180)
    f["s1"] = np.sin(2 * np.pi * d / 365.25)
    f["c1"] = np.cos(2 * np.pi * d / 365.25)
    f["ok"] = ens.notna()
    return f


MU_X = FC + ["pers", "s1", "c1"]
SG_X = ["spread", "s1", "c1"]


R_X = ["rlag", "ew3", "ew15"]


def _recent(g, mu0, kind):
    """Residuals of the base model on days whose CLI was already public at T."""
    g = g.sort_values("date")
    m = dict(zip(g["date"].values, mu0.loc[g.index].values))
    lc = (g["last_cli_low"] if kind == "low" else g["last_cli_high"]).astype(float)
    r = (lc - g["last_cli_date"].map(m)).astype(float)
    r = r.clip(-15, 15)
    out = pd.DataFrame(index=g.index)
    out["rlag"] = r.fillna(0.0)
    rr = r.ffill().fillna(0.0)
    out["ew3"] = rr.ewm(halflife=3).mean()
    out["ew15"] = rr.ewm(halflife=15).mean()
    return out


class _Station:
    def __init__(self, df, alpha, kind, folds=8, use_recent=True):
        df = df[df["ok"]].sort_values("date")
        self.kind, self.use_recent = kind, use_recent
        lab = df["y"].notna().values
        X = df[MU_X].values
        y = df["y"].values
        n = len(df)
        idx = np.arange(n)
        mu0 = np.zeros(n)
        for k in range(folds):
            te = idx[(idx * folds) // n == k]
            tr = np.setdiff1d(idx, te)
            tr = tr[lab[tr]]
            mu0[te] = Ridge(alpha=alpha).fit(X[tr], y[tr]).predict(X[te])
        self.mu = Ridge(alpha=alpha).fit(X[lab], y[lab])
        mu0 = pd.Series(mu0, index=df.index)
        if use_recent:
            Rf = _recent(df, mu0, kind)
            self.r2 = Ridge(alpha=20.0).fit(Rf.values[lab], (y - mu0.values)[lab])
            mu1 = mu0.values + self.r2.predict(Rf.values)
        else:
            mu1 = mu0.values
        oof = (y - mu1)[lab]
        Z = self._Z(df)[lab]
        self.sg = Ridge(alpha=1.0).fit(Z, np.log(np.abs(oof) + 0.5))
        self.z = oof / np.exp(self.sg.predict(Z))
        self.n = int(lab.sum())

    @staticmethod
    def _Z(df):
        return np.column_stack([np.log1p(df["spread"].values), df["s1"].values, df["c1"].values])

    def predict(self, df):
        df = df.sort_values("date")
        mu0 = pd.Series(self.mu.predict(df[MU_X].values), index=df.index)
        mu = mu0.values
        if self.use_recent:
            mu = mu + self.r2.predict(_recent(df, mu0, self.kind).values)
        s = np.exp(self.sg.predict(self._Z(df))) * self.k
        return pd.Series(mu, index=df.index), pd.Series(s, index=df.index)


def _fit_shape(models, df_t):
    """Fit common scale multiplier k for Student-t on integer-binned OOF z."""
    for m in models.values():
        z = m.z[np.isfinite(m.z)]
        best = None
        for k in np.linspace(0.5, 3.0, 51):
            # z = r/s ; binned likelihood approx via density
            ll = stats.t.logpdf(z / k, df_t).sum() - len(z) * np.log(k)
            if best is None or ll > best[0]:
                best = (ll, k)
        m.k = best[1]


def build(train_dir: str, cfg=None, max_date=None):
    cfg = dict(CFG, **(cfg or {}))
    f = pd.read_csv(os.path.join(train_dir, "features.csv"))
    if max_date is not None:
        f = f[f["date"] <= max_date]
    f = _prep(f).sort_values("date").reset_index(drop=True)
    models = {}
    for (st, kd), g in f.groupby(["station", "kind"]):
        if g["ok"].sum() >= cfg["min_rows"]:
            models[(st, kd)] = _Station(g, cfg["alpha"], kd, use_recent=cfg["recent"])
    pooled = {}
    for kd, g in f.groupby("kind"):
        pooled[kd] = _Station(g, cfg["alpha"], kd, use_recent=False)
    _fit_shape(models, cfg["df"])
    _fit_shape(pooled, cfg["df"])
    clim = f.groupby(["kind"])["y"].agg(["mean", "std"])

    def predict(features: pd.DataFrame, buckets: pd.DataFrame) -> pd.Series:
        out = pd.Series(np.nan, index=buckets["ticker"].values, dtype=float)
        try:
            ff = _prep(features)
            mu = np.full(len(ff), np.nan)
            sd = np.full(len(ff), np.nan)
            for (st, kd), g in ff.groupby(["station", "kind"]):
                g2 = g[g["ok"]]
                if len(g2) == 0:
                    continue
                m = models.get((st, kd)) or pooled.get(kd) or next(iter(pooled.values()))
                a, b = m.predict(g2)
                if (st, kd) not in models:
                    b = b * 1.2
                pos = ff.index.get_indexer(a.index)
                mu[pos], sd[pos] = a.values, b.values
            ff["mu"], ff["sd"] = mu, sd
            # fallback: last CLI persistence with wide spread
            miss = ~np.isfinite(ff["mu"].values)
            if miss.any():
                lc = np.where(ff["kind"] == "low", ff.get("last_cli_low"), ff.get("last_cli_high")).astype(float)
                ff.loc[miss, "mu"] = lc[miss]
                ff.loc[miss, "sd"] = 8.0
            key = ff.drop_duplicates(["station", "kind", "date"]).set_index(["station", "kind", "date"])[["mu", "sd"]]
            bk = buckets.reset_index(drop=True)
            j = key.reindex(pd.MultiIndex.from_frame(bk[["station", "kind", "date"]]))
            m_ = j["mu"].values.astype(float)
            s_ = j["sd"].values.astype(float)
            m_ = np.where(np.isfinite(m_), m_, 60.0)
            s_ = np.where(np.isfinite(s_), s_, 15.0)
            s_ = np.clip(s_, 0.8, 30)
            lo = pd.to_numeric(bk["lo"], errors="coerce").astype(float).values
            hi = pd.to_numeric(bk["hi"], errors="coerce").astype(float).values
            lo = np.where(np.isnan(lo), -np.inf, lo)
            hi = np.where(np.isnan(hi), np.inf, hi)
            df_t = cfg["df"]
            p = stats.t.cdf((hi + 0.5 - m_) / s_, df_t) - stats.t.cdf((lo - 0.5 - m_) / s_, df_t)
            p = np.clip(p, 1e-4, 1 - 1e-4)
            w = cfg["blend_w"]
            if w > 0 and "bid" in bk and "ask" in bk:
                bid = pd.to_numeric(bk["bid"], errors="coerce").values
                ask = pd.to_numeric(bk["ask"], errors="coerce").values
                mid = (bid + ask) / 2
                good = np.isfinite(mid) & (ask - bid <= 0.25)
                if "quote_age_min" in bk:
                    age = pd.to_numeric(bk["quote_age_min"], errors="coerce").values
                    good &= ~(age > 90)
                mc = np.clip(mid, 0.005, 0.995)
                lg = lambda x: np.log(x / (1 - x))
                z = np.where(good, (1 - w) * lg(p) + w * lg(np.where(good, mc, 0.5)), lg(p))
                p = 1 / (1 + np.exp(-z))
            out[:] = np.clip(p, 0.005, 0.995)
        except Exception:
            pass
        return out.fillna(1.0 / 6)

    predict.models = models
    return predict
