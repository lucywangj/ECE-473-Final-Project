"""Kalshi daily high/low temperature forecaster.

Per (station, kind) model:
  mean  = ridge regression on NWP ensemble mean, per-model deviations, persistence, seasonality
  scale = ridge regression of log|resid| on ensemble spread + seasonality (heteroscedastic)
  dist  = Student-t (df fitted on validation-free residual pool) discretized to integer degF
Buckets are integrated from the integer pmf; tails get the remaining mass.
Falls back to a pooled-by-kind model for unseen stations, and to persistence/climatology
if every forecast is missing.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge

MODELS = ["ecmwf_ifs025", "gfs_seamless", "icon_seamless", "gem_seamless", "ncep_nbm_conus"]
FC = ["fc_" + m for m in MODELS]
DF_T = 6.0           # Student-t degrees of freedom (chosen on holdout)
SCALE_INFLATE = 0.9  # multiplicative scale inflation (chosen on holdout)
MIN_SCALE = 0.8
HALF_LIFE_TRAIN = 365.0  # days, recency weighting of training rows
EWMA_HL = 10.0           # days, half-life of the online residual-bias correction
EWMA_SHRINK = 4.0        # pseudo-count shrinking the bias toward 0


def _design(f: pd.DataFrame) -> pd.DataFrame:
    f = f.copy()
    for c in FC:
        if c not in f:
            f[c] = np.nan
    fc = f[FC].astype(float)
    ens = fc.mean(axis=1)
    X = pd.DataFrame(index=f.index)
    X["ens"] = ens
    for c in FC:  # deviation from ensemble; 0 when missing (= use the ensemble)
        X["d_" + c] = (fc[c] - ens).fillna(0.0)
    X["has_nbm"] = fc["fc_ncep_nbm_conus"].notna().astype(float)
    X["spread"] = fc.std(axis=1).fillna(0.0)
    kind = f["kind"].astype(str).values
    last_same = np.where(kind == "high", f.get("last_cli_high", np.nan), f.get("last_cli_low", np.nan))
    X["last"] = pd.to_numeric(pd.Series(last_same, index=f.index), errors="coerce")
    X["last_other"] = pd.to_numeric(
        pd.Series(np.where(kind == "high", f.get("last_cli_low", np.nan), f.get("last_cli_high", np.nan)),
                  index=f.index), errors="coerce")
    d = pd.to_numeric(f["doy"], errors="coerce").fillna(182).values
    X["s1"] = np.sin(2 * np.pi * d / 365.25)
    X["c1"] = np.cos(2 * np.pi * d / 365.25)
    X["s2"] = np.sin(4 * np.pi * d / 365.25)
    X["c2"] = np.cos(4 * np.pi * d / 365.25)
    return X


MEAN_COLS = ["ens"] + ["d_" + c for c in FC] + ["has_nbm", "last", "last_other", "s1", "c1", "s2", "c2"]
NOFC_COLS = ["last", "last_other", "s1", "c1", "s2", "c2"]
SCALE_COLS = ["spread", "s1", "c1", "s2", "c2"]


class _Sub:
    """One (station, kind) or pooled group."""

    def fit(self, X, y, w):
        ok = X["ens"].notna() & X["last"].notna() & X["last_other"].notna() & y.notna()
        Xm, ym, wm = X.loc[ok, MEAN_COLS], y[ok], w[ok]
        self.mean = Ridge(alpha=1.0).fit(Xm, ym, sample_weight=wm)
        r = ym - self.mean.predict(Xm)
        z = np.log(np.abs(r) + 0.3)
        self.scale = Ridge(alpha=1.0).fit(X.loc[ok, SCALE_COLS], z, sample_weight=wm)
        # convert E[log(|r|+.3)] model to a t-scale via empirical calibration factor
        pred_z = self.scale.predict(X.loc[ok, SCALE_COLS])
        self.k = np.sqrt(np.average(r.values ** 2 / np.exp(2 * pred_z), weights=wm))
        # no-forecast fallback (persistence + seasonality)
        ok2 = X["last"].notna() & X["last_other"].notna() & y.notna()
        self.nofc = Ridge(alpha=1.0).fit(X.loc[ok2, NOFC_COLS], y[ok2])
        self.nofc_sd = float(np.std(y[ok2] - self.nofc.predict(X.loc[ok2, NOFC_COLS])))
        self.clim = Ridge(alpha=1.0).fit(X.loc[y.notna(), ["s1", "c1", "s2", "c2"]], y[y.notna()])
        self.clim_sd = float(np.std(y[y.notna()] - self.clim.predict(X.loc[y.notna(), ["s1", "c1", "s2", "c2"]])))
        self.fill_last = float(ym.mean())
        return self

    def predict(self, X):
        X = X.copy()
        mu = np.full(len(X), np.nan)
        sd = np.full(len(X), np.nan)
        has_fc = X["ens"].notna().values
        has_last = (X["last"].notna() & X["last_other"].notna()).values
        # fill missing persistence with climatology so the fc model still works
        clim = self.clim.predict(X[["s1", "c1", "s2", "c2"]])
        Xf = X.copy()
        Xf["last"] = Xf["last"].fillna(pd.Series(clim, index=X.index))
        Xf["last_other"] = Xf["last_other"].fillna(Xf["last"])
        m = has_fc
        if m.any():
            mu[m] = self.mean.predict(Xf.loc[m, MEAN_COLS])
            sd[m] = self.k * np.exp(self.scale.predict(Xf.loc[m, SCALE_COLS]))
            sd[m & ~has_last] *= 1.15
        m = ~has_fc & has_last
        if m.any():
            mu[m] = self.nofc.predict(X.loc[m, NOFC_COLS])
            sd[m] = self.nofc_sd
        m = ~has_fc & ~has_last
        if m.any():
            mu[m] = clim[m]
            sd[m] = self.clim_sd
        return mu, np.maximum(sd * SCALE_INFLATE, MIN_SCALE)


class Forecaster:
    def fit(self, feats: pd.DataFrame):
        feats = feats.reset_index(drop=True)
        X = _design(feats)
        y = pd.to_numeric(feats["y"], errors="coerce")
        dt = pd.to_datetime(feats["date"])
        w = pd.Series(0.5 ** ((dt.max() - dt).dt.days / HALF_LIFE_TRAIN), index=feats.index)
        self.subs = {}
        for (st, kd), idx in feats.groupby(["station", "kind"]).groups.items():
            if y[idx].notna().sum() >= 150:
                self.subs[(st, kd)] = _Sub().fit(X.loc[idx], y[idx], w[idx])
        self.pooled = {}
        for kd, idx in feats.groupby("kind").groups.items():
            self.pooled[kd] = _Sub().fit(X.loc[idx], y[idx], w[idx])
        self.pooled_any = _Sub().fit(X, y, w)
        return self

    def mu_sd(self, feats: pd.DataFrame):
        feats = feats.reset_index(drop=True)
        X = _design(feats)
        mu = np.full(len(feats), np.nan)
        sd = np.full(len(feats), np.nan)
        for (st, kd), idx in feats.groupby(["station", "kind"]).groups.items():
            sub = self.subs.get((st, kd)) or self.pooled.get(kd, self.pooled_any)
            m, s = sub.predict(X.loc[idx])
            mu[idx], sd[idx] = m, s
            if (st, kd) not in self.subs:
                sd[idx] *= 1.3  # unseen station: inflate
        return mu, sd

    def fit_history(self, feats):
        """Remember realized outcomes + model means from train for the online bias."""
        f = feats[pd.to_numeric(feats["y"], errors="coerce").notna()].reset_index(drop=True)
        mu, _ = self.mu_sd(f)
        self.hist = pd.DataFrame({"station": f["station"], "kind": f["kind"],
                                  "date": pd.to_datetime(f["date"]), "y": f["y"].astype(float), "mu": mu})
        return self

    def mu_sd_corrected(self, feats: pd.DataFrame):
        feats = feats.reset_index(drop=True)
        mu, sd = self.mu_sd(feats)
        try:
            bias = self._online_bias(feats, mu)
            mu = mu + np.nan_to_num(bias)
        except Exception:
            pass
        return mu, sd

    def _online_bias(self, feats, mu):
        # realized outcomes revealed in the batch via last_cli_* (public at T)
        new = []
        d = pd.to_datetime(feats["date"])
        cur = pd.DataFrame({"station": feats["station"], "kind": feats["kind"], "date": d, "mu": mu})
        for kd, col in (("high", "last_cli_high"), ("low", "last_cli_low")):
            new.append(pd.DataFrame({"station": feats["station"], "kind": kd,
                                     "date": pd.to_datetime(feats["last_cli_date"]),
                                     "y": pd.to_numeric(feats[col], errors="coerce")}))
        new = pd.concat(new).dropna().drop_duplicates(["station", "kind", "date"], keep="last")
        new = new.merge(cur.drop_duplicates(["station", "kind", "date"]), on=["station", "kind", "date"], how="inner")
        hist = pd.concat([self.hist, new]).dropna().drop_duplicates(["station", "kind", "date"], keep="last")
        hist["r"] = hist["y"] - hist["mu"]
        cutoff = pd.to_datetime(feats["last_cli_date"]).fillna(d - pd.Timedelta(days=2))
        bias = np.zeros(len(feats))
        for (st, kd), idx in feats.groupby(["station", "kind"]).groups.items():
            h = hist[(hist.station == st) & (hist.kind == kd)]
            if h.empty:
                continue
            hd = h["date"].values.astype("datetime64[D]").astype(float)
            hr = h["r"].values
            c = cutoff[idx].values.astype("datetime64[D]").astype(float)
            age = c[:, None] - hd[None, :]
            wgt = np.where(age >= 0, 0.5 ** (age / EWMA_HL), 0.0)
            bias[idx] = (wgt @ hr) / (wgt.sum(1) + EWMA_SHRINK)
        return bias


def bucket_probs(mu, sd, lo, hi, df=None):
    """P(lo <= Y <= hi) for integer Y with continuous latent t(mu, sd)."""
    df = DF_T if df is None else df
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    up = np.where(np.isinf(hi), np.inf, hi + 0.5)
    dn = np.where(np.isinf(lo), -np.inf, lo - 0.5)
    p = stats.t.cdf((up - mu) / sd, df) - stats.t.cdf((dn - mu) / sd, df)
    return p


def _predict_buckets(fc: Forecaster, features: pd.DataFrame, buckets: pd.DataFrame) -> pd.Series:
    b = buckets.copy()
    out = pd.Series(np.nan, index=b["ticker"].values)
    try:
        f = features.copy()
        f["date"] = pd.to_datetime(f["date"]).dt.strftime("%Y-%m-%d")
        f = f.drop_duplicates(["station", "kind", "date"], keep="last").reset_index(drop=True)
        mu, sd = fc.mu_sd_corrected(f)
        key = f[["station", "kind", "date"]].assign(mu=mu, sd=sd)
        b["date"] = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d")
        if "kind" not in b or b["kind"].isna().any():
            b["kind"] = np.where(b["series"].astype(str).str.startswith("KXLOW"), "low", "high")
        m = b.merge(key, on=["station", "kind", "date"], how="left")
        lo = pd.to_numeric(m["lo"], errors="coerce").fillna(-np.inf).values
        hi = pd.to_numeric(m["hi"], errors="coerce").fillna(np.inf).values
        p = bucket_probs(m["mu"].values, m["sd"].values, lo, hi)
        # normalize within event (buckets should partition the line)
        m["p"] = np.clip(p, 1e-6, 1)
        tot = m.groupby("event_ticker")["p"].transform("sum")
        m["p"] = np.where(tot > 0.9, m["p"] / tot, m["p"])
        # missing features -> uniform-ish over the event
        n_ev = m.groupby("event_ticker")["p"].transform("size")
        m["p"] = m["p"].where(m["p"].notna() & np.isfinite(m["p"]), 1.0 / n_ev)
        out = pd.Series(m["p"].values, index=b["ticker"].values)
    except Exception:
        n_ev = b.groupby("event_ticker")["ticker"].transform("size").values
        out = pd.Series(1.0 / np.maximum(n_ev, 1), index=b["ticker"].values)
    return out.fillna(1.0 / 6).clip(0.005, 0.995)


def build(train_dir: str):
    feats = pd.read_csv(os.path.join(train_dir, "features.csv"))
    fc = Forecaster().fit(feats).fit_history(feats)

    def predict(features: pd.DataFrame, buckets: pd.DataFrame) -> pd.Series:
        return _predict_buckets(fc, features, buckets)

    return predict
