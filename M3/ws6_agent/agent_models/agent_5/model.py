"""Kalshi daily high/low temperature forecaster.

Per-station ridge regression of the CLI value on bias-corrected NWP forecasts,
persistence and seasonal harmonics; heteroscedastic Student-t predictive
distribution (scale depends on model spread and season); integer-bucket
integration; optional logit-space blend with the market mid when quoted.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.linear_model import Ridge

FC = ["fc_ecmwf_ifs025", "fc_gfs_seamless", "fc_icon_seamless",
      "fc_gem_seamless", "fc_ncep_nbm_conus"]
DF_T = 6.0          # Student-t degrees of freedom for residuals
W_MID = 0.65        # weight on market mid (logit space) when a two-sided quote exists
CLIP = (0.005, 0.995)


def _recent_bias(f: pd.DataFrame, ens: pd.Series, halflife: float = 4.0, window: int = 14):
    """Recency-weighted mean of (observed CLI - ensemble forecast) over past days whose
    CLI was already public at T (date <= last_cli_date). Built only from input rows."""
    out = pd.Series(0.0, index=f.index)
    cnt = pd.Series(0.0, index=f.index)
    d = pd.to_datetime(f["date"], errors="coerce")
    lcd = pd.to_datetime(f["last_cli_date"], errors="coerce") if "last_cli_date" in f else d - pd.Timedelta(days=2)
    kind = f["kind"].astype(str).str.lower()
    for (st, kd), g in f.groupby([f["station"].astype(str), kind]):
        val = g["last_cli_high"] if kd == "high" else g["last_cli_low"]
        obs = pd.Series(val.values, index=lcd[g.index].values).dropna()
        obs = obs[~obs.index.duplicated(keep="last")]
        fc = pd.Series(ens[g.index].values, index=d[g.index].values).dropna()
        fc = fc[~fc.index.duplicated(keep="last")]
        err = (obs - fc).dropna()
        if err.empty:
            continue
        et = err.index.values.astype("datetime64[D]").astype(np.int64)
        ev = err.values
        dd = d[g.index].values.astype("datetime64[D]")
        ll = lcd[g.index].values.astype("datetime64[D]")
        for j, i in enumerate(g.index):
            if np.isnat(dd[j]) or np.isnat(ll[j]):
                continue
            t_hi = ll[j].astype(np.int64)
            t0 = dd[j].astype(np.int64)
            m = (et <= t_hi) & (et >= t0 - window)
            if m.any():
                w = 0.5 ** ((t0 - et[m]) / halflife)
                out.at[i] = float(np.sum(w * ev[m]) / np.sum(w))
                cnt.at[i] = m.sum()
    return out, cnt


def _design(f: pd.DataFrame) -> pd.DataFrame:
    f = f.copy()
    for c in FC + ["last_cli_high", "last_cli_low", "doy"]:
        if c not in f:
            f[c] = np.nan
        f[c] = pd.to_numeric(f[c], errors="coerce")
    fc = f[FC]
    ens = fc.mean(axis=1)
    kind = f["kind"].astype(str).str.lower()
    last_same = np.where(kind == "high", f["last_cli_high"], f["last_cli_low"])
    last_same = pd.Series(last_same, index=f.index).fillna(f["last_cli_high"]).fillna(f["last_cli_low"])
    doy = f["doy"].fillna(pd.to_datetime(f["date"], errors="coerce").dt.dayofyear).fillna(180)
    X = pd.DataFrame(index=f.index)
    X["has_fc"] = ens.notna().astype(float)
    X["ens"] = ens.fillna(last_same)
    for c in FC:  # deviation of each model from ensemble (0 if missing)
        X["d_" + c] = (fc[c] - ens).fillna(0.0)
    X["last"] = last_same.fillna(X["ens"])
    X["last_m_ens"] = X["last"] - X["ens"]
    X["ens"] = X["ens"].fillna(X["last"])
    ang = 2 * np.pi * doy / 365.25
    X["s1"], X["c1"] = np.sin(ang), np.cos(ang)
    X["s2"], X["c2"] = np.sin(2 * ang), np.cos(2 * ang)
    X["spread"] = fc.std(axis=1).fillna(fc.std(axis=1).median() if fc.notna().any().any() else 2.0)
    X["spread"] = X["spread"].fillna(2.0)
    rb, cnt = _recent_bias(f, ens)
    X["rbias"] = rb.clip(-10, 10)
    X["has_rb"] = (cnt > 0).astype(float)
    return X.fillna(0.0)


MEAN_COLS = ["ens", "has_fc", "last_m_ens", "rbias", "has_rb", "s1", "c1", "s2", "c2"] + ["d_" + c for c in FC]
SCALE_COLS = ["spread", "s1", "c1", "s2", "c2", "has_fc"]


class _StationModel:
    def fit(self, X, y, w=None):
        self.mu = Ridge(alpha=1.0).fit(X[MEAN_COLS], y, sample_weight=w)
        r = y - self.mu.predict(X[MEAN_COLS])
        # scale model: regress log|r| on scale features, then calibrate
        self.sc = Ridge(alpha=1.0).fit(X[SCALE_COLS], np.log(np.abs(r) + 0.5), sample_weight=w)
        s0 = np.exp(self.sc.predict(X[SCALE_COLS]))
        z = r / s0
        # pick multiplier maximizing t log-likelihood
        wt = np.ones(len(z)) if w is None else np.asarray(w, float)
        nll = lambda k: -(wt * (stats.t.logpdf(z / k, DF_T) - np.log(k))).sum()
        self.k = float(minimize_scalar(nll, bounds=(0.3, 3.0), method="bounded").x)
        return self

    def predict(self, X):
        m = self.mu.predict(X[MEAN_COLS])
        s = np.exp(self.sc.predict(X[SCALE_COLS])) * self.k
        return m, np.clip(s, 1.0, 15.0)


def _fit_all(feat: pd.DataFrame):
    feat = feat[feat["y"].notna()].copy()
    X = _design(feat)
    y = feat["y"].astype(float).values
    d = pd.to_datetime(feat["date"])
    # mild recency weighting (half-life ~1.5 years)
    age = (d.max() - d).dt.days.values
    w = 0.5 ** (age / 550.0)
    models = {}
    for (st, kd), idx in feat.groupby(["station", "kind"]).groups.items():
        ii = feat.index.get_indexer(idx)
        if len(ii) >= 120:
            models[(st, kd)] = _StationModel().fit(X.iloc[ii], y[ii], w[ii])
    pooled = {}
    for kd in feat["kind"].unique():
        ii = np.where(feat["kind"].values == kd)[0]
        pooled[kd] = _StationModel().fit(X.iloc[ii], y[ii], w[ii])
    allm = _StationModel().fit(X, y, w)
    return models, pooled, allm


def _bucket_probs(buckets, mu_map, w_mid):
    out = pd.Series(np.nan, index=buckets.index)
    lo = pd.to_numeric(buckets["lo"], errors="coerce").values
    hi = pd.to_numeric(buckets["hi"], errors="coerce").values
    lo = np.where(np.isnan(lo), -np.inf, lo)
    hi = np.where(np.isnan(hi), np.inf, hi)
    keys = list(zip(buckets["station"].astype(str), buckets["kind"].astype(str).str.lower(),
                    pd.to_datetime(buckets["date"]).dt.strftime("%Y-%m-%d")))
    ms = np.array([mu_map.get(k, (np.nan, np.nan)) for k in keys], dtype=float).reshape(-1, 2)
    m, s = ms[:, 0], ms[:, 1]
    with np.errstate(invalid="ignore"):
        p = stats.t.cdf((hi + 0.5 - m) / s, DF_T) - stats.t.cdf((lo - 0.5 - m) / s, DF_T)
    # fallback: uniform over the event's buckets
    ev = buckets["event_ticker"] if "event_ticker" in buckets else pd.Series(keys, index=buckets.index).astype(str)
    n_ev = ev.map(ev.value_counts()).values.astype(float)
    p = np.where(np.isnan(p), 1.0 / np.maximum(n_ev, 1), p)
    p = np.clip(p, *CLIP)
    # blend with market mid where a two-sided quote exists
    if w_mid > 0 and {"bid", "ask"} <= set(buckets.columns):
        bid = pd.to_numeric(buckets["bid"], errors="coerce").values
        ask = pd.to_numeric(buckets["ask"], errors="coerce").values
        mid = (bid + ask) / 2
        ok = np.isfinite(mid) & np.isfinite(ask) & (ask > 0) & (ask - bid <= 0.3)
        mid = np.clip(np.where(ok, mid, 0.5), *CLIP)
        lg = lambda q: np.log(q / (1 - q))
        b = 1 / (1 + np.exp(-((1 - w_mid) * lg(p) + w_mid * lg(mid))))
        p = np.where(ok, b, p)
    return np.clip(p, 0.01, 0.99)


def build(train_dir: str, w_mid: float = W_MID, max_date: str | None = None):
    feat = pd.read_csv(os.path.join(train_dir, "features.csv"))
    if max_date is not None:
        feat = feat[pd.to_datetime(feat["date"]) <= pd.Timestamp(max_date)]
    feat["kind"] = feat["kind"].astype(str).str.lower()
    models, pooled, allm = _fit_all(feat)

    def predict(features: pd.DataFrame, buckets: pd.DataFrame) -> pd.Series:
        try:
            f = features.copy().reset_index(drop=True)
            f["kind"] = f["kind"].astype(str).str.lower()
            X = _design(f)
            mu_map = {}
            for i in range(len(f)):
                st, kd = str(f.at[i, "station"]), f.at[i, "kind"]
                mdl = models.get((st, kd)) or pooled.get(kd) or allm
                try:
                    m, s = mdl.predict(X.iloc[[i]])
                    m, s = float(m[0]), float(s[0])
                    if np.isfinite(m) and np.isfinite(s):
                        key = (st, kd, pd.Timestamp(f.at[i, "date"]).strftime("%Y-%m-%d"))
                        mu_map[key] = (m, s)
                except Exception:
                    pass
            b = buckets.reset_index(drop=True)
            p = _bucket_probs(b, mu_map, w_mid)
        except Exception:
            b = buckets.reset_index(drop=True)
            p = np.full(len(b), 0.15)
        return pd.Series(p, index=b["ticker"].values, name="p")

    return predict
