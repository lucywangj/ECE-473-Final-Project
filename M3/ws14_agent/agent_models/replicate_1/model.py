"""Kalshi daily high/low temperature forecaster.

Per (station, kind): ridge regression of CLI value on bias-corrected NWP forecasts,
seasonal harmonics and persistence; Student-t predictive distribution with a
heteroscedastic scale (model spread + season). The continuous distribution is
discretised to integer degF and summed over each bucket [lo, hi].
"""
import os
import numpy as np
import pandas as pd
from scipy import stats, optimize

MODELS = ["ecmwf_ifs025", "gfs_seamless", "icon_seamless", "gem_seamless", "ncep_nbm_conus"]
FC = ["fc_" + m for m in MODELS]
RIDGE = 20.0
ALPHA = 0.75     # weight on the online residual-bias correction
HALFLIFE = 10.0  # days, EWMA half-life of recent residuals
P_CLIP = (0.002, 0.998)


def _doy_terms(doy):
    a = 2 * np.pi * np.asarray(doy, float) / 365.25
    return np.column_stack([np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)])


def _ffill(df):
    df = df.copy()
    for c in FC + ["last_cli_high", "last_cli_low", "doy"]:
        if c not in df:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df["doy"].isna().any():
        d = pd.to_datetime(df["date"], errors="coerce")
        df["doy"] = df["doy"].fillna(d.dt.dayofyear).fillna(180)
    return df


class _Group:
    """Model for one (station, kind) group (or a pooled fallback for one kind)."""

    def fit(self, df, kind, pooled=False):
        self.kind = kind
        df = df[df["y"].notna()]
        y = df["y"].values.astype(float)
        # per-model additive bias (relative to y)
        self.bias = {c: np.nanmean(df[c].values - y) if df[c].notna().sum() > 30 else 0.0 for c in FC}
        self.clim = self._clim_fit(df)
        X, spread = self._design(df)
        self.mu_x = X.mean(0)
        self.sd_x = X.std(0) + 1e-6
        Z = (X - self.mu_x) / self.sd_x
        # time-blocked CV residuals for the scale model
        n = len(y)
        resid = np.empty(n)
        folds = np.array_split(np.arange(n), 5)
        for idx in folds:
            tr = np.setdiff1d(np.arange(n), idx)
            b = self._ridge(Z[tr], y[tr])
            resid[idx] = y[idx] - (b[0] + Z[idx] @ b[1:])
        self.beta = self._ridge(Z, y)
        dates = pd.to_datetime(df["date"]).values
        self.hist = pd.Series(resid, index=pd.DatetimeIndex(dates)).sort_index()
        self.lag = 1 if kind == "high" else 2
        if pooled:
            self.hist = pd.Series(dtype=float)
        corr = online_corr(self.hist, pd.DatetimeIndex(dates), self.lag)
        self._fit_scale(resid - corr, spread, df["doy"].values)
        return self

    def _clim_fit(self, df):
        H = np.column_stack([np.ones(len(df)), _doy_terms(df["doy"].values)])
        c, *_ = np.linalg.lstsq(H, df["y"].values.astype(float), rcond=None)
        return c

    def _clim(self, doy):
        return np.column_stack([np.ones(len(doy)), _doy_terms(doy)]) @ self.clim

    def _ridge(self, Z, y):
        A = np.column_stack([np.ones(len(y)), Z])
        P = RIDGE * np.eye(A.shape[1])
        P[0, 0] = 0
        return np.linalg.solve(A.T @ A + P, A.T @ y)

    def _design(self, df):
        n = len(df)
        F = np.column_stack([df[c].values - self.bias[c] for c in FC]).astype(float)
        ens = np.nanmean(np.where(np.isnan(F).all(1, keepdims=True), 0, F), 1) if n else np.zeros(0)
        allnan = np.isnan(F).all(1)
        clim = self._clim(df["doy"].values)
        last = df["last_cli_high" if self.kind == "high" else "last_cli_low"].values.astype(float)
        last = np.where(np.isnan(last), clim, last)
        ens = np.where(allnan, 0.5 * clim + 0.5 * last, ens)
        Fi = np.where(np.isnan(F), ens[:, None], F)
        spread = np.where(allnan, 6.0, np.nanstd(np.where(np.isnan(F), ens[:, None], F), 1))
        self._allnan = allnan
        X = np.column_stack([Fi, ens - clim, last - clim, _doy_terms(df["doy"].values)])
        return X, spread

    def _scale_design(self, spread, doy):
        return np.column_stack([np.ones(len(spread)), np.log(spread + 1.0), _doy_terms(doy)[:, :2]])

    def _fit_scale(self, r, spread, doy):
        S = self._scale_design(spread, doy)

        def nll(p):
            nu = 2.5 + np.exp(p[0])
            s = np.exp(S @ p[1:])
            return -stats.t.logpdf(r / s, nu).sum() + np.log(s).sum()

        p0 = np.r_[np.log(5.0), np.log(np.std(r)), 0, 0, 0]
        res = optimize.minimize(nll, p0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-4})
        self.nu = 2.5 + np.exp(res.x[0])
        self.sp = res.x[1:]

    def dist(self, df):
        X, spread = self._design(df)
        Z = (X - self.mu_x) / self.sd_x
        mu = self.beta[0] + Z @ self.beta[1:]
        s = np.exp(self._scale_design(spread, df["doy"].values) @ self.sp)
        s = np.where(self._allnan, s * 2.0, s)
        return mu, s, self.nu


def online_corr(hist, targets, lag):
    """ALPHA * EWMA of residuals observed up to (target - lag days); 0 if none."""
    hist = hist.dropna()
    hist = hist[~hist.index.duplicated(keep="last")].sort_index()
    if len(hist) == 0 or ALPHA == 0:
        return np.zeros(len(targets))
    e = hist.ewm(halflife=pd.Timedelta(days=HALFLIFE), times=hist.index).mean()
    q = pd.DatetimeIndex(targets) - pd.Timedelta(days=lag)
    last = hist.index.values
    pos = np.searchsorted(last, q.values, side="right") - 1
    v = np.where(pos >= 0, e.values[np.maximum(pos, 0)], 0.0)
    # decay toward zero if the latest residual is stale
    age = np.where(pos >= 0, (q.values - last[np.maximum(pos, 0)]) / np.timedelta64(1, "D"), np.inf)
    v = np.nan_to_num(v) * np.power(0.5, np.maximum(age, 0) / HALFLIFE)
    return ALPHA * v


def bucket_probs(mu, s, nu, lo, hi):
    lo = np.where(np.isfinite(lo), lo - 0.5, -np.inf)
    hi = np.where(np.isfinite(hi), hi + 0.5, np.inf)
    p = stats.t.cdf((hi - mu) / s, nu) - stats.t.cdf((lo - mu) / s, nu)
    return p


def fit_all(train):
    train = _ffill(train)
    groups, pooled = {}, {}
    for (st, k), d in train.groupby(["station", "kind"]):
        d = d.sort_values("date")
        if d["y"].notna().sum() >= 150:
            groups[(st, k)] = _Group().fit(d, k)
    for k, d in train.groupby("kind"):
        pooled[k] = _Group().fit(d.sort_values("date"), k, pooled=True)
    return groups, pooled


def _observations(f):
    """(station, date) -> (high, low) observed CLI values reconstructed from last_cli_*."""
    o = f[["station", "last_cli_date", "last_cli_high", "last_cli_low"]].dropna(subset=["last_cli_date"]).copy()
    o["last_cli_date"] = pd.to_datetime(o["last_cli_date"], errors="coerce")
    o = o.dropna(subset=["last_cli_date"]).drop_duplicates(["station", "last_cli_date"], keep="last")
    return o.set_index(["station", "last_cli_date"])


def predict_dist(groups, pooled, features):
    f = _ffill(features).reset_index(drop=True)
    try:
        obs = _observations(f)
    except Exception:
        obs = None
    mu = np.full(len(f), np.nan)
    s = np.full(len(f), np.nan)
    nu = np.full(len(f), 5.0)
    for (st, k), d in f.groupby(["station", "kind"]):
        g = groups.get((st, k))
        unseen = g is None
        if unseen:
            g = pooled.get(k) or pooled.get("high") or next(iter(pooled.values()))
        try:
            m, sc, n = g.dist(d)
        except Exception:
            m, sc, n = np.full(len(d), 60.0), np.full(len(d), 15.0), 5.0
        if unseen:
            sc = sc * 1.5
        try:
            dts = pd.to_datetime(d["date"])
            col = "last_cli_high" if k == "high" else "last_cli_low"
            yo = np.full(len(d), np.nan)
            if obs is not None and st in obs.index.get_level_values(0):
                ob = obs.loc[st][col]
                yo = ob.reindex(pd.DatetimeIndex(dts)).values.astype(float)
            new = pd.Series(yo - m, index=pd.DatetimeIndex(dts)).dropna()
            hist = g.hist if not unseen else pd.Series(dtype=float)
            if not unseen:
                hist = hist[hist.index < new.index.min()] if len(new) else hist
            hist = pd.concat([hist, new])
            m = m + online_corr(hist, pd.DatetimeIndex(dts), 1 if k == "high" else 2)
        except Exception:
            pass
        mu[d.index], s[d.index], nu[d.index] = m, sc, n
    f["mu"], f["s"], f["nu"] = mu, s, nu
    return f


def build(train_dir: str):
    train = pd.read_csv(os.path.join(train_dir, "features.csv"))
    groups, pooled = fit_all(train)

    def predict(features: pd.DataFrame, buckets: pd.DataFrame) -> pd.Series:
        out = pd.Series(0.5, index=buckets["ticker"].values if "ticker" in buckets else buckets.index, dtype=float)
        try:
            f = predict_dist(groups, pooled, features)
            key = f[["station", "kind", "date", "mu", "s", "nu"]].copy()
            key["date"] = key["date"].astype(str)
            key = key.drop_duplicates(["station", "kind", "date"])
            b = buckets.copy()
            b["date"] = b["date"].astype(str)
            b["_i"] = np.arange(len(b))
            m = b.merge(key, on=["station", "kind", "date"], how="left")
            m = m.sort_values("_i")
            lo = pd.to_numeric(m["lo"], errors="coerce").values
            hi = pd.to_numeric(m["hi"], errors="coerce").values
            lo = np.where(np.isnan(lo), -np.inf, lo)
            hi = np.where(np.isnan(hi), np.inf, hi)
            mu = m["mu"].values.astype(float)
            s = m["s"].values.astype(float)
            nu = m["nu"].fillna(5.0).values.astype(float)
            # missing features: centre on the bucket ladder with a wide spread
            ok = np.isfinite(mu) & np.isfinite(s)
            if (~ok).any():
                mids = np.where(np.isfinite(lo) & np.isfinite(hi), (lo + hi) / 2, np.nan)
                cen = pd.Series(mids).groupby(m["event_ticker"].values).transform("mean").values
                mu = np.where(ok, mu, np.nan_to_num(cen, nan=60.0))
                s = np.where(ok, s, 6.0)
            p = bucket_probs(mu, s, nu, lo, hi)
            # renormalise within event so probabilities sum to 1 when the ladder is complete
            ev = pd.Series(p).groupby(m["event_ticker"].values).transform("sum").values
            p = np.where((ev > 0.9) & (ev < 1.1), p / np.maximum(ev, 1e-9), p)
            p = np.clip(np.nan_to_num(p, nan=0.1), *P_CLIP)
            out[:] = p
        except Exception:
            pass
        return out

    return predict
