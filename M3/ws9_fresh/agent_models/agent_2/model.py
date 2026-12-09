"""Kalshi daily temperature forecaster.

Per-(station,kind) ridge regression of (y - mos_nbs) on forecast differences, obs and season;
heteroscedastic scale model (log sigma linear in NBS spread, NWP spread, season) fitted on
out-of-fold residuals; Student-t predictive distribution discretised to integers; for highs the
distribution is truncated below the observed max since midnight. Optional log-odds blend with
the market mid when a quote exists.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats, optimize

FC = ["fc_ecmwf_ifs025", "fc_gfs_seamless", "fc_icon_seamless", "fc_gem_seamless", "fc_ncep_nbm_conus"]
MOS = ["mos_gfs", "mos_nam"]
W_MKT = 0.75      # weight on market log-odds when a quote exists
RENORM = False
ALPHA = 200.0     # ridge penalty (chosen on two time holdouts)
KGRID = np.arange(-60, 160)


def _num(df, c):
    return pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(np.nan, index=df.index)


def _base(df):
    kind = df["kind"].astype(str).values
    base = _num(df, "mos_nbs")
    cday = np.where(kind == "high", _num(df, "nbs_cday_max"), _num(df, "nbs_cday_min"))
    cday = pd.Series(cday, index=df.index)
    base = base.fillna(cday)
    for c in MOS + FC + ["obs_tmpf"]:
        base = base.fillna(_num(df, c))
    return base.fillna(60.0), cday


def _raw(df):
    """Return dict of raw difference features (may contain NaN)."""
    base, cday = _base(df)
    kind = df["kind"].astype(str).values
    X = {}
    X["d_cday"] = cday - base
    for c in MOS + FC:
        X["d_" + c] = _num(df, c) - base
    X["d_obs"] = _num(df, "obs_tmpf") - base
    X["dew_dep"] = _num(df, "obs_tmpf") - _num(df, "obs_dwpf")
    X["sknt"] = _num(df, "obs_sknt")
    X["sky"] = _num(df, "obs_sky")
    X["chg3"] = _num(df, "obs_tmpf_3h_change")
    lc = np.where(kind == "high", _num(df, "last_cli_high"), _num(df, "last_cli_low"))
    X["d_lastcli"] = pd.Series(lc, index=df.index) - base
    om = _num(df, "obs_max_since_midnight") - base
    X["d_omax"] = om.clip(lower=-8)
    doy = _num(df, "doy").fillna(180)
    X["s1"] = np.sin(2 * np.pi * doy / 365.25)
    X["c1"] = np.cos(2 * np.pi * doy / 365.25)
    R = pd.DataFrame(X, index=df.index)
    fcd = R[["d_" + c for c in FC]]
    R["nwp_sd"] = fcd.sub(fcd.mean(axis=1), axis=0).std(axis=1)
    R["nbs_sd"] = _num(df, "mos_nbs_sd")
    return base, R


FEATS = ["d_cday"] + ["d_" + c for c in MOS + FC] + ["d_obs", "dew_dep", "sknt", "sky", "chg3",
                                                      "d_lastcli", "d_omax", "s1", "c1"]


class _Group:
    def fit(self, R, r):
        self.med = R[FEATS].median().fillna(0.0)
        X = R[FEATS].fillna(self.med)
        self.mu = X.mean()
        self.sd = X.std().replace(0, 1).fillna(1)
        Z = ((X - self.mu) / self.sd).values
        n, p = Z.shape
        A = Z.T @ Z + ALPHA * np.eye(p)
        self.b0 = r.mean()
        self.beta = np.linalg.solve(A, Z.T @ (r - self.b0))
        return self

    def pred(self, R):
        X = R[FEATS].fillna(self.med)
        Z = ((X - self.mu) / self.sd).values
        return self.b0 + Z @ self.beta


def _scale_X(R):
    nbs = np.log(R["nbs_sd"].fillna(2.0).clip(0.5, 10))
    nwp = np.log(R["nwp_sd"].fillna(1.5).clip(0.3, 10))
    return np.column_stack([np.ones(len(R)), nbs, nwp, R["s1"].values, R["c1"].values])


def _fit_scale(R, res, df_t):
    S = _scale_X(R)

    def nll(g):
        s = np.exp(S @ g)
        return -stats.t.logpdf(res / s, df_t).sum() + np.log(s).sum() + 0.5 * (g[1:] ** 2).sum()

    g0 = np.zeros(S.shape[1]); g0[0] = np.log(res.std() * 0.85 + 1e-3)
    return optimize.minimize(nll, g0, method="L-BFGS-B").x


def _oof(R, r, k=5):
    n = len(r); idx = np.arange(n); out = np.zeros(n)
    for f in range(k):
        te = idx[f * n // k:(f + 1) * n // k]
        tr = np.setdiff1d(idx, te)
        out[te] = r[te] - _Group().fit(R.iloc[tr], r[tr]).pred(R.iloc[te])
    return out


def fit(train_feat):
    f = train_feat[train_feat["y"].notna()].sort_values("date").reset_index(drop=True)
    base, R = _raw(f)
    r = (f["y"] - base).values
    models = {}
    res_all = {}
    for key, idx in f.groupby(["station", "kind"]).groups.items():
        idx = np.asarray(idx)
        m = _Group().fit(R.iloc[idx], r[idx])
        res_all[key] = (_oof(R.iloc[idx], r[idx]), idx)
        models[key] = m
    for kd in ["high", "low"]:  # pooled fallback per kind
        idx = np.where(f["kind"].values == kd)[0]
        if len(idx):
            models[("*", kd)] = _Group().fit(R.iloc[idx], r[idx])
    # t degrees of freedom from pooled standardized OOF residuals (rough scale by group std)
    z = np.concatenate([o / o.std() for o, _ in res_all.values()])
    df_t = float(np.clip(stats.t.fit(z, floc=0)[0], 3, 50))
    scales = {}
    for key, (o, idx) in res_all.items():
        scales[key] = _fit_scale(R.iloc[idx], o, df_t)
    for kd in ["high", "low"]:
        ks = [k for k in res_all if k[1] == kd]
        if ks:
            o = np.concatenate([res_all[k][0] for k in ks]); idx = np.concatenate([res_all[k][1] for k in ks])
            scales[("*", kd)] = _fit_scale(R.iloc[idx], o, df_t)
    return dict(models=models, scales=scales, df_t=df_t)


def pmf_rows(M, feats):
    """Matrix of integer pmfs over KGRID, one row per feats row."""
    feats = feats.reset_index(drop=True)
    base, R = _raw(feats)
    n = len(feats)
    mu = np.zeros(n); s = np.ones(n)
    kinds = feats["kind"].astype(str).values; sts = feats["station"].astype(str).values
    keys = []
    for st, kd in zip(sts, kinds):
        key = (st, kd)
        if key not in M["models"]:
            key = ("*", kd) if ("*", kd) in M["models"] else ("*", "high")
        keys.append(key)
    keys = np.array([a + "|" + b for a, b in keys])
    for k in np.unique(keys):
        idx = np.where(keys == k)[0]; key = tuple(k.split("|"))
        Ri = R.iloc[idx]
        mu[idx] = base.values[idx] + M["models"][key].pred(Ri)
        s[idx] = np.exp(_scale_X(Ri) @ M["scales"][key])
    s = np.clip(s, 0.7, 8.0)
    cdf = stats.t.cdf((KGRID[None, :] + 0.5 - mu[:, None]) / s[:, None], M["df_t"])
    P = np.diff(np.concatenate([np.zeros((n, 1)), cdf], axis=1), axis=1)
    P[:, -1] += 1 - cdf[:, -1]
    omax = _num(feats, "obs_max_since_midnight").values
    lb = np.where((kinds == "high") & np.isfinite(omax), np.round(omax) - 1, -np.inf)
    P = np.where(KGRID[None, :] < lb[:, None], P * 0.02, P)
    P = np.maximum(P, 0)
    return P / P.sum(1, keepdims=True)


def bucket_probs(M, feats, buckets, w_mkt=None):
    w_mkt = W_MKT if w_mkt is None else w_mkt
    feats = feats.reset_index(drop=True).drop_duplicates(["station", "kind", "date"], keep="last").reset_index(drop=True)
    P = pmf_rows(M, feats) if len(feats) else np.zeros((0, len(KGRID)))
    key = {(s, k, d): i for i, (s, k, d) in enumerate(zip(feats["station"].astype(str), feats["kind"].astype(str), feats["date"].astype(str)))}
    out = np.full(len(buckets), np.nan)
    lo = pd.to_numeric(buckets["lo"], errors="coerce").fillna(-np.inf).values
    hi = pd.to_numeric(buckets["hi"], errors="coerce").fillna(np.inf).values
    for j, (s, k, d) in enumerate(zip(buckets["station"].astype(str), buckets["kind"].astype(str), buckets["date"].astype(str))):
        i = key.get((s, k, d))
        if i is None:
            continue
        m = (KGRID >= lo[j]) & (KGRID <= hi[j])
        out[j] = P[i][m].sum()
    out = pd.Series(out, index=buckets.index)
    # fill missing with 1/(#buckets in event)
    nb = buckets.groupby("event_ticker")["ticker"].transform("count") if "event_ticker" in buckets else 6
    out = out.fillna(1.0 / nb)
    if w_mkt > 0 and "bid" in buckets and "ask" in buckets:
        bid = pd.to_numeric(buckets["bid"], errors="coerce"); ask = pd.to_numeric(buckets["ask"], errors="coerce")
        mid = ((bid + ask) / 2).clip(0.01, 0.99)
        ok = mid.notna() & ((ask - bid) <= 0.25)
        lp = np.log(out.clip(0.003, 0.997) / (1 - out.clip(0.003, 0.997)))
        lm = np.log(mid / (1 - mid))
        bl = 1 / (1 + np.exp(-((1 - w_mkt) * lp + w_mkt * lm)))
        out = out.where(~ok, bl)
        if RENORM and "event_ticker" in buckets:
            tot = out.groupby(buckets["event_ticker"].values).transform("sum")
            out = (out / tot.replace(0, np.nan)).fillna(out)
    return out.clip(0.005, 0.995)


def build(train_dir: str):
    feats = pd.read_csv(os.path.join(train_dir, "features.csv"))
    M = fit(feats)

    def predict(features: pd.DataFrame, buckets: pd.DataFrame) -> pd.Series:
        try:
            p = bucket_probs(M, features, buckets)
        except Exception:
            nb = buckets.groupby("event_ticker")["ticker"].transform("count") if "event_ticker" in buckets else 6
            p = pd.Series(1.0 / nb, index=buckets.index).fillna(1 / 6).clip(0.01, 0.99)
        return pd.Series(p.values, index=buckets["ticker"].values, name="p")

    return predict
