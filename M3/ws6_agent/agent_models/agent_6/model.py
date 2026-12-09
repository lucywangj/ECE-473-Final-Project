"""Kalshi daily high/low temperature forecaster.

Per (station, kind): ridge regression of the CLI value on the five NWP forecasts
(missing ones imputed from the others), persistence and seasonality. Predictive
distribution = location + scale * Student-t, with log-scale linear in model spread
and season, fitted by maximum likelihood on out-of-fold residuals of the integer
outcome. Bucket probability = mass of [lo-0.5, hi+0.5]. Optionally blended with the
market mid in logit space. Unseen (station, kind) falls back to a pooled model.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats, optimize

FC = ["fc_ecmwf_ifs025", "fc_gfs_seamless", "fc_icon_seamless",
      "fc_gem_seamless", "fc_ncep_nbm_conus"]
DF_T = 6.0          # Student-t degrees of freedom
RIDGE = 1.0
HARM2 = True
HALF_LIFE = 0     # days; 0 = unweighted
# logit stack  z = c + a*logit(model) + b*logit(mid), refit in build() on priced
# train rows using a model fitted only on earlier dates; these are fallbacks.
STACK_DEFAULT = (0.0, 0.30, 0.90)
CLIP = (0.005, 0.995)


def _prep(f):
    f = f.copy()
    for c in FC:
        if c not in f:
            f[c] = np.nan
        f[c] = pd.to_numeric(f[c], errors="coerce")
    f["doy"] = pd.to_numeric(f.get("doy"), errors="coerce")
    d = pd.to_datetime(f["date"], errors="coerce")
    f["doy"] = f["doy"].fillna(d.dt.dayofyear).fillna(180)
    F = f[FC].to_numpy(float)
    f["n_fc"] = np.isfinite(F).sum(1)
    with np.errstate(all="ignore"):
        f["ens"] = np.nanmean(F, 1)
        f["spread"] = np.nanstd(F, 1)
    f["spread"] = f["spread"].fillna(2.0)
    kind = f["kind"].astype(str).str.lower()
    f["persist"] = np.where(kind == "high", f.get("last_cli_high"), f.get("last_cli_low")).astype(float)
    ang = 2 * np.pi * f["doy"] / 365.25
    f["s1"], f["c1"] = np.sin(ang), np.cos(ang)
    f["s2"], f["c2"] = np.sin(2 * ang), np.cos(2 * ang)
    return f


def _design(f, means):
    """Imputed forecast matrix + extras.  means: per-model offset vs ens."""
    F = f[FC].to_numpy(float).copy()
    ens = f["ens"].to_numpy(float)
    for j, c in enumerate(FC):
        m = ~np.isfinite(F[:, j])
        F[m, j] = ens[m] + means[j]
    pers = f["persist"].to_numpy(float)
    pers = np.where(np.isfinite(pers), pers, ens)
    cols = [F, pers - ens, f["s1"], f["c1"]]
    if HARM2:
        cols += [f["s2"], f["c2"]]
    X = np.column_stack(cols)
    return X


def _sdesign(f):
    sp = np.log(f["spread"].to_numpy(float) + 0.5)
    return np.column_stack([np.ones(len(f)), sp, f["s1"], f["c1"]])


def _ridge(X, y, alpha, sw=None):
    sw = np.ones(len(y)) if sw is None else sw / sw.mean()
    mu, sd = np.average(X, 0, sw), X.std(0) + 1e-9
    ym = np.average(y, weights=sw)
    Z = (X - mu) / sd
    A = (Z * sw[:, None]).T @ Z + alpha * np.eye(Z.shape[1])
    w = np.linalg.solve(A, (Z * sw[:, None]).T @ (y - ym))
    return dict(mu=mu, sd=sd, w=w, b=ym)


def _rpred(m, X):
    return m["b"] + ((X - m["mu"]) / m["sd"]) @ m["w"]


def _cdf(x, loc, sc):
    return stats.t.cdf((x - loc) / sc, DF_T)


def _fit_scale(S, loc, y):
    def nll(th):
        sc = np.exp(S @ th)
        p = _cdf(y + 0.5, loc, sc) - _cdf(y - 0.5, loc, sc)
        return -np.log(np.clip(p, 1e-9, 1)).sum() + 0.5 * (th[1:] ** 2).sum()
    th0 = np.zeros(S.shape[1]); th0[0] = np.log(2.0)
    return optimize.minimize(nll, th0, method="Nelder-Mead",
                             options=dict(maxiter=3000, xatol=1e-4, fatol=1e-4)).x


def _fit_group(f):
    f = f[(f["n_fc"] >= 2) & f["y"].notna()].copy()
    F = f[FC].to_numpy(float)
    means = np.array([np.nanmean(F[:, j] - f["ens"].to_numpy()) if np.isfinite(F[:, j]).any() else 0.0
                      for j in range(len(FC))])
    means = np.nan_to_num(means)
    X = _design(f, means)
    y = f["y"].to_numpy(float)
    if HALF_LIFE > 0:
        age = (pd.to_datetime(f["date"]).max() - pd.to_datetime(f["date"])).dt.days.to_numpy()
        sw = 0.5 ** (age / HALF_LIFE)
    else:
        sw = np.ones(len(y))
    # out-of-fold locations (5 contiguous folds) for honest residual scale
    oof = np.empty(len(y))
    folds = np.array_split(np.arange(len(y)), 5)
    for idx in folds:
        tr = np.setdiff1d(np.arange(len(y)), idx)
        oof[idx] = _rpred(_ridge(X[tr], y[tr], RIDGE, sw[tr]), X[idx])
    m = _ridge(X, y, RIDGE, sw)
    th = _fit_scale(_sdesign(f), oof, y)
    return dict(means=means, m=m, th=th)


def _clim_fallback(f, g):
    # no forecasts at all: persistence with wide scale
    return f["persist"].fillna(g)


def _lg(x):
    x = np.clip(x, *CLIP)
    return np.log(x / (1 - x))


def build(train_dir: str, fit_stack: bool = True):
    raw = pd.read_csv(os.path.join(train_dir, "features.csv"))
    tf = _prep(raw)
    tf = tf[tf["y"].notna()]
    models = {}
    for key, g in tf.groupby(["station", "kind"]):
        if ((g["n_fc"] >= 2).sum()) > 100:
            models[key] = _fit_group(g)
    pooled = {k: _fit_group(g) for k, g in tf.groupby("kind")}
    gmean = {k: g["y"].mean() for k, g in tf.groupby("kind")}

    def dist(feat):
        """Return DataFrame (station, kind, date) -> loc, scale."""
        f = _prep(feat)
        loc = np.full(len(f), np.nan); sc = np.full(len(f), np.nan)
        for i_key, idx in f.groupby(["station", "kind"]).groups.items():
            g = f.loc[idx]
            mdl = models.get(i_key) or pooled.get(i_key[1]) or next(iter(pooled.values()))
            X = _design(g, mdl["means"])
            l = _rpred(mdl["m"], X)
            s = np.exp(np.clip(_sdesign(g) @ mdl["th"], -1, 3))
            no = (g["n_fc"].to_numpy() == 0)
            if no.any():
                l[no] = _clim_fallback(g, gmean.get(i_key[1], 60.0)).to_numpy()[no]
                s[no] = 6.0
            ii = f.index.get_indexer(idx)
            loc[ii], sc[ii] = l, s
        out = f[["station", "kind", "date"]].copy()
        out["loc"] = np.where(np.isfinite(loc), loc, 60.0)
        out["scale"] = np.where(np.isfinite(sc), sc, 8.0)
        return out.drop_duplicates(["station", "kind", "date"])

    def predict(features: pd.DataFrame, buckets: pd.DataFrame, stack="auto") -> pd.Series:
        st = predict.stack if isinstance(stack, str) else stack
        b = buckets.reset_index(drop=True).copy()
        try:
            d = dist(features)
            b["date"] = b["date"].astype(str); d["date"] = d["date"].astype(str)
            b = b.merge(d, on=["station", "kind", "date"], how="left")
        except Exception:
            b["loc"], b["scale"] = np.nan, np.nan
        lo = pd.to_numeric(b["lo"], errors="coerce").fillna(-np.inf).to_numpy()
        hi = pd.to_numeric(b["hi"], errors="coerce").fillna(np.inf).to_numpy()
        loc = b["loc"].to_numpy(float); sc = b["scale"].to_numpy(float)
        ok = np.isfinite(loc) & np.isfinite(sc)
        p = np.full(len(b), np.nan)
        p[ok] = _cdf(hi[ok] + 0.5, loc[ok], sc[ok]) - _cdf(lo[ok] - 0.5, loc[ok], sc[ok])
        bid = pd.to_numeric(b["bid"], errors="coerce") if "bid" in b else pd.Series(np.nan, index=b.index)
        ask = pd.to_numeric(b["ask"], errors="coerce") if "ask" in b else pd.Series(np.nan, index=b.index)
        mid = ((bid + ask) / 2).to_numpy(float)
        # fallback when model has no value: market mid, else uniform over event
        n_ev = b.groupby(b["event_ticker"].astype(str))["ticker"].transform("size").to_numpy()
        pm = np.where(np.isfinite(p), p, np.where(np.isfinite(mid), mid, 1.0 / np.maximum(n_ev, 1)))
        pm = np.clip(pm, *CLIP)
        if st is not None:
            c, a, w = st
            hm = np.isfinite(mid) & np.isfinite(p)
            z = np.where(hm, c + a * _lg(pm) + w * _lg(np.where(hm, mid, 0.5)), _lg(pm))
            pm = 1 / (1 + np.exp(-z))
        pm = np.where(np.isfinite(pm), pm, 0.5)
        return pd.Series(np.clip(pm, *CLIP), index=b["ticker"].values, name="p")

    predict.dist = dist
    predict.stack = STACK_DEFAULT
    bpath = os.path.join(train_dir, "buckets.csv")
    if fit_stack and os.path.exists(bpath):
        try:
            predict.stack = _fit_stack(raw, pd.read_csv(bpath), train_dir) or STACK_DEFAULT
        except Exception:
            predict.stack = STACK_DEFAULT
    return predict


def _fit_stack(raw, bk, train_dir):
    """Fit the logit stack on priced train buckets, with the weather model
    refitted only on dates before the first priced date (out-of-sample)."""
    from sklearn.linear_model import LogisticRegression
    import tempfile
    pr = bk[bk["bid"].notna() & bk["ask"].notna() & bk["result"].notna()]
    if len(pr) < 300:
        return None
    first = str(pr["date"].min())
    with tempfile.TemporaryDirectory(dir=train_dir) as td:
        raw[raw["date"].astype(str) < first].to_csv(os.path.join(td, "features.csv"), index=False)
        p0 = build(td, fit_stack=False)
    fe = raw[raw["date"].astype(str) >= first].drop(columns=["y"])
    pm = p0(fe, pr, stack=None).to_numpy()
    mid = ((pr["bid"] + pr["ask"]) / 2).to_numpy()
    y = (pr["result"].astype(str) == "yes").astype(int).to_numpy()
    X = np.column_stack([_lg(pm), _lg(mid)])
    lr = LogisticRegression(C=10).fit(X, y)
    return (float(lr.intercept_[0]), float(lr.coef_[0, 0]), float(lr.coef_[0, 1]))
