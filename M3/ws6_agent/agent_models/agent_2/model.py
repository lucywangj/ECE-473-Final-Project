"""Kalshi daily temperature forecaster.

1. Per (station, kind) ridge regression of (CLI - NWP ensemble mean) on the individual NWP
   deviations, ensemble mean, persistence (last CLI) and seasonality.
2. Heteroscedastic spread: E|resid| linear in season + NWP inter-model spread.
3. Predictive distribution = kernel-smoothed empirical distribution of standardized
   residuals (captures skew / fat tails), integrated over integer buckets (+-0.5).
4. If the event has quotes: shift (and optionally rescale) the distribution toward the
   market-implied location (regularized), then blend quoted buckets with the mid.
"""
import os
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge

MODELS = ["ecmwf_ifs025", "gfs_seamless", "icon_seamless", "gem_seamless", "ncep_nbm_conus"]
FC = ["fc_" + m for m in MODELS]
PD = ["pd1_share_" + m for m in MODELS]
CFG = dict(alpha=10.0, kde_bw=0.35, sig_floor=1.0, halflife_days=365.0, sig_mult=1.0,
           mkt_lam=0.3, mkt_w=0.3, mkt_scale=1.0)
ZG = np.linspace(-12, 12, 4801)


def _design(f):
    f = f.copy()
    for c in FC + PD + ["last_cli_high", "last_cli_low", "doy"]:
        if c not in f:
            f[c] = np.nan
        f[c] = pd.to_numeric(f[c], errors="coerce")
    fc = f[FC].to_numpy(float)
    n_av = np.isfinite(fc).sum(1)
    ens = np.nanmean(fc, axis=1)
    spread = np.nan_to_num(np.nanstd(fc, axis=1))
    fcf = np.where(np.isfinite(fc), fc, ens[:, None])
    kind = f["kind"].astype(str).str.lower().to_numpy()
    last = np.where(kind == "high", f["last_cli_high"], f["last_cli_low"]).astype(float)
    last = np.where(np.isfinite(last), last, ens)
    doy = f["doy"].to_numpy(float)
    if np.isnan(doy).any():
        doy = np.where(np.isnan(doy), pd.to_datetime(f["date"], errors="coerce").dt.dayofyear, doy)
    doy = np.nan_to_num(doy, nan=180.0)
    s, c = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    pd1 = np.nanmean(f[PD].to_numpy(float), axis=1)
    pd1 = np.where(np.isfinite(pd1), pd1, 0.5)
    X = np.column_stack([fcf - ens[:, None], ens, last - ens, s, c, pd1])  # col 5 = ens
    X = np.nan_to_num(X)
    S = np.column_stack([np.ones(len(f)), s, c, spread])
    return X, S, ens, n_av, last


class _Fit:
    pass


def _fit_group(df, alpha, hl):
    X, S, ens, n_av, _ = _design(df)
    y = df["y"].to_numpy(float)
    ok = np.isfinite(y) & (n_av > 0)
    X, S, y = X[ok], S[ok], y[ok]
    d = pd.to_datetime(df["date"].to_numpy()[ok])
    age = (d.max() - d).days.to_numpy(float)
    w = 0.5 ** (age / hl)
    g = _Fit()
    g.mu, g.sd = X.mean(0), X.std(0) + 1e-6
    g.reg = Ridge(alpha=alpha).fit((X - g.mu) / g.sd, y - X[:, 5], sample_weight=w)
    p = X.shape[1] + 1
    r = (y - X[:, 5] - g.reg.predict((X - g.mu) / g.sd)) * np.sqrt(len(y) / max(len(y) - p, 1))
    g.sreg = Ridge(alpha=1.0).fit(S, np.abs(r), sample_weight=w)
    sig = np.maximum(g.sreg.predict(S), 0.3) * np.sqrt(np.pi / 2)
    z = r / sig
    z = z / np.sqrt(np.average(z ** 2, weights=w))
    wn = w / w.sum()
    bw = CFG["kde_bw"]
    sc = np.sqrt(1 - bw ** 2)
    g.cdf = np.array([(norm.cdf((zz - sc * z) / bw) * wn).sum() for zz in ZG])
    g.cdf[0], g.cdf[-1] = 0.0, 1.0
    return g


def _predict_group(g, df):
    X, S, ens, n_av, last = _design(df)
    mu = X[:, 5] + g.reg.predict((X - g.mu) / g.sd)
    sig = np.maximum(g.sreg.predict(S), 0.3) * np.sqrt(np.pi / 2) * CFG["sig_mult"]
    sig = np.maximum(sig, CFG["sig_floor"])
    bad = n_av == 0
    if bad.any():  # no NWP at all: wide distribution around persistence
        mu = np.where(bad, last, mu)
        sig = np.where(bad, 7.0, sig)
    return mu, sig


def _F(g, x, mu, sig):
    z = (x - mu) / sig
    out = np.interp(np.clip(np.nan_to_num(z), ZG[0], ZG[-1]), ZG, g.cdf)
    return np.where(np.isposinf(x), 1.0, np.where(np.isneginf(x), 0.0, out))


def _bprob(g, lo, hi, mu, sig):
    return np.clip(_F(g, hi + 0.5, mu, sig) - _F(g, lo - 0.5, mu, sig), 0.0, 1.0)


def build(train_dir: str):
    return build_from_frame(pd.read_csv(os.path.join(train_dir, "features.csv")))


def build_from_frame(f):
    f = f[np.isfinite(pd.to_numeric(f["y"], errors="coerce"))].copy()
    f["kind"] = f["kind"].astype(str).str.lower()
    a, hl = CFG["alpha"], CFG["halflife_days"]
    groups = {key: _fit_group(d, a, hl) for key, d in f.groupby(["station", "kind"])}
    pooled = {k: _fit_group(d, a, hl) for k, d in f.groupby("kind")}

    def predict(features: pd.DataFrame, buckets: pd.DataFrame) -> pd.Series:
        try:
            out = _predict(features, buckets)
            if len(out) == len(buckets) and np.isfinite(out.to_numpy()).all():
                return out
        except Exception:
            pass
        n = buckets.groupby("event_ticker")["ticker"].transform("size").clip(lower=1)
        return pd.Series((1.0 / n).to_numpy(), index=buckets["ticker"].values)

    def _predict(features, buckets):
        feats = features.copy()
        feats["kind"] = feats["kind"].astype(str).str.lower()
        feats["date"] = feats["date"].astype(str)
        feats = feats.drop_duplicates(["station", "kind", "date"], keep="last")
        b = buckets.copy().reset_index(drop=True)
        b["kind"] = b["kind"].astype(str).str.lower()
        b["date"] = b["date"].astype(str)
        fcols = [c for c in feats.columns if c not in ("station", "kind", "date")]
        m = b.drop(columns=[c for c in fcols if c in b.columns]).merge(
            feats, on=["station", "kind", "date"], how="left")
        lo = pd.to_numeric(m["lo"], errors="coerce").to_numpy(float)
        hi = pd.to_numeric(m["hi"], errors="coerce").to_numpy(float)
        lo = np.where(np.isnan(lo), -np.inf, lo)
        hi = np.where(np.isnan(hi), np.inf, hi)
        bid = pd.to_numeric(m["bid"], errors="coerce").to_numpy(float) if "bid" in m else np.full(len(m), np.nan)
        ask = pd.to_numeric(m["ask"], errors="coerce").to_numpy(float) if "ask" in m else np.full(len(m), np.nan)
        mid = (bid + ask) / 2
        mid = np.where((mid >= 0) & (mid <= 1), mid, np.nan)
        p = np.full(len(m), np.nan)
        ev = m["event_ticker"].astype(str).to_numpy()
        for key, idx in m.groupby(["station", "kind"]).indices.items():
            g = groups.get(key) or pooled.get(key[1]) or next(iter(pooled.values()))
            sub = m.iloc[idx]
            mu, sig = _predict_group(g, sub)
            if np.isnan(mu).any():  # missing features: center on the bucket ladder
                ctr = np.nanmedian(np.where(np.isfinite(lo[idx] + hi[idx]), (lo[idx] + hi[idx]) / 2, np.nan))
                mu = np.where(np.isnan(mu), ctr if np.isfinite(ctr) else 60.0, mu)
                sig = np.where(np.isnan(sig), 8.0, sig)
            mu, sig = _market_adjust(g, ev[idx], lo[idx], hi[idx], mid[idx], mu, sig)
            p[idx] = _bprob(g, lo[idx], hi[idx], mu, sig)
        w = CFG["mkt_w"]
        if w > 0:
            p = np.where(np.isfinite(mid), (1 - w) * p + w * mid, p)
        p = np.clip(np.nan_to_num(p, nan=0.1), 0.005, 0.995)
        return pd.Series(p, index=m["ticker"].values)

    return predict


def _market_adjust(g, ev, lo, hi, mid, mu, sig):
    """Per event, find the location shift (and scale) that best fits the quoted mids,
    shrunk toward the model with a Gaussian prior of width sig/sqrt(lam)."""
    lam = CFG["mkt_lam"]
    if lam >= 1e6 or not np.isfinite(mid).any():
        return mu, sig
    mu, sig = mu.copy(), sig.copy()
    shifts = np.arange(-8, 8.01, 0.1)
    scales = np.array([0.75, 1.0, 1.33]) if CFG["mkt_scale"] > 0 else np.array([1.0])
    for e in np.unique(ev):
        j = np.where((ev == e) & np.isfinite(mid))[0]
        if len(j) == 0:
            continue
        m0, s0 = mu[j[0]], sig[j[0]]
        q = np.clip(mid[j], 0.01, 0.99)
        best, arg = np.inf, (0.0, 1.0)
        for sc in scales:
            M = m0 + shifts[:, None]
            P = np.clip(_bprob(g, lo[j][None, :], hi[j][None, :], M, s0 * sc), 1e-4, 1 - 1e-4)
            ce = -(q * np.log(P) + (1 - q) * np.log(1 - P)).sum(1)
            ce = ce + 0.5 * lam * (shifts / s0) ** 2 + 2.0 * lam * np.log(sc) ** 2
            k = np.argmin(ce)
            if ce[k] < best:
                best, arg = ce[k], (shifts[k], sc)
        all_e = ev == e
        mu[all_e] = m0 + arg[0]
        sig[all_e] = s0 * arg[1]
    return mu, sig
