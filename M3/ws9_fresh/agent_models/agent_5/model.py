"""Kalshi daily high/low temperature forecaster.

Mean: per-station ridge regression of (y - NBS CLI-day max/min) on forecast deviations,
observations and season (pooled-by-kind fallback for unseen stations).
Scale: heteroscedastic Student-t, log-sigma linear in station + forecast spread + season,
fit by maximum likelihood on out-of-fold residuals. Integer distribution -> bucket probs.
Highs: truncated below by the max already observed since midnight (soft).
Optional: logit-pool with market mid when a quote exists.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats, optimize
from sklearn.linear_model import Ridge

FC = ['fc_ecmwf_ifs025', 'fc_gfs_seamless', 'fc_icon_seamless', 'fc_gem_seamless', 'fc_ncep_nbm_conus']
MOS = ['mos_nbs', 'mos_gfs', 'mos_nam']
DF = 5.0
ALPHA = 300.0
SIG_INFL = 1.0
LEAK = 0.03          # fraction of below-floor mass kept for highs
W_MKT = {'high': 0.85, 'low': 0.7}  # weight on market logit in pooled forecast (set by validation)
KGRID = np.arange(-60, 141)


def _num(df, c):
    return pd.to_numeric(df[c], errors='coerce') if c in df else pd.Series(np.nan, index=df.index)


def prep(f):
    f = f.copy().reset_index(drop=True)
    hi = (f['kind'].astype(str) == 'high').values
    cday = np.where(hi, _num(f, 'nbs_cday_max'), _num(f, 'nbs_cday_min'))
    nbs = _num(f, 'mos_nbs').values
    fcm = np.nanmean(np.column_stack([_num(f, c) for c in FC[:4]]), axis=1) if len(f) else np.array([])
    base = cday.copy()
    for alt in (nbs, fcm, _num(f, 'obs_tmpf').values):
        base = np.where(np.isnan(base), alt, base)
    base = np.where(np.isnan(base), 60.0, base)
    X = pd.DataFrame(index=f.index)
    for c in MOS + FC:
        d = _num(f, c).values - base
        X['d_' + c] = np.nan_to_num(d, nan=0.0)
        X['m_' + c] = np.isnan(d).astype(float)
    X['d_cday_mis'] = np.isnan(cday).astype(float)
    ot = _num(f, 'obs_tmpf').values
    X['d_obs'] = np.nan_to_num(ot - base)
    X['dew'] = np.nan_to_num(_num(f, 'obs_dwpf').values - ot)
    X['wind'] = np.nan_to_num(_num(f, 'obs_sknt').values, nan=8.0)
    X['sky'] = np.nan_to_num(_num(f, 'obs_sky').values, nan=2.0)
    X['ch3'] = np.clip(np.nan_to_num(_num(f, 'obs_tmpf_3h_change').values), -20, 20)
    last = np.where(hi, _num(f, 'last_cli_high'), _num(f, 'last_cli_low'))
    X['d_last'] = np.clip(np.nan_to_num(last - base), -30, 30)
    omsm = _num(f, 'obs_max_since_midnight').values
    X['d_omsm'] = np.where(hi, np.clip(np.nan_to_num(omsm - base, nan=-10), -10, 20), 0.0)
    X['omsm_pos'] = np.maximum(X['d_omsm'].values, 0)
    doy = _num(f, 'doy').fillna(pd.to_datetime(f['date']).dt.dayofyear).values
    X['s1'] = np.sin(2 * np.pi * doy / 365.25)
    X['c1'] = np.cos(2 * np.pi * doy / 365.25)
    sd = _num(f, 'mos_nbs_sd').values
    allfc = np.column_stack([_num(f, c).values for c in FC + ['mos_nbs', 'mos_gfs', 'mos_nam']] + [cday])
    with np.errstate(all='ignore'):
        spread = np.nanstd(allfc, axis=1)
    Z = pd.DataFrame({'lsd': np.log(np.clip(np.nan_to_num(sd, nan=2.5), 0.7, 15)),
                      'lspr': np.log(np.clip(np.nan_to_num(spread, nan=2.0), 0.5, 15)),
                      's1': X['s1'], 'c1': X['c1']}, index=f.index)
    floor = np.where(hi, omsm, np.nan)
    return f, X, Z, base, floor


def _t_int_ll(params, Z, r, keys, nkeys):
    a = params[:nkeys][keys]
    ls = a + Z @ params[nkeys:]
    s = np.exp(ls)
    p = stats.t.cdf((r + 0.5) / s, DF) - stats.t.cdf((r - 0.5) / s, DF)
    return -np.sum(np.log(np.clip(p, 1e-12, None)))


class Model:
    def fit(self, f):
        f = f[pd.to_numeric(f['y'], errors='coerce').notna()]
        f, X, Z, base, _ = prep(f)
        y = f['y'].astype(float).values - base
        self.cols = X.columns
        self.st = {}
        self.kind = {}
        oof = np.zeros(len(f))
        for kind in ['high', 'low']:
            m = (f['kind'] == kind).values
            if m.sum() < 30:
                continue
            Xk = pd.get_dummies(f.loc[m, 'station']).astype(float)
            self.kind[kind] = (Ridge(alpha=ALPHA).fit(np.hstack([X[m].values, Xk.values]), y[m]), list(Xk.columns))
        for s, g in f.groupby('station'):
            idx = g.index.values
            self.st[s] = Ridge(alpha=ALPHA).fit(X.loc[idx].values, y[idx])
            # out-of-fold residuals by time blocks for the scale model
            blocks = np.array_split(np.argsort(pd.to_datetime(g['date']).values), 5)
            for b in blocks:
                tr = np.setdiff1d(np.arange(len(idx)), b)
                mdl = Ridge(alpha=ALPHA).fit(X.loc[idx[tr]].values, y[idx[tr]])
                oof[idx[b]] = y[idx[b]] - mdl.predict(X.loc[idx[b]].values)
        self.stations = sorted(self.st)
        keys = f['station'].map({s: i for i, s in enumerate(self.stations)}).values
        n = len(self.stations)
        x0 = np.r_[np.full(n, np.log(2.2)), np.zeros(Z.shape[1])]
        res = optimize.minimize(_t_int_ll, x0, args=(Z.values, oof, keys, n), method='L-BFGS-B')
        self.sp = res.x
        self.sig_by_st = dict(zip(self.stations, res.x[:n]))
        self.sig_kind = {k: np.mean([res.x[i] for i, s in enumerate(self.stations)
                                     if (f.loc[f.station == s, 'kind'] == k).any()]) for k in ['high', 'low']}
        return self

    def dist(self, feats):
        f, X, Z, base, floor = prep(feats)
        mu = np.zeros(len(f))
        lsig = np.zeros(len(f))
        for i in range(len(f)):
            s, k = f.at[i, 'station'], f.at[i, 'kind']
            x = X.iloc[[i]].values
            if s in self.st:
                mu[i] = self.st[s].predict(x)[0]
                a = self.sig_by_st[s]
                if k in self.kind and s in self.kind[k][1]:
                    mdl, sts = self.kind[k]
                    oh = np.array([[1.0 if t == s else 0.0 for t in sts]])
                    mu[i] = 0.5 * mu[i] + 0.5 * mdl.predict(np.hstack([x, oh]))[0]
            elif k in self.kind:
                mdl, sts = self.kind[k]
                mu[i] = mdl.predict(np.hstack([x, np.full((1, len(sts)), 1.0 / len(sts))]))[0]
                a = self.sig_kind.get(k, np.log(2.5)) + 0.1
            else:
                a = np.log(3.0)
            lsig[i] = a + Z.iloc[i].values @ self.sp[len(self.stations):]
        mu = mu + base
        sig = np.exp(lsig) * SIG_INFL
        P = stats.t.cdf((KGRID[None, :] + 0.5 - mu[:, None]) / sig[:, None], DF) - \
            stats.t.cdf((KGRID[None, :] - 0.5 - mu[:, None]) / sig[:, None], DF)
        fl = floor[:, None]
        below = np.where(np.isnan(fl), False, KGRID[None, :] < fl)
        P = np.where(below, P * LEAK, P)
        P = P / P.sum(1, keepdims=True)
        out = pd.DataFrame(P, columns=KGRID)
        out['station'] = f['station'].values
        out['date'] = f['date'].astype(str).values
        out['mu'] = mu
        out['sig'] = sig
        return out

    def predict(self, feats, buckets, w_mkt=None):
        w = W_MKT if w_mkt is None else w_mkt
        b = buckets.reset_index(drop=True)
        p = np.full(len(b), np.nan)
        try:
            feats = feats.copy()
            feats['date'] = feats['date'].astype(str)
            D = self.dist(feats)
            cdf = np.cumsum(D[KGRID].values, axis=1)
            key = {(s, d): i for i, (s, d) in enumerate(zip(D.station, D.date))}
            lo = pd.to_numeric(b['lo'], errors='coerce').values
            hi = pd.to_numeric(b['hi'], errors='coerce').values
            for j in range(len(b)):
                i = key.get((b.at[j, 'station'], str(b.at[j, 'date'])))
                if i is None:
                    continue
                l = -1e9 if np.isnan(lo[j]) else lo[j]
                h = 1e9 if np.isnan(hi[j]) else hi[j]
                c = cdf[i]
                ch = c[np.searchsorted(KGRID, h, side='right') - 1] if h >= KGRID[0] else 0.0
                cl = c[np.searchsorted(KGRID, l, side='left') - 1] if l > KGRID[0] else 0.0
                p[j] = max(ch - cl, 0.0)
        except Exception:
            pass
        # fallback for rows without features: market mid or uniform over event
        n_ev = b.groupby('event_ticker')['ticker'].transform('size').values if 'event_ticker' in b else np.full(len(b), 6)
        bid = pd.to_numeric(b.get('bid'), errors='coerce').values if 'bid' in b else np.full(len(b), np.nan)
        ask = pd.to_numeric(b.get('ask'), errors='coerce').values if 'ask' in b else np.full(len(b), np.nan)
        mid = (bid + ask) / 2
        p = np.clip(p, 0.003, 0.997)
        if not isinstance(w, dict):
            w = {'high': w, 'low': w}
        kd = b['kind'].astype(str).values if 'kind' in b else np.full(len(b), 'high')
        w = np.array([w.get(k, 0.75) for k in kd])
        if (w > 0).any():
            ok = ~np.isnan(mid) & ~np.isnan(p)
            lm = np.log(np.clip(mid, .01, .99) / (1 - np.clip(mid, .01, .99)))
            lp = np.log(p / (1 - p))
            p = np.where(ok, 1 / (1 + np.exp(-((1 - w) * lp + w * lm))), p)
        miss = np.isnan(p)
        p[miss] = np.where(np.isnan(mid[miss]), 1.0 / np.maximum(n_ev[miss], 1), mid[miss])
        p = np.clip(np.nan_to_num(p, nan=0.15), 0.01, 0.99)
        return pd.Series(p, index=b['ticker'].values)


def build(train_dir: str):
    f = pd.read_csv(os.path.join(train_dir, 'features.csv'))
    m = Model().fit(f)

    def predict(features: pd.DataFrame, buckets: pd.DataFrame) -> pd.Series:
        return m.predict(features, buckets)
    return predict
