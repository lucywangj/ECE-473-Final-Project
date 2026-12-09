"""Kalshi daily high/low temperature forecaster.

Mean: ridge regression per kind (high/low), pooled over stations with station
intercept dummies, on NWS MOS / NBS / NWP forecasts and the latest observation.
Spread: a second ridge on log|residual| (out-of-fold) gives a per-row scale.
Shape: kernel-smoothed empirical distribution of standardized residuals.
Highs: the integer CLI value is (softly) truncated below by the max already
observed since midnight. Bucket P = mass of the integer distribution in [lo, hi].
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import norm

FC = ['fc_ecmwf_ifs025', 'fc_gfs_seamless', 'fc_icon_seamless', 'fc_gem_seamless', 'fc_ncep_nbm_conus']
MOS = ['mos_nbs', 'mos_gfs', 'mos_nam']
KNOWN_SERIES = {}
GRID = np.arange(-60, 141)  # integer temperatures


def _base_frame(f):
    f = f.copy()
    f['cday'] = np.where(f['kind'] == 'high', f['nbs_cday_max'], f['nbs_cday_min'])
    for c in FC + MOS + ['cday', 'mos_nbs_sd', 'obs_tmpf', 'obs_dwpf', 'obs_sknt', 'obs_sky',
                         'obs_tmpf_3h_change', 'obs_max_since_midnight', 'doy', 'last_cli_high', 'last_cli_low']:
        if c not in f:
            f[c] = np.nan
        f[c] = pd.to_numeric(f[c], errors='coerce')
    # anchor = best available station guidance
    anc = f['cday'].copy()
    for c in ['mos_nbs', 'mos_gfs', 'mos_nam', 'fc_icon_seamless', 'fc_ecmwf_ifs025', 'fc_gfs_seamless']:
        anc = anc.fillna(f[c])
    anc = anc.fillna(f['obs_tmpf']).fillna(60.0)
    f['anc'] = anc
    return f


class Model:
    def __init__(self, lam=3.0, bw=0.25):
        self.lam = lam
        self.bw = bw

    # --- design matrix: deviations from anchor so missing -> 0 is neutral
    def _X(self, f, kind, stations):
        f = f.reset_index(drop=True)
        cols = {}
        a = f['anc']
        for c in MOS + FC:
            d = f[c] - a
            cols['d_' + c] = d.fillna(0.0)
            cols['m_' + c] = d.isna().astype(float)
        cols['d_mosnbs_cday'] = (f['mos_nbs'] - f['cday']).fillna(0.0)
        cols['nbs_sd'] = f['mos_nbs_sd'].fillna(2.0)
        th = 2 * np.pi * f['doy'].fillna(180) / 365.25
        cols['s1'], cols['c1'] = np.sin(th), np.cos(th)
        cols['s2'], cols['c2'] = np.sin(2 * th), np.cos(2 * th)
        ob = (f['obs_tmpf'] - a).clip(-40, 40)
        cols['d_obs'] = ob.fillna(0.0)
        cols['d_dew'] = (f['obs_dwpf'] - f['obs_tmpf']).clip(-50, 0).fillna(-10.0)
        cols['sky'] = f['obs_sky'].fillna(2.0)
        cols['wind'] = f['obs_sknt'].fillna(8.0).clip(0, 40)
        cols['chg3'] = f['obs_tmpf_3h_change'].fillna(0.0).clip(-20, 20)
        if kind == 'high':
            om = (f['obs_max_since_midnight'] - a).clip(-30, 30)
            cols['d_omax'] = om.fillna(-10.0)
            cols['d_omax_pos'] = om.clip(lower=0).fillna(0.0)
            cols['d_lastcli'] = (f['last_cli_high'] - a).clip(-40, 40).fillna(0.0)
        else:
            cols['d_lastcli'] = (f['last_cli_low'] - a).clip(-40, 40).fillna(0.0)
        for s in stations:
            cols['st_' + s] = (f['station'] == s).astype(float)
        return pd.DataFrame(cols)

    def _ridge(self, X, y, lam):
        mu, sd = X.mean(0), X.std(0).replace(0, 1)
        Z = ((X - mu) / sd).values
        A = np.c_[np.ones(len(Z)), Z]
        P = lam * np.eye(A.shape[1]); P[0, 0] = 0
        w = np.linalg.solve(A.T @ A + P, A.T @ y)
        return (mu, sd, w)

    @staticmethod
    def _rp(m, X):
        mu, sd, w = m
        Z = ((X - mu) / sd).values
        return w[0] + Z @ w[1:]

    def fit(self, f):
        f = _base_frame(f[f['y'].notna()])
        self.parts = {}
        for kind, g in f.groupby('kind'):
            g = g.reset_index(drop=True)
            stations = sorted(g['station'].unique())
            X = self._X(g, kind, stations)
            y = (g['y'] - g['anc']).values
            # out-of-fold residuals (5 time-blocked folds) for the spread model
            fold = (np.argsort(np.argsort(pd.to_datetime(g['date']).values)) * 5 // len(g))
            oof = np.zeros(len(g))
            st = g['station'].values
            for k in range(5):
                tr = fold != k
                m = self._fit_mean(X[tr], y[tr], st[tr])
                oof[~tr] = self._pred_mean(m, X[~tr], st[~tr])
            r = y - oof
            mean_m = self._fit_mean(X, y, st)
            # spread model on log |r|
            S = self._S(g, X, stations)
            ls = np.log(np.abs(r) + 0.3)
            sm = self._ridge(S, ls, 10.0)
            sig = np.exp(self._rp(sm, S))
            # rescale so that std of z = 1
            z = r / sig
            c = np.std(z)
            z = z / c
            ut = np.linspace(-20, 20, 4001)
            Ft = np.zeros_like(ut)
            for ch in np.array_split(np.sort(z), 20):
                Ft += norm.cdf((ut[:, None] - ch[None, :]) / self.bw).sum(1)
            Ft /= len(z)
            self.parts[kind] = dict(stations=stations, mean=mean_m, spread=sm, c=c,
                                    cdf_tab=(ut, Ft))
        return self

    def _fit_mean(self, X, y, st):
        m = {'_pool': self._ridge(X, y, self.lam)}
        for s in np.unique(st):
            i = st == s
            if i.sum() >= 150:
                m[s] = self._ridge(X[i], y[i], 10.0)
        return m

    def _pred_mean(self, m, X, st):
        p = self._rp(m['_pool'], X)
        out = p.copy()
        for s in np.unique(st):
            if s in m:
                i = st == s
                out[i] = 0.5 * p[i] + 0.5 * self._rp(m[s], X[i])
        return out

    def _S(self, g, X, stations):
        a = g['anc']
        fcs = g[FC + MOS + ['cday']]
        cols = {
            'lspread': np.log(fcs.std(axis=1).fillna(2.0) + 0.5),
            'lnbs_sd': np.log(g['mos_nbs_sd'].fillna(2.0) + 0.5),
            's1': X['s1'], 'c1': X['c1'], 's2': X['s2'], 'c2': X['c2'],
            'absobs': X['d_obs'].abs().clip(0, 30),
            'wind': X['wind'],
        }
        if 'd_omax' in X:
            cols['omax_close'] = (X['d_omax']).clip(-10, 5)
        for s in stations:
            cols['st_' + s] = X['st_' + s]
        return pd.DataFrame(cols)

    def dist(self, f):
        """Return (frame, probs over GRID) for each row of f."""
        f = _base_frame(f).reset_index(drop=True)
        P = np.zeros((len(f), len(GRID)))
        for kind in ['high', 'low']:
            idx = np.where(f['kind'].values == kind)[0]
            if len(idx) == 0:
                continue
            p = self.parts.get(kind) or next(iter(self.parts.values()))
            g = f.iloc[idx].reset_index(drop=True)
            X = self._X(g, kind, p['stations'])
            mu = g['anc'].values + self._pred_mean(p['mean'], X, g['station'].values)
            sig = np.exp(self._rp(p['spread'], self._S(g, X, p['stations']))) * p['c']
            sig = np.clip(sig * getattr(self, 'ks', 1.0), 0.8, 12.0)
            # CDF at half-integers via kernel smoothed empirical z distribution (tabulated)
            ut, Ft = p['cdf_tab']
            edges = np.r_[GRID - 0.5, GRID[-1] + 0.5]
            U = (edges[None, :] - mu[:, None]) / sig[:, None]
            CDF = np.interp(U.ravel(), ut, Ft).reshape(U.shape)
            PR = np.diff(CDF, axis=1)
            for j, i in enumerate(idx):
                pr = PR[j].copy()
                if kind == 'high':
                    om = g['obs_max_since_midnight'].iloc[j]
                    if np.isfinite(om):
                        below = GRID < round(om)
                        mass = pr[below].sum()
                        pr[below] *= 0.03  # small chance of obs/CLI mismatch
                        pr[~below] += pr[~below] / max(pr[~below].sum(), 1e-12) * mass * 0.97
                pr = np.maximum(pr, 1e-6)
                P[i] = pr / pr.sum()
        return f, P


def bucket_probs(P, rowmap, buckets):
    out = np.full(len(buckets), np.nan)
    lo = pd.to_numeric(buckets['lo'], errors='coerce').values
    hi = pd.to_numeric(buckets['hi'], errors='coerce').values
    for k, (key) in enumerate(zip(buckets['station'].values, buckets['kind'].values, buckets['date'].astype(str).values)):
        i = rowmap.get(key)
        if i is None:
            continue
        l = -np.inf if not np.isfinite(lo[k]) else lo[k]
        h = np.inf if not np.isfinite(hi[k]) else hi[k]
        if np.isnan(lo[k]) and np.isnan(hi[k]):
            continue
        m = (GRID >= l) & (GRID <= h)
        out[k] = P[i][m].sum()
    return out


W_MODEL = 0.4  # weight on model vs market mid when a live two-sided quote exists


def build(train_dir: str, cutoff=None):
    f = pd.read_csv(os.path.join(train_dir, 'features.csv'))
    if cutoff is not None:
        f = f[f['date'].astype(str) <= cutoff]
    model = Model()
    model.ks = 0.95
    model.fit(f)

    def predict(features: pd.DataFrame, buckets: pd.DataFrame) -> pd.Series:
        b = buckets.reset_index(drop=True)
        try:
            feats = features.copy()
            feats['date'] = feats['date'].astype(str)
            feats = feats.drop_duplicates(['station', 'kind', 'date'], keep='last')
            ff, P = model.dist(feats)
            rowmap = {k: i for i, k in enumerate(zip(ff['station'], ff['kind'], ff['date'].astype(str)))}
            p = bucket_probs(P, rowmap, b)
        except Exception:
            p = np.full(len(b), np.nan)
        p = pd.Series(p)
        # blend with market mid where a usable two-sided quote exists
        try:
            bid = pd.to_numeric(b['bid'], errors='coerce')
            ask = pd.to_numeric(b['ask'], errors='coerce')
            ok = bid.notna() & ask.notna() & (ask >= bid) & ((ask - bid) <= 0.3) & p.notna()
            mid = ((bid + ask) / 2).clip(0, 1)
            p[ok] = W_MODEL * p[ok] + (1 - W_MODEL) * mid[ok]
        except Exception:
            pass
        # fallback: uniform over event's buckets, else mid, else 0.5
        if p.isna().any():
            n_ev = b.groupby('event_ticker')['ticker'].transform('size') if 'event_ticker' in b else pd.Series(6, index=b.index)
            mid = (pd.to_numeric(b.get('bid'), errors='coerce') + pd.to_numeric(b.get('ask'), errors='coerce')) / 2
            fb = mid.where(mid.notna(), 1.0 / n_ev).fillna(0.5)
            p = p.fillna(fb)
        p = p.clip(0.005, 0.995).fillna(0.5)
        return pd.Series(p.values, index=b['ticker'].values, name='p')

    predict.model = model
    return predict
