"""Kalshi daily high/low temperature forecaster.

Mean: residual-to-NBS-MOS model (ridge + gradient boosting blend), pooled per kind with
station indicators. Spread: heteroscedastic sigma model fit on out-of-fold absolute residuals.
Distribution: smoothed empirical out-of-fold standardized-residual CDF, discretized to
integers, truncated below at obs_max_since_midnight-1 for highs, integrated over buckets.
"""
import os
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '4')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

FC = ['fc_ecmwf_ifs025', 'fc_gfs_seamless', 'fc_icon_seamless', 'fc_gem_seamless', 'fc_ncep_nbm_conus']
STATIONS = ['EWR', 'SAN', 'SDF', 'TTN']
GRID = np.arange(-60, 141)  # integer support (degF)
CFG = dict(hl=365.0, w_lin=0.3, bw=0.3, sig_floor=0.8, sig_mult=1.0)


def _num(d, c):
    if c in d:
        return pd.to_numeric(d[c], errors='coerce').astype(float)
    return pd.Series(np.nan, index=d.index)


def _feats(d, kind):
    base = _num(d, 'mos_nbs')
    if base.isna().any():  # fallback chain for the anchor
        alt = pd.concat([_num(d, c) for c in ['mos_gfs', 'mos_nam'] + FC], axis=1).mean(axis=1)
        cli = _num(d, 'last_cli_high' if kind == 'high' else 'last_cli_low')
        base = base.fillna(alt).fillna(cli).fillna(60.0)
    X = pd.DataFrame(index=d.index)
    X['nbs_sd'] = _num(d, 'mos_nbs_sd')
    for c in ['mos_gfs', 'mos_nam']:
        X[c] = _num(d, c) - base
    X['cday'] = _num(d, 'nbs_cday_max' if kind == 'high' else 'nbs_cday_min') - base
    X['cday_o'] = _num(d, 'nbs_cday_min' if kind == 'high' else 'nbs_cday_max') - base
    fc = pd.concat([_num(d, c) for c in FC], axis=1)
    fc.columns = FC
    for c in FC:
        X[c] = fc[c] - base
    X['fc_mean'] = fc.mean(axis=1) - base
    X['fc_spread'] = fc.std(axis=1)
    X['obs_t'] = _num(d, 'obs_tmpf') - base
    X['obs_td'] = _num(d, 'obs_tmpf') - _num(d, 'obs_dwpf')
    X['obs_sknt'] = _num(d, 'obs_sknt')
    X['obs_sky'] = _num(d, 'obs_sky')
    X['obs_chg'] = _num(d, 'obs_tmpf_3h_change')
    X['cli_h'] = _num(d, 'last_cli_high') - base
    X['cli_l'] = _num(d, 'last_cli_low') - base
    if kind == 'high':
        X['omax'] = _num(d, 'obs_max_since_midnight') - base
    doy = _num(d, 'doy').fillna(180)
    X['sin'] = np.sin(2 * np.pi * doy / 365.25)
    X['cos'] = np.cos(2 * np.pi * doy / 365.25)
    X['base'] = base
    for s in STATIONS:
        X['st_' + s] = (d['station'].astype(str) == s).astype(float)
    return X, base.values


class _Lin:
    """Ridge with median imputation + missing indicators."""
    def fit(self, X, y, w=None):
        self.med = X.median()
        self.miss = [c for c in X.columns if X[c].isna().any()]
        Z = self._z(X)
        self.mu, self.sd = Z.mean(), Z.std().replace(0, 1).fillna(1)
        self.m = Ridge(alpha=10.0).fit((Z - self.mu) / self.sd, y, sample_weight=w)
        return self

    def _z(self, X):
        Z = X.fillna(self.med).fillna(0)
        for c in self.miss:
            Z['na_' + c] = X[c].isna().astype(float)
        return Z

    def predict(self, X):
        return self.m.predict((self._z(X) - self.mu) / self.sd)


def _gbr(loss='squared_error', it=200):
    return HistGradientBoostingRegressor(loss=loss, max_iter=it, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=0)


class _Mean:
    def fit(self, X, r, w=None):
        self.lin = _Lin().fit(X, r, w)
        self.gb = _gbr().fit(X, r, sample_weight=w)
        return self

    def predict(self, X):
        w = CFG['w_lin']
        return w * self.lin.predict(X) + (1 - w) * self.gb.predict(X)


def _sigX(X, mu):
    S = X.copy()
    S['abs_mu'] = np.abs(mu)
    return S


class KindModel:
    def fit(self, df, kind, n_folds=5):
        self.kind = kind
        df = df[pd.to_numeric(df['y'], errors='coerce').notna()].reset_index(drop=True)
        X, base = _feats(df, kind)
        r = df['y'].astype(float).values - base
        dt = pd.to_datetime(df['date'])
        order = np.argsort(dt.values, kind='stable')
        age = (dt.max() - dt).dt.days.values
        w = 0.5 ** (age / CFG['hl']) if CFG['hl'] > 0 else None
        folds = np.array_split(order, n_folds)
        allidx = np.arange(len(df))
        oof = np.zeros(len(df))
        for idx in folds:
            tr = np.setdiff1d(allidx, idx)
            oof[idx] = _Mean().fit(X.iloc[tr], r[tr], None if w is None else w[tr]).predict(X.iloc[idx])
        a = np.abs(r - oof)
        S = _sigX(X, oof)
        sig_oof = np.zeros(len(df))
        for idx in folds:
            tr = np.setdiff1d(allidx, idx)
            sig_oof[idx] = _gbr('absolute_error', 120).fit(S.iloc[tr], a[tr]).predict(S.iloc[idx])
        sig_oof = np.maximum(sig_oof, CFG['sig_floor'])
        self.z = np.sort((r - oof) / sig_oof)
        self.zg = np.linspace(-15, 15, 3001)
        self.Fz = norm.cdf((self.zg[:, None] - self.z[None, :]) / CFG['bw']).mean(axis=1)
        self.mean = _Mean().fit(X, r, w)
        self.sig = _gbr('absolute_error', 120).fit(S, a)
        return self

    def pmf(self, df):
        X, base = _feats(df, self.kind)
        mu = self.mean.predict(X)
        sig = np.maximum(self.sig.predict(_sigX(X, mu)), CFG['sig_floor']) * CFG['sig_mult']
        center = base + mu
        zz = ((GRID[None, :] + 0.5) - center[:, None]) / sig[:, None]
        F = np.interp(zz, self.zg, self.Fz, left=0.0, right=1.0)
        P = np.diff(np.concatenate([np.zeros((len(F), 1)), F], axis=1), axis=1)
        P[:, -1] += 1 - F[:, -1]
        if self.kind == 'high':
            om = _num(df, 'obs_max_since_midnight').values
            for i in np.where(~np.isnan(om))[0]:
                P[i, GRID < om[i] - 1] *= 0.002
        P = np.maximum(P, 1e-9)
        return P / P.sum(axis=1, keepdims=True)


def _bucket_probs(P_by_key, b):
    out = np.full(len(b), np.nan)
    for i, row in enumerate(b.itertuples(index=False)):
        P = P_by_key.get((str(row.station), str(row.kind), str(row.date)))
        if P is None:
            continue
        lo = -np.inf if pd.isna(row.lo) else float(row.lo)
        hi = np.inf if pd.isna(row.hi) else float(row.hi)
        out[i] = float(P[(GRID >= lo) & (GRID <= hi)].sum())
    out = pd.Series(out, index=b['ticker'].values)
    # events with no forecast row: spread mass evenly over the event's buckets
    if out.isna().any():
        n = b.groupby('event_ticker')['ticker'].transform('size').values
        out = out.fillna(pd.Series(1.0 / np.maximum(n, 1), index=b['ticker'].values))
    return out.clip(0.005, 0.995)


def make_predict(models):
    def predict(features: pd.DataFrame, buckets: pd.DataFrame) -> pd.Series:
        P_by_key = {}
        try:
            f = features.copy()
            f['date'] = f['date'].astype(str)
            for k, m in models.items():
                g = f[f['kind'].astype(str) == k].reset_index(drop=True)
                if len(g) == 0:
                    continue
                try:
                    P = m.pmf(g)
                except Exception:
                    continue
                for i, row in enumerate(g.itertuples(index=False)):
                    P_by_key[(str(row.station), k, row.date)] = P[i]
        except Exception:
            pass
        b = buckets.copy()
        b['date'] = b['date'].astype(str)
        try:
            out = _bucket_probs(P_by_key, b)
        except Exception:
            out = pd.Series(0.2, index=b['ticker'].values)
        out = out.fillna(0.2)
        out.index.name = 'ticker'
        return out
    return predict


def fit_models(tr):
    return {k: KindModel().fit(tr[tr['kind'] == k], k) for k in ['high', 'low']}


def build(train_dir: str):
    tr = pd.read_csv(os.path.join(train_dir, 'features.csv'))
    return make_predict(fit_models(tr))
