"""Kalshi daily temperature forecaster.

Approach: predict residual r = y - base (base = NBS MOS station max/min) with a
gradient-boosted mean model (separately for highs and lows), plus a heteroscedastic
scale model fitted on out-of-fold absolute residuals. The predictive distribution for
the integer CLI value is the empirical distribution of standardized OOF residuals
(smoothed by mixing with a Student-t), discretized on integers, optionally truncated
by the observed max-since-midnight (highs), then integrated over each bucket.
"""
import os
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '4')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

FC = ['fc_ecmwf_ifs025', 'fc_gfs_seamless', 'fc_icon_seamless', 'fc_gem_seamless',
      'fc_ncep_nbm_conus']
STATIONS = ['AUS', 'BOS', 'HOU', 'LAS', 'LAX', 'MDW', 'MSY', 'SDF']
GRID = np.arange(-60, 151)  # integer temperatures supported (°F)


def _num(df, c):
    return pd.to_numeric(df[c], errors='coerce') if c in df.columns else pd.Series(np.nan, index=df.index)


def _base(df):
    kind = df['kind'].astype(str).values
    nbs = _num(df, 'mos_nbs')
    cday = np.where(kind == 'high', _num(df, 'nbs_cday_max'), _num(df, 'nbs_cday_min'))
    alt = pd.concat([_num(df, 'mos_gfs'), _num(df, 'mos_nam'), pd.Series(cday, index=df.index)]
                    + [_num(df, c) for c in FC], axis=1).median(axis=1)
    b = nbs.fillna(alt)
    lastc = np.where(kind == 'high', _num(df, 'last_cli_high'), _num(df, 'last_cli_low'))
    b = b.fillna(pd.Series(lastc, index=df.index)).fillna(_num(df, 'obs_tmpf')).fillna(60.0)
    return b.values.astype(float)


def _features(df):
    df = df.reset_index(drop=True)
    kind = df['kind'].astype(str).values
    hi = kind == 'high'
    base = _base(df)
    X = pd.DataFrame(index=df.index)
    for c in ['mos_gfs', 'mos_nam']:
        X['d_' + c] = _num(df, c) - base
    X['d_cday'] = np.where(hi, _num(df, 'nbs_cday_max'), _num(df, 'nbs_cday_min')) - base
    X['d_cday_other'] = np.where(hi, _num(df, 'nbs_cday_min'), _num(df, 'nbs_cday_max')) - base
    for c in FC:
        X['d_' + c] = _num(df, c) - base
    fcd = X[['d_' + c for c in FC]]
    X['fc_mean'] = fcd.mean(axis=1)
    X['fc_sd'] = fcd.std(axis=1)
    X['mos_spread'] = X[['d_mos_gfs', 'd_mos_nam']].abs().max(axis=1)
    X['nbs_sd'] = _num(df, 'mos_nbs_sd')
    X['nbs_age'] = _num(df, 'mos_nbs_age_h')
    X['base'] = base
    X['d_obs'] = _num(df, 'obs_tmpf') - base
    X['dew_dep'] = _num(df, 'obs_tmpf') - _num(df, 'obs_dwpf')
    X['sknt'] = _num(df, 'obs_sknt')
    X['sky'] = _num(df, 'obs_sky')
    X['chg3'] = _num(df, 'obs_tmpf_3h_change')
    X['d_maxsm'] = _num(df, 'obs_max_since_midnight') - base
    X['d_lastcli'] = np.where(hi, _num(df, 'last_cli_high'), _num(df, 'last_cli_low')) - base
    doy = _num(df, 'doy').fillna(pd.to_datetime(df['date'], errors='coerce').dt.dayofyear).fillna(180)
    X['sdoy'] = np.sin(2 * np.pi * doy / 365.25)
    X['cdoy'] = np.cos(2 * np.pi * doy / 365.25)
    st = df['station'].astype(str).values
    for s in STATIONS:
        X['st_' + s] = (st == s).astype(float)
    return X, base


def _scale_feats(X):
    Z = pd.DataFrame(index=X.index)
    Z['nbs_sd'] = X['nbs_sd'].fillna(X['nbs_sd'].median() if X['nbs_sd'].notna().any() else 2.5).clip(0, 10)
    Z['fc_sd'] = X['fc_sd'].fillna(2.0).clip(0, 15)
    Z['mos_spread'] = X['mos_spread'].fillna(2.0).clip(0, 15)
    Z['abs_cday'] = X['d_cday'].abs().fillna(1.0).clip(0, 20)
    Z['sdoy'] = X['sdoy']
    Z['cdoy'] = X['cdoy']
    for c in X.columns:
        if c.startswith('st_'):
            Z[c] = X[c]
    return Z.values


class KindModel:
    def __init__(self, seed=0, w_t=0.15):
        self.seed = seed
        self.w_t = w_t

    def _hgb(self):
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.04, max_leaf_nodes=15,
                                             min_samples_leaf=40, l2_regularization=1.0,
                                             loss='squared_error', random_state=self.seed)

    def fit(self, df):
        df = df[pd.to_numeric(df['y'], errors='coerce').notna()].reset_index(drop=True)
        X, base = _features(df)
        r = df['y'].values.astype(float) - base
        # out-of-fold residuals via 5 contiguous time blocks
        order = np.argsort(pd.to_datetime(df['date']).values, kind='stable')
        folds = np.array_split(order, 5)
        oof = np.zeros(len(r))
        for idx in folds:
            tr = np.setdiff1d(np.arange(len(r)), idx)
            m = self._hgb().fit(X.iloc[tr], r[tr])
            oof[idx] = m.predict(X.iloc[idx])
        self.mean = self._hgb().fit(X, r)
        res = r - oof
        Z = _scale_feats(X)
        self.scale = Ridge(alpha=1.0).fit(Z, np.log(np.abs(res) + 0.5))
        s = self._sigma(X)
        z = res / s
        self.z = np.sort(z)
        self.t_df = 5.0
        self.zsd = float(np.std(z))
        self.zgrid = np.linspace(-12, 12, 2401)
        bw = 0.2
        self.Fgrid = np.array([stats.norm.cdf((g - self.z) / bw).mean() for g in self.zgrid])
        return self

    def _sigma(self, X):
        ls = self.scale.predict(_scale_feats(X))
        # E[log(|e|+.5)] -> rough sigma; calibrated by standardizing anyway
        return np.clip(np.exp(ls), 0.8, 12.0)

    def pmf(self, df):
        X, base = _features(df)
        mu = base + self.mean.predict(X)
        s = self._sigma(X)
        edges = GRID[None, :] + 0.5
        # empirical CDF of standardized residuals (kernel-smoothed) mixed with Student-t
        zz = (edges - mu[:, None]) / s[:, None]
        F_emp = np.interp(zz, self.zgrid, self.Fgrid)
        F_t = stats.t.cdf(zz / (self.zsd * np.sqrt((self.t_df - 2) / self.t_df)), self.t_df)
        F = (1 - self.w_t) * F_emp + self.w_t * F_t
        P = np.diff(np.concatenate([np.zeros((len(mu), 1)), F], axis=1), axis=1)
        P[:, -1] += 1 - F[:, -1]
        P = np.clip(P, 0, None)
        # truncation by observed max since midnight (highs): y >= max_sm (rarely max_sm-1)
        msm = X['d_maxsm'].values + base
        for i in np.where(np.isfinite(msm))[0]:
            m = int(np.round(msm[i]))
            P[i, GRID < m - 1] *= 0.0005
            P[i, GRID == m - 1] *= 0.15
        P = P / P.sum(axis=1, keepdims=True)
        return P, mu, s


def _bucket_probs(P, lo, hi):
    lo = np.where(np.isfinite(lo), lo, -1e9)
    hi = np.where(np.isfinite(hi), hi, 1e9)
    mask = (GRID[None, :] >= lo[:, None] - 1e-9) & (GRID[None, :] <= hi[:, None] + 1e-9)
    return (P * mask).sum(axis=1)


def build(train_dir: str):
    f = pd.read_csv(os.path.join(train_dir, 'features.csv'))
    f = f[f['y'].notna()]
    models = {k: KindModel().fit(g.reset_index(drop=True)) for k, g in f.groupby('kind')}
    return make_predict(models)


def make_predict(models, mid_weight=None, pool='event', renorm=False):
    if mid_weight is None:
        mid_weight = {'high': 0.9, 'low': 0.7}
    if not isinstance(mid_weight, dict):
        mid_weight = {'high': mid_weight, 'low': mid_weight}
    def predict(features: pd.DataFrame, buckets: pd.DataFrame) -> pd.Series:
        out = pd.Series(np.nan, index=buckets['ticker'].values, dtype=float)
        try:
            feats = features.copy()
            feats['date'] = feats['date'].astype(str).str[:10]
            feats = feats.drop_duplicates(['station', 'kind', 'date'], keep='last').reset_index(drop=True)
            bk = buckets.copy()
            bk['date'] = bk['date'].astype(str).str[:10]
            probs = np.full(len(bk), np.nan)
            for kind, fk in feats.groupby('kind'):
                mdl = models.get(kind) or models.get('high' if kind != 'low' else 'low') or next(iter(models.values()))
                fk = fk.reset_index(drop=True)
                P, mu, s = mdl.pmf(fk)
                key = {(a, b): i for i, (a, b) in enumerate(zip(fk['station'].astype(str), fk['date']))}
                sel = np.where(bk['kind'].astype(str).values == kind)[0]
                rows = np.array([key.get((a, b), -1) for a, b in
                                 zip(bk['station'].astype(str).values[sel], bk['date'].values[sel])])
                ok = rows >= 0
                if ok.any():
                    ii = sel[ok]
                    lo = pd.to_numeric(bk['lo'], errors='coerce').values[ii].astype(float)
                    hi = pd.to_numeric(bk['hi'], errors='coerce').values[ii].astype(float)
                    lo = np.where(np.isnan(lo), -np.inf, lo)
                    hi = np.where(np.isnan(hi), np.inf, hi)
                    probs[ii] = _bucket_probs(P[rows[ok]], lo, hi)
            w = np.array([mid_weight.get(k, 0.8) for k in bk['kind'].astype(str).values])
            if w.max() > 0:
                bid = pd.to_numeric(bk['bid'], errors='coerce').values
                ask = pd.to_numeric(bk['ask'], errors='coerce').values
                mid = (bid + ask) / 2
                okm = np.isfinite(mid) & np.isfinite(probs) & (ask - bid <= 0.2)
                pm = np.clip(mid[okm], 0.01, 0.99)
                pp = np.clip(probs[okm], 0.005, 0.995)
                wk = w[okm]
                lg = (1 - wk) * np.log(pp / (1 - pp)) + wk * np.log(pm / (1 - pm))
                logit_p = probs.copy()
                logit_p[okm] = 1 / (1 + np.exp(-lg))
                if pool == 'event':
                    # fully-quoted events: normalized geometric pool over mutually exclusive buckets
                    pmid = np.clip(np.where(np.isfinite(mid), mid, np.nan), 0.01, 0.99)
                    ev = bk['event_ticker'].astype(str).values
                    full = pd.Series(okm).groupby(ev).transform('all').values
                    g = np.where(full, np.clip(probs, 0.002, 1) ** (1 - w) * np.nan_to_num(pmid, nan=1) ** w, np.nan)
                    gs = pd.Series(g).groupby(ev).transform('sum').values
                    logit_p = np.where(full & (gs > 0), g / gs, logit_p)
                probs = logit_p
                if renorm:
                    ev = bk['event_ticker'].astype(str).values
                    tot = pd.Series(probs).groupby(ev).transform('sum').values
                    nb = pd.Series(probs).groupby(ev).transform('count').values
                    probs = np.where(np.isfinite(tot) & (tot > 0) & (nb >= 3), probs / tot, probs)
            # fallback: uniform over the event's buckets
            if np.isnan(probs).any():
                cnt = bk.groupby('event_ticker')['ticker'].transform('count').values
                probs = np.where(np.isnan(probs), 1.0 / np.maximum(cnt, 1), probs)
            out[:] = np.clip(probs, 0.003, 0.997)
        except Exception:
            out[:] = out.fillna(1.0 / 6).values
        return out.fillna(1.0 / 6)
    return predict
