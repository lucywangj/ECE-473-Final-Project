"""Kalshi daily high/low temperature forecaster.

Approach: per (station, kind) ridge regression of the CLI value on NWS MOS / NWP / obs
features (target = y - mos_nbs), plus a pooled gradient-boosted correction; heteroskedastic
scale model; Student-t predictive distribution over the integer CLI value (with a hard floor
for highs from obs_max_since_midnight), integrated over each bucket.
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

FC = ['fc_ecmwf_ifs025', 'fc_gfs_seamless', 'fc_icon_seamless', 'fc_gem_seamless',
      'fc_ncep_nbm_conus']
MOS = ['mos_gfs', 'mos_nam']
NUM_COLS = FC + MOS + ['mos_nbs', 'mos_nbs_sd', 'nbs_cday_max', 'nbs_cday_min', 'obs_tmpf',
                       'obs_dwpf', 'obs_sknt', 'obs_sky', 'obs_tmpf_3h_change',
                       'obs_max_since_midnight', 'last_cli_high', 'last_cli_low', 'doy',
                       'mos_nbs_age_h', 'mos_gfs_age_h', 'mos_nam_age_h', 'obs_age_min']
USE_HGB = True
P_MIN = 1e-4
GRID = np.arange(-80, 161)
SCALE_INFL = 1.0
FLOOR_LEAK = 0.002
N_OOF = 5
RIDGE_A = 50.0
HGB_W = 0.5


def _design(f: pd.DataFrame):
    """Return base (mos_nbs-like anchor), feature matrix X (DataFrame), spread."""
    f = f.copy()
    for c in NUM_COLS:
        if c not in f.columns:
            f[c] = np.nan
        f[c] = pd.to_numeric(f[c], errors='coerce')
    hi = (f['kind'].astype(str) == 'high').values
    cday = np.where(hi, f['nbs_cday_max'], f['nbs_cday_min'])
    lastcli = np.where(hi, f['last_cli_high'], f['last_cli_low'])
    # anchor: mos_nbs, fallback to other guidance
    others = f[FC + MOS].values.astype(float)
    base = f['mos_nbs'].values.astype(float)
    alt = np.nanmean(np.column_stack([cday, f[MOS].values]), axis=1) \
        if True else None
    base = np.where(np.isfinite(base), base, alt)
    alt2 = np.nanmean(others, axis=1)
    base = np.where(np.isfinite(base), base, alt2)
    base = np.where(np.isfinite(base), base, f['obs_tmpf'].values)
    base = np.where(np.isfinite(base), base, 60.0)

    X = pd.DataFrame(index=f.index)
    X['cday'] = cday - base
    for c in MOS + FC:
        X[c] = f[c].values - base
    X['ens_mean'] = np.nanmean(others, axis=1) - base
    X['obs'] = f['obs_tmpf'].values - base
    X['dwp'] = f['obs_dwpf'].values - base
    X['dpd'] = f['obs_tmpf'].values - f['obs_dwpf'].values
    X['lastcli'] = lastcli - base
    om = f['obs_max_since_midnight'].values - base
    X['omax_pos'] = np.where(hi, np.clip(np.nan_to_num(om, nan=-20.0) + 2, 0, None), 0.0)
    X['sknt'] = f['obs_sknt'].values
    X['sky'] = f['obs_sky'].values
    X['chg3'] = f['obs_tmpf_3h_change'].values
    X['nbs_sd'] = f['mos_nbs_sd'].values
    d = f['doy'].values.astype(float)
    X['sdoy'] = np.sin(2 * np.pi * d / 365.25)
    X['cdoy'] = np.cos(2 * np.pi * d / 365.25)
    spread = np.nanstd(np.column_stack([others, cday]), axis=1)
    X['spread'] = spread
    X = X.replace([np.inf, -np.inf], np.nan)
    floor = np.where(hi, np.ceil(f['obs_max_since_midnight'].values - 1.0), np.nan)
    return base, X, spread, floor


def _fit_mean(Z, Xv, r, keys, kinds):
    lin, hgb = {}, {}
    pred = np.zeros(len(r))
    for k in np.unique(kinds):
        m = kinds == k
        lin['*|' + k] = Ridge(alpha=RIDGE_A).fit(Z[m], r[m])
    for key in np.unique(keys):
        m = keys == key
        lin[key] = Ridge(alpha=RIDGE_A).fit(Z[m], r[m])
        pred[m] = lin[key].predict(Z[m])
    if USE_HGB:
        for k in np.unique(kinds):
            m = kinds == k
            hgb[k] = HistGradientBoostingRegressor(
                max_iter=150, learning_rate=0.04, max_depth=3, min_samples_leaf=40,
                l2_regularization=1.0, random_state=0).fit(Xv[m], r[m] - pred[m])
    return lin, hgb


def _pred_mean(lin, hgb, Z, Xv, keys, kinds):
    out = np.zeros(len(Z))
    for key in np.unique(keys):
        m = keys == key
        k = key.split('|')[1]
        mdl = lin.get(key, lin.get('*|' + k, lin.get('*|high')))
        out[m] = mdl.predict(Z[m])
        if k in hgb:
            out[m] += HGB_W * hgb[k].predict(Xv[m])
    return out


class Forecaster:
    def fit(self, f: pd.DataFrame):
        f = f[pd.to_numeric(f['y'], errors='coerce').notna()].reset_index(drop=True)
        base, X, spread, _ = _design(f)
        r = f['y'].values.astype(float) - base
        self.med = X.median()
        Xi = X.fillna(self.med)
        self.mu_x = Xi.mean()
        self.sd_x = Xi.std().replace(0, 1).fillna(1)
        Z = ((Xi - self.mu_x) / self.sd_x).fillna(0).values
        keys = (f['station'].astype(str) + '|' + f['kind'].astype(str)).values
        kinds = f['kind'].astype(str).values
        self.lin, self.hgb = _fit_mean(Z, X.values, r, keys, kinds)
        # out-of-fold residuals (contiguous time blocks) for an honest scale model
        order = np.argsort(pd.to_datetime(f['date']).values, kind='stable')
        blocks = np.array_split(order, N_OOF)
        pred = np.full(len(f), np.nan)
        for blk in blocks:
            tr = np.ones(len(f), bool)
            tr[blk] = False
            lin, hgb = _fit_mean(Z[tr], X.values[tr], r[tr], keys[tr], kinds[tr])
            pred[blk] = _pred_mean(lin, hgb, Z[blk], X.values[blk], keys[blk], kinds[blk])
        # scale model (Student-t, log-linear scale) on OOF residuals per kind
        res = r - pred
        self.scale = {}
        for k in np.unique(kinds):
            m = kinds == k
            S = np.column_stack([np.ones(m.sum()), np.log1p(spread[m] if True else 0),
                                 np.log1p(np.nan_to_num(f['mos_nbs_sd'].values[m], nan=2.0)),
                                 Z[m][:, list(X.columns).index('sdoy')],
                                 Z[m][:, list(X.columns).index('cdoy')]])
            S = np.nan_to_num(S)
            e = res[m]

            def nll(p):
                ls = S @ p[:-1]
                nu = 2 + np.exp(p[-1])
                return -stats.t.logpdf(e, df=nu, scale=np.exp(ls)).sum()
            p0 = np.r_[np.log(np.std(e)), np.zeros(S.shape[1] - 1), np.log(8.0)]
            sol = minimize(nll, p0, method='Nelder-Mead',
                           options={'maxiter': 4000, 'xatol': 1e-4, 'fatol': 1e-4})
            self.scale[k] = sol.x
        self.cols = list(X.columns)
        return self

    def dist(self, f: pd.DataFrame):
        base, X, spread, floor = _design(f)
        Xi = X.fillna(self.med)
        Z = ((Xi - self.mu_x) / self.sd_x).fillna(0).values
        kinds = f['kind'].astype(str).values
        kinds = np.where(np.isin(kinds, ['high', 'low']), kinds, 'high')
        keys = f['station'].astype(str).values + '|' + kinds
        mu = base.copy()
        sc = np.full(len(f), 3.0)
        nu = np.full(len(f), 8.0)
        for key in np.unique(keys):
            m = keys == key
            k = key.split('|')[1]
            adj = _pred_mean(self.lin, self.hgb, Z[m], X.values[m], keys[m], kinds[m])
            mu[m] = base[m] + adj
            p = self.scale[k]
            S = np.column_stack([np.ones(m.sum()), np.log1p(np.nan_to_num(spread[m], nan=1.5)),
                                 np.log1p(np.nan_to_num(f['mos_nbs_sd'].values[m], nan=2.0)),
                                 Z[m][:, self.cols.index('sdoy')],
                                 Z[m][:, self.cols.index('cdoy')]])
            sc[m] = np.exp(np.nan_to_num(S) @ p[:-1]) * SCALE_INFL
            nu[m] = 2 + np.exp(p[-1])
        return mu, sc, nu, floor

    def pmf(self, f: pd.DataFrame):
        """Integer pmf over GRID for each row of f."""
        mu, sc, nu, floor = self.dist(f)
        cdf = stats.t.cdf((GRID[None, :] + 0.5 - mu[:, None]) / sc[:, None], df=nu[:, None])
        pmf = np.diff(np.column_stack([np.zeros(len(f)), cdf]), axis=1)
        pmf[:, -1] += 1 - cdf[:, -1]
        below = GRID[None, :] < floor[:, None]  # NaN floor -> False
        pmf = np.where(below, pmf * FLOOR_LEAK, pmf)
        pmf /= pmf.sum(axis=1, keepdims=True)
        return pmf

    def bucket_probs(self, f: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
        f = f.reset_index(drop=True)
        pmf = self.pmf(f)
        cum = np.column_stack([np.zeros(len(f)), np.cumsum(pmf, axis=1)])
        idx = {(str(s), str(k), str(d)): i for i, (s, k, d) in
               enumerate(zip(f['station'], f['kind'], f['date']))}
        rows = np.array([idx.get((str(s), str(k), str(d)), -1) for s, k, d in
                         zip(b['station'], b['kind'], b['date'])])
        lo = b['lo'].astype(float).fillna(-np.inf).values
        hi = b['hi'].astype(float).fillna(np.inf).values
        ilo = np.searchsorted(GRID, lo, side='left')   # first grid >= lo
        ihi = np.searchsorted(GRID, hi, side='right')  # one past last grid <= hi
        ok = rows >= 0
        out = np.full(len(b), np.nan)
        r = rows[ok]
        out[ok] = cum[r, ihi[ok]] - cum[r, ilo[ok]]
        return pd.Series(out, index=b.index)


def _parse_bounds(b):
    b = b.copy()
    for c in ['lo', 'hi']:
        b[c] = pd.to_numeric(b[c].replace({'-inf': -np.inf, 'inf': np.inf}), errors='coerce')
    return b


def build(train_dir: str):
    f = pd.read_csv(os.path.join(train_dir, 'features.csv'))
    fc = Forecaster().fit(f)

    def predict(features: pd.DataFrame, buckets: pd.DataFrame) -> pd.Series:
        b = _parse_bounds(buckets.reset_index(drop=True))
        try:
            p = fc.bucket_probs(features, b).values
        except Exception:
            p = np.full(len(b), np.nan)
        # fallback for any missing: uniform over the event's buckets
        if np.isnan(p).any():
            n = b.groupby('event_ticker')['ticker'].transform('count').values \
                if 'event_ticker' in b else np.full(len(b), 6)
            p = np.where(np.isnan(p), 1.0 / np.maximum(n, 1), p)
        p = np.clip(p, P_MIN, 1 - P_MIN)
        return pd.Series(p, index=b['ticker'].values, name='p')

    return predict
