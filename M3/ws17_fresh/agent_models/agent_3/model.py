"""Kalshi daily high/low temperature forecaster.

Mean: gradient-boosted correction of the NWS NBS MOS forecast (residual y - mos_nbs),
pooled by kind (high/low) with station + NWP/MOS/obs features.
Scale: second boosted model on out-of-fold |residual|.
Shape: empirical distribution of standardized OOF residuals (per kind), smoothed,
discretized onto integer degrees; highs truncated below by obs max since midnight.
Logit-pooled with the market mid (weight 0.7) when a two-sided quote exists.
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

NWP = ["ecmwf_ifs025", "gfs_seamless", "icon_seamless", "gem_seamless", "ncep_nbm_conus"]
STATIONS = ["DEN", "EWR", "LAS", "MSP", "PHL", "SAT", "SEA", "SFO"]
GRID = np.arange(-60, 141)  # integer °F support
MKT_W = 0.7  # logit-pool weight on market mid (chosen on Mar-Jun 2026 holdout)


def _num(df, c):
    return pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series(np.nan, index=df.index)


def make_X(f: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    f = f.reset_index(drop=True)
    kind = f["kind"].astype(str).str.lower()
    nbs = _num(f, "mos_nbs")
    fcs = pd.concat([_num(f, "fc_" + m) for m in NWP], axis=1)
    fcs.columns = NWP
    nwp_mean = fcs.mean(axis=1)
    mg, mn = _num(f, "mos_gfs"), _num(f, "mos_nam")
    cday = np.where(kind == "high", _num(f, "nbs_cday_max"), _num(f, "nbs_cday_min"))
    # anchor: NBS MOS, fall back to other guidance
    anchor = nbs.copy()
    for alt in [pd.Series(cday, index=f.index), mg, mn, nwp_mean, _num(f, "obs_tmpf")]:
        anchor = anchor.fillna(alt)
    anchor = anchor.fillna(60.0)
    X = pd.DataFrame(index=f.index)
    for m in NWP:
        X["d_" + m] = fcs[m] - anchor
    X["d_nwp_mean"] = nwp_mean - anchor
    X["nwp_sd"] = fcs.std(axis=1)
    X["d_mos_gfs"] = mg - anchor
    X["d_mos_nam"] = mn - anchor
    X["d_cday"] = cday - anchor
    X["nbs_sd"] = _num(f, "mos_nbs_sd")
    X["nbs_age"] = _num(f, "mos_nbs_age_h")
    X["d_obs"] = _num(f, "obs_tmpf") - anchor
    X["obs_dpd"] = _num(f, "obs_tmpf") - _num(f, "obs_dwpf")
    X["obs_sknt"] = _num(f, "obs_sknt")
    X["obs_sky"] = _num(f, "obs_sky")
    X["obs_3h"] = _num(f, "obs_tmpf_3h_change")
    X["d_obsmax"] = _num(f, "obs_max_since_midnight") - anchor
    lastc = np.where(kind == "high", _num(f, "last_cli_high"), _num(f, "last_cli_low"))
    X["d_last"] = lastc - anchor
    doy = _num(f, "doy").fillna(pd.to_datetime(f["date"], errors="coerce").dt.dayofyear).fillna(180)
    X["sdoy"] = np.sin(2 * np.pi * doy / 365.25)
    X["cdoy"] = np.cos(2 * np.pi * doy / 365.25)
    X["anchor"] = anchor
    st = f["station"].astype(str)
    X["station"] = st.map({s: i for i, s in enumerate(STATIONS)}).fillna(-1).astype(float)
    return X, anchor


def _hgb(loss="squared_error", **kw):
    return HistGradientBoostingRegressor(
        loss=loss, learning_rate=0.04, max_iter=300, max_leaf_nodes=15,
        min_samples_leaf=40, l2_regularization=1.0, random_state=0, **kw)


class KindModel:
    def fit(self, f):
        X, a = make_X(f)
        r = (f["y"].values - a.values)
        cat = [list(X.columns).index("station")]
        oof = np.zeros(len(r))
        for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
            m = _hgb(categorical_features=cat).fit(X.iloc[tr], r[tr])
            oof[te] = m.predict(X.iloc[te])
        self.mu = _hgb(categorical_features=cat).fit(X, r)
        e = r - oof
        # scale model on |oof residual| (log for stability)
        self.sc = _hgb(categorical_features=cat).fit(X, np.log(np.abs(e) + 0.5))
        s_oof = np.zeros(len(r))
        for tr, te in KFold(5, shuffle=True, random_state=1).split(X):
            m = _hgb(categorical_features=cat).fit(X.iloc[tr], np.log(np.abs(e[tr]) + 0.5))
            s_oof[te] = np.exp(m.predict(X.iloc[te]))
        z = e / s_oof
        self.k = np.std(z)
        self.z = np.sort(z / self.k)  # standardized shape sample
        return self

    def dist(self, f):
        """Return matrix P[n, len(GRID)] over integer CLI values."""
        X, a = make_X(f)
        mu = a.values + self.mu.predict(X)
        s = np.exp(self.sc.predict(X)) * self.k
        s = np.clip(s, 0.8, 12)
        z = self.z
        # smoothed empirical CDF: mixture of logistic kernels around the residual sample
        bw = 0.25
        edges = GRID[None, :] + 0.5  # P(y <= g) = F(g + 0.5)
        P = np.empty((len(mu), len(GRID)))
        zq = z[:: max(1, len(z) // 800)]
        for i in range(len(mu)):
            u = (edges[0] - mu[i]) / s[i]
            cdf = 1 / (1 + np.exp(-(u[:, None] - zq[None, :]) / bw * 1.7))
            cdf = cdf.mean(axis=1)
            p = np.diff(np.concatenate([[0.0], cdf]))
            p[-1] += 1 - cdf[-1]
            P[i] = p
        # highs: CLI max >= max observed since midnight (allow 1F rounding slack)
        om = _num(f.reset_index(drop=True), "obs_max_since_midnight").values
        isH = (f["kind"].astype(str).str.lower() == "high").values
        for i in range(len(mu)):
            if isH[i] and np.isfinite(om[i]):
                low = GRID < np.round(om[i]) - 1
                if low.any() and P[i, ~low].sum() > 1e-6:
                    leak = P[i, low].sum()
                    P[i, low] *= 0.02
                    P[i, ~low] *= (1 - 0.02 * leak) / P[i, ~low].sum()
        P = np.maximum(P, 1e-9)
        return P / P.sum(axis=1, keepdims=True), mu, s


def build(train_dir: str):
    import os
    f = pd.read_csv(os.path.join(train_dir, "features.csv"))
    return build_from_df(f)


def build_from_df(f, mkt_w=None):
    mkt_w = MKT_W if mkt_w is None else mkt_w
    f = f.dropna(subset=["y"])
    models = {k: KindModel().fit(f[f["kind"] == k].reset_index(drop=True)) for k in ["high", "low"]}

    def predict(features: pd.DataFrame, buckets: pd.DataFrame) -> pd.Series:
        out = pd.Series(np.nan, index=buckets["ticker"].values, dtype=float)
        try:
            feats = features.copy()
            feats["date"] = feats["date"].astype(str).str[:10]
            feats = feats.drop_duplicates(["station", "kind", "date"], keep="last")
            key2P = {}
            for k, m in models.items():
                sub = feats[feats["kind"].astype(str).str.lower() == k].reset_index(drop=True)
                if len(sub) == 0:
                    continue
                P, _, _ = m.dist(sub)
                for j, row in sub.iterrows():
                    key2P[(row["station"], k, row["date"])] = P[j]
            bk = buckets.copy()
            bk["date"] = bk["date"].astype(str).str[:10]
            cdfs = {key: np.cumsum(P) for key, P in key2P.items()}
            probs = np.full(len(bk), np.nan)
            for i, (st, kd, dt, lo, hi) in enumerate(zip(bk["station"], bk["kind"].astype(str).str.lower(),
                                                       bk["date"], bk["lo"], bk["hi"])):
                c = cdfs.get((st, kd, dt))
                if c is None:
                    continue
                lo = float(lo) if pd.notna(lo) else -np.inf
                hi = float(hi) if pd.notna(hi) else np.inf
                ch = 1.0 if hi >= GRID[-1] else (0.0 if hi < GRID[0] else c[int(np.floor(hi)) - GRID[0]])
                cl = 0.0 if lo <= GRID[0] else (1.0 if lo > GRID[-1] else c[int(np.ceil(lo)) - 1 - GRID[0]])
                probs[i] = max(ch - cl, 0.0)
            # renormalise within event so buckets sum to 1
            bk["p"] = probs
            ssum = bk.groupby("event_ticker")["p"].transform("sum")
            bk["p"] = np.where(ssum > 0.5, bk["p"] / ssum, bk["p"])
            if mkt_w > 0 and "bid" in bk and "ask" in bk:
                mid = (pd.to_numeric(bk["bid"], errors="coerce") + pd.to_numeric(bk["ask"], errors="coerce")) / 2
                ok = mid.notna() & bk["p"].notna()
                lg = lambda x: np.log(np.clip(x, 0.01, 0.99) / (1 - np.clip(x, 0.01, 0.99)))
                z = (1 - mkt_w) * lg(bk.loc[ok, "p"].astype(float)) + mkt_w * lg(mid[ok])
                bk.loc[ok, "p"] = 1 / (1 + np.exp(-z))
            out[:] = bk["p"].values
        except Exception:
            pass
        # never fail: fallback to mid or uniform within event
        if out.isna().any():
            mid = ((pd.to_numeric(buckets["bid"], errors="coerce") + pd.to_numeric(buckets["ask"], errors="coerce")) / 2).values \
                if "bid" in buckets else np.full(len(buckets), np.nan)
            n = buckets.groupby("event_ticker")["ticker"].transform("size").values if "event_ticker" in buckets else np.full(len(buckets), 6)
            fb = np.where(np.isfinite(mid), mid, 1.0 / np.maximum(n, 1))
            vals = out.values
            vals = np.where(np.isfinite(vals), vals, fb)
            out[:] = vals
        return out.clip(0.005, 0.995)

    return predict
