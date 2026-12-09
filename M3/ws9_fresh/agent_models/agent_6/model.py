"""Kalshi daily high/low temperature forecaster.

Predictive distribution for the integer CLI value:
  mean  = anchor (NBS calendar-day max/min) + ridge-corrected residual (per kind, pooled
          over stations with station dummies, using all NWP/MOS/obs inputs as deltas),
  scale = per-row sigma from a ridge model of log|residual| (out-of-fold), times a global
          multiplier, with Student-t tails.  For highs the distribution is truncated below the
          max already observed since midnight.  Buckets get P(lo-0.5 < Y < hi+0.5); probabilities
          are renormalised within each event.
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

FC = ["fc_ecmwf_ifs025", "fc_gfs_seamless", "fc_icon_seamless", "fc_gem_seamless", "fc_ncep_nbm_conus"]
STATIONS = ["DFW", "MSY", "OKC", "SAN", "SAT", "SDF", "SEA"]
DF_T = 6.0


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _anchor(f, kind):
    cday = "nbs_cday_max" if kind == "high" else "nbs_cday_min"
    a = _num(f[cday]).fillna(_num(f["mos_nbs"]))
    for c in ["mos_gfs", "mos_nam"] + FC:
        a = a.fillna(_num(f[c]))
    return a.fillna(60.0)


def history_from(f):
    """(station, kind, date) -> CLI value and anchor, from y (train) or last_cli_* (inputs)."""
    rows = []
    for k in ["high", "low"]:
        fk = f[f["kind"] == k]
        if len(fk) == 0:
            continue
        rows.append(pd.DataFrame({"station": fk["station"].astype(str).values, "kind": k,
                                  "date": fk["date"].astype(str).values, "anchor": _anchor(fk, k).values,
                                  "y": _num(fk["y"]).values if "y" in fk else np.nan}))
    h = pd.concat(rows, ignore_index=True)
    cl = []
    for k, col in [("high", "last_cli_high"), ("low", "last_cli_low")]:
        if col in f and "last_cli_date" in f:
            cl.append(pd.DataFrame({"station": f["station"].astype(str).values, "kind": k,
                                    "date": f["last_cli_date"].astype(str).values, "yc": _num(f[col]).values}))
    if cl:
        c = pd.concat(cl).dropna().drop_duplicates(["station", "kind", "date"], keep="last")
        h = h.merge(c, how="left", on=["station", "kind", "date"])
        h["y"] = h["y"].fillna(h["yc"])
        h = h.drop(columns="yc")
    return h.drop_duplicates(["station", "kind", "date"], keep="last")


RB_WIN = 21


def recent_bias(f, kind, hist):
    """Shrunk mean of (CLI - anchor) over the RB_WIN days ending at each row's last_cli_date."""
    out = np.zeros(len(f))
    if hist is None or len(hist) == 0:
        return out
    h = hist[(hist["kind"] == kind)].dropna(subset=["y", "anchor"])
    L = pd.to_datetime(f["last_cli_date"], errors="coerce").values
    st = f["station"].astype(str).values
    for s in np.unique(st):
        hs = h[h["station"] == s]
        if len(hs) == 0:
            continue
        e = pd.Series((hs["y"] - hs["anchor"]).values, index=pd.to_datetime(hs["date"])).sort_index()
        e = e[~e.index.duplicated()].asfreq("D")
        cs = e.fillna(0).cumsum(); cn = e.notna().astype(float).cumsum()
        idx = np.where(st == s)[0]
        Ls = pd.DatetimeIndex(L[idx])
        def at(series, d):
            v = series.reindex(d, method="ffill").values
            return np.nan_to_num(v.astype(float), nan=0.0)
        tot = at(cs, Ls) - at(cs, Ls - pd.Timedelta(days=RB_WIN))
        n = at(cn, Ls) - at(cn, Ls - pd.Timedelta(days=RB_WIN))
        out[idx] = tot / (n + 5.0)
    return out


def make_X(f: pd.DataFrame, kind: str, hist=None):
    f = f.reset_index(drop=True)
    cday = "nbs_cday_max" if kind == "high" else "nbs_cday_min"
    anchor = _num(f[cday])
    nbs = _num(f["mos_nbs"])
    anchor = anchor.fillna(nbs)
    for c in ["mos_gfs", "mos_nam"] + FC:
        anchor = anchor.fillna(_num(f[c]))
    anchor = anchor.fillna(60.0)
    X = pd.DataFrame(index=f.index)
    cols = ["mos_nbs", "mos_gfs", "mos_nam"] + FC
    deltas = []
    for c in cols:
        v = _num(f[c]) - anchor
        X["d_" + c] = v.fillna(0.0).clip(-25, 25)
        X["na_" + c] = v.isna().astype(float)
        deltas.append(v)
    D = pd.concat(deltas, axis=1)
    X["spread"] = D.std(axis=1).fillna(0).clip(0, 15)
    X["nbs_sd"] = _num(f["mos_nbs_sd"]).fillna(2.0).clip(0, 15)
    for c in FC:
        X["pd1_" + c] = _num(f["pd1_share_" + c.replace("fc_", "")]).fillna(0.5)
    X["age_nbs"] = _num(f["mos_nbs_age_h"]).fillna(6).clip(0, 48)
    X["d_obs"] = (_num(f["obs_tmpf"]) - anchor).fillna(0).clip(-50, 50)
    X["dpd"] = (_num(f["obs_tmpf"]) - _num(f["obs_dwpf"])).fillna(10).clip(0, 60)
    X["sknt"] = _num(f["obs_sknt"]).fillna(8).clip(0, 50)
    X["sky"] = _num(f["obs_sky"]).fillna(2)
    X["chg3"] = _num(f["obs_tmpf_3h_change"]).fillna(0).clip(-30, 30)
    last = "last_cli_high" if kind == "high" else "last_cli_low"
    X["rb"] = recent_bias(f, kind, hist)
    X["d_last"] = (_num(f[last]) - anchor).fillna(0).clip(-40, 40)
    if kind == "high":
        om = _num(f["obs_max_since_midnight"])
        X["d_omax"] = (om - anchor).fillna(-15).clip(-40, 40)
        X["omax_pos"] = np.maximum(X["d_omax"] + 2, 0)
    doy = _num(f["doy"]).fillna(180)
    X["sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["cos"] = np.cos(2 * np.pi * doy / 365.25)
    st = f["station"].astype(str)
    for s in STATIONS:
        X["st_" + s] = (st == s).astype(float)
        X["st_" + s + "_sin"] = X["st_" + s] * X["sin"]
        X["st_" + s + "_cos"] = X["st_" + s] * X["cos"]
    return X, anchor.values


SIG_COLS = ["spread", "nbs_sd", "sin", "cos", "sknt", "sky", "chg3", "dpd"] + \
    ["st_" + s for s in STATIONS] + ["st_" + s + "_sin" for s in STATIONS] + ["st_" + s + "_cos" for s in STATIONS]


class KindModel:
    def __init__(self, kind, use_gbm=True):
        self.kind = kind
        self.use_gbm = use_gbm

    def fit(self, f, hist=None):
        f = f[_num(f["y"]).notna()].reset_index(drop=True)
        X, a = make_X(f, self.kind, hist)
        r = _num(f["y"]).values - a
        self.cols = list(X.columns)
        self.mu_X = X.mean(); self.sd_X = X.std().replace(0, 1)
        Z = (X - self.mu_X) / self.sd_X
        self.ridge = Ridge(alpha=10.0).fit(Z, r)
        # out-of-fold mean residuals for the sigma model (5 contiguous folds)
        n = len(r); folds = np.arange(n) * 5 // n
        oof = np.zeros(n)
        for k in range(5):
            tr, te = folds != k, folds == k
            m = Ridge(alpha=10.0).fit(Z[tr], r[tr])
            p = m.predict(Z[te])
            if self.use_gbm:
                g = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_depth=3,
                                                  min_samples_leaf=40, l2_regularization=1.0,
                                                  random_state=0).fit(X[tr], r[tr] - m.predict(Z[tr]))
                p = p + 0.5 * g.predict(X[te])
            oof[te] = p
        if self.use_gbm:
            self.gbm = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_depth=3,
                                                     min_samples_leaf=40, l2_regularization=1.0,
                                                     random_state=0).fit(X, r - self.ridge.predict(Z))
        e = r - oof
        S = Z[SIG_COLS]
        self.sig = Ridge(alpha=10.0).fit(S, np.log(np.abs(e) + 0.3))
        s0 = np.exp(self.sig.predict(S))
        # scale multiplier: maximise t log-lik of integer outcome on OOF residuals
        best = None
        for mlt in np.linspace(0.6, 2.5, 39):
            ll = self._intll(e, s0 * mlt).mean()
            if best is None or ll > best[0]:
                best = (ll, mlt)
        self.mult = best[1]
        return self

    @staticmethod
    def _intll(e, s):
        p = stats.t.cdf((e + 0.5) / s, DF_T) - stats.t.cdf((e - 0.5) / s, DF_T)
        return np.log(np.clip(p, 1e-6, 1))

    def predict_dist(self, f, hist=None):
        X, a = make_X(f, self.kind, hist)
        X = X.reindex(columns=self.cols, fill_value=0.0)
        Z = (X - self.mu_X) / self.sd_X
        mu = a + self.ridge.predict(Z)
        if self.use_gbm:
            mu = mu + 0.5 * self.gbm.predict(X)
        s = np.exp(self.sig.predict(Z[SIG_COLS])) * self.mult
        s = np.clip(s, 1.0, 12.0)
        lb = np.full(len(f), -np.inf)
        if self.kind == "high" and "obs_max_since_midnight" in f:
            om = _num(f["obs_max_since_midnight"]).values
            lb = np.where(np.isfinite(om), om - 1.5, -np.inf)
        return mu, s, lb


def _bucket_probs(mu, s, lb, lo, hi):
    lo = np.where(np.isfinite(lo), lo - 0.5, -np.inf)
    hi = np.where(np.isfinite(hi), hi + 0.5, np.inf)
    cdf = lambda x: stats.t.cdf((x - mu) / s, DF_T)
    flb = np.where(np.isfinite(lb), cdf(lb), 0.0)
    den = np.clip(1 - flb, 1e-9, 1)
    a = np.maximum(lo, lb); b = hi
    p = np.where(b > a, (cdf(b) - cdf(a)) / den, 0.0)
    return np.clip(p, 0, 1)


# Logistic stack of market mid and model, fit out-of-sample on the 2026-05-15..06-30 priced
# holdout (model fit on <= 2026-02-28):  logit p = A*logit(mid) + B*logit(model) + C.
STACK_A, STACK_B, STACK_C = 1.0, 0.22, 0.22


def _logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def _stack_market(p, b):
    try:
        bid = _num(b["bid"]) if "bid" in b else pd.Series(np.nan, index=b.index)
        ask = _num(b["ask"]) if "ask" in b else pd.Series(np.nan, index=b.index)
        bid = bid.where((bid >= 0) & (bid <= 1)); ask = ask.where((ask >= 0) & (ask <= 1))
        ok = bid.notna() & ask.notna() & (ask >= bid)
        mid = (bid + ask) / 2
        z = STACK_A * _logit(mid) + STACK_B * _logit(p) + STACK_C
        st = 1 / (1 + np.exp(-z))
        out = p.where(~ok, st)
        # one-sided quotes: keep model but respect the quote as a soft bound
        only_ask = ask.notna() & bid.isna()
        only_bid = bid.notna() & ask.isna()
        out = out.where(~only_ask, np.minimum(out, ask + 0.02))
        out = out.where(~only_bid, np.maximum(out, bid - 0.02))
        out = out.fillna(p)
        allq = ok.groupby(b["event_ticker"]).transform("all")
        tot = out.groupby(b["event_ticker"]).transform("sum")
        return out.where(~(allq & (tot > 0.3)), out / tot)
    except Exception:
        return p


def build(train_dir: str, use_gbm=True, cutoff=None, use_market=True):
    f = pd.read_csv(os.path.join(train_dir, "features.csv"))
    if cutoff is not None:
        f = f[f["date"] <= cutoff]
    hist_tr = history_from(f)
    models = {k: KindModel(k, use_gbm).fit(f[f["kind"] == k], hist_tr) for k in ["high", "low"]}

    def merged_hist(features):
        try:
            h = pd.concat([hist_tr, history_from(features)], ignore_index=True)
            return h.groupby(["station", "kind", "date"], as_index=False).agg({"anchor": "first", "y": "first"})
        except Exception:
            return hist_tr

    def predict(features: pd.DataFrame, buckets: pd.DataFrame) -> pd.Series:
        b = buckets.reset_index(drop=True)
        out = pd.Series(np.nan, index=b.index)
        try:
            feat = features.drop_duplicates(["station", "kind", "date"], keep="last")
            hist = merged_hist(feat)
            for k, m in models.items():
                fk = feat[feat["kind"] == k].reset_index(drop=True)
                if len(fk) == 0:
                    continue
                mu, s, lb = m.predict_dist(fk, hist)
                d = pd.DataFrame({"station": fk["station"].astype(str), "date": fk["date"].astype(str),
                                  "mu": mu, "s": s, "lb": lb})
                bk = b[b["kind"] == k]
                j = bk[["station", "date"]].astype(str).merge(d, how="left", on=["station", "date"])
                ok = j["mu"].notna().values
                if ok.any():
                    p = _bucket_probs(j["mu"].values[ok], j["s"].values[ok], j["lb"].values[ok],
                                      _num(bk["lo"]).values[ok].astype(float),
                                      _num(bk["hi"]).values[ok].astype(float))
                    out.loc[bk.index[ok]] = p
            # renormalise within event
            tot = out.groupby(b["event_ticker"]).transform("sum")
            out = np.where(tot > 0.05, out / tot, out)
            out = pd.Series(out, index=b.index)
        except Exception:
            pass
        # fallback for rows the weather model could not price: 1/n per event
        n = b.groupby("event_ticker")["ticker"].transform("count").clip(lower=1)
        out = out.fillna(1.0 / n).clip(0.005, 0.995)
        if use_market:
            out = _stack_market(out, b)
        out = out.clip(0.005, 0.995)
        return pd.Series(out.values, index=b["ticker"].values, name="p")

    return predict
