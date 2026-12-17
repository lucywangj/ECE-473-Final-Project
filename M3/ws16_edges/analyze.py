"""WS16: pre-registered residual tests and out-of-sample stacks (PROTOCOL.md).

Needs cache/edges.pkl (build.py). Writes results/*.csv; the console output is saved as
results/analyze_log.txt.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3"))
from kalshi_bench import evaluate as ev  # noqa: E402

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
pd.set_option("display.width", 200, "display.max_columns", 30)


def fit_logit(X, y, offset=None):
    """Unpenalized logistic MLE with an optional offset; returns (coef, loglik)."""
    X = np.c_[np.ones(len(y)), X] if X is not None else np.ones((len(y), 1))
    off = np.zeros(len(y)) if offset is None else offset

    def nll(b):
        z = X @ b + off
        return np.sum(np.logaddexp(0, z) - y * z)

    def grad(b):
        p = 1 / (1 + np.exp(-(X @ b + off)))
        return X.T @ (p - y)

    res = minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS", options={"gtol": 1e-8})
    return res.x, -res.fun


def zs(x):
    x = np.asarray(x, float)
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12)


def build_design(e: pd.DataFrame) -> pd.DataFrame:
    """Test variables, one column per pre-registered test (oriented = YES - NO, standardized)."""
    lm = ev.logit(e.mid)
    X = pd.DataFrame(index=e.index)
    diff = lambda c: e[f"{c}_yes"].astype(float) - e[f"{c}_no"].astype(float)
    # 1 recovery
    X["1a_log_rec_hours"] = diff("log_rec")
    X["1b_short_rec_lt24h"] = diff("short_rec")
    X["1c_late_finish"] = diff("late_finish")
    X["1d_fatigue_min_per_h"] = diff("fatigue")
    # 2 crowd
    X["2b_top10"] = diff("top10")
    att = diff("attention")
    X["2c_attention"] = att.fillna(0)
    X["2d_usa"] = diff("usa")
    X["2e_prev_surprise"] = diff("prev_surprise")
    X["2f_drift24"] = e.drift24.fillna(0)
    # 3 schedule
    X["3a_preslam_x_logit"] = e.preslam * lm
    X["3b_preslam_x_top20"] = e.preslam * diff("top20")
    X["3c_home"] = diff("home")
    X["3d_travel_region"] = diff("travel")
    X["3e_tz_shift"] = diff("tz_shift")
    X["3f_defend_pts"] = diff("defend")
    X["3g_late_season_x_logit"] = e.late_season * lm
    # 4 conditions
    sb = diff("srvbias")
    sp = pd.Series(zs(e.speed_z), index=e.index).fillna(0)
    ch = pd.Series(zs(e.speed_chg), index=e.index).fillna(0)
    X["4a_surface_new"] = diff("surf_new")
    X["4b_surf_open_x_logit"] = e.surf_open * lm
    X["4c_speed_x_srvbias"] = sp * sb
    X["4d_speed_chg_x_srvbias"] = ch * sb
    X["4e_speed_x_logit"] = sp * lm
    X["4f_venue_affinity"] = diff("venue_aff")
    # oriented ones are standardized so coefficients are per SD; shrink terms keep units of logit
    for c in X.columns:
        if not c.endswith("_x_logit"):
            X[c] = zs(X[c].fillna(0))
    return X


EXPECTED = {"1a": "+", "1b": "-", "1c": "-", "1d": "-", "2b": "-", "2c": "-", "2d": "-", "2e": "-", "2f": "-",
            "3a": "-", "3b": "-", "3c": "+", "3d": "-", "3e": "-", "3f": "+", "3g": "-",
            "4a": "-", "4b": "-", "4c": "+", "4d": "+", "4e": "-", "4f": "+", "1e": "+"}
FAMILIES = {"recovery": "1", "crowd": "2", "schedule": "3", "conditions": "4"}
N_TESTS = 24


def residual_tests(e, X):
    y = e.y.values.astype(float)
    lm = ev.logit(e.mid)
    _, ll0 = fit_logit(lm[:, None], y)
    rows = []
    # 2a favourite-longshot: H0 a = 0, b = 1 (prices are calibrated) vs free a, b; and b = 1 alone
    (a, b), ll_ab = fit_logit(lm[:, None], y)
    (a1,), ll_a = fit_logit(None, y, offset=lm)
    stat = 2 * (ll_ab - ll_a)
    rows.append(dict(test="2a_calibration_slope", coef=b - 1, lr_stat=stat, p_value=chi2.sf(stat, 1)))
    print(f"calibration: y ~ a + b*logit(mid): a = {a:.3f}, b = {b:.3f} (b > 1: favourites under-priced)")
    for c in X.columns:
        x = X[c].values
        coef, ll1 = fit_logit(np.c_[lm, x], y)
        stat = 2 * (ll1 - ll0)
        rows.append(dict(test=c, coef=coef[2], lr_stat=stat, p_value=chi2.sf(stat, 1)))
    # 1e: hours beyond TML days (day-rest difference in the base model)
    dr = zs(np.clip(e.rest_days_yes, 0, 30) - np.clip(e.rest_days_no, 0, 30))
    _, llb = fit_logit(np.c_[lm, dr], y)
    coef, ll1 = fit_logit(np.c_[lm, dr, X["1a_log_rec_hours"].values], y)
    stat = 2 * (ll1 - llb)
    rows.append(dict(test="1e_log_rec_hours_beyond_days", coef=coef[3], lr_stat=stat, p_value=chi2.sf(stat, 1)))
    t = pd.DataFrame(rows)
    t["id"] = t.test.str[:2]
    t["expected"] = t.id.map(EXPECTED).fillna("+")
    t["sign_as_expected"] = np.where(t.expected == "+", t.coef > 0, t.coef < 0)
    t.loc[t.id == "2a", "sign_as_expected"] = t.loc[t.id == "2a", "coef"] > 0
    t["bonferroni_sig"] = t.p_value < 0.05 / N_TESTS
    return t


def coverage(e):
    """How many events each oriented feature actually distinguishes the two players on."""
    c = {}
    for k in ["log_rec", "short_rec", "late_finish", "fatigue", "top10", "attention", "usa", "prev_surprise",
              "home", "travel", "tz_shift", "defend", "surf_new", "venue_aff"]:
        c[k] = int((e[f"{k}_yes"].fillna(-9) != e[f"{k}_no"].fillna(-9)).sum())
    c["drift24 (available)"] = int(e.drift24.notna().sum())
    for k in ["preslam", "late_season", "surf_open"]:
        c[k] = int(e[k].sum())
    c["speed_z (available)"] = int(e.speed_z.notna().sum())
    c["speed_chg (available)"] = int(e.speed_chg.notna().sum())
    c["recovery from Kalshi close (YES side)"] = int(e.rec_src_kalshi_yes.sum())
    return pd.Series(c, name="events")


def rolling_stack(e, X, cols, min_train=600, C=1.0):
    """P = sigmoid(a + b*logit(mid) + w'x), fit on earlier months only, standardized on train."""
    out = pd.Series(np.nan, index=e.index)
    lm = ev.logit(e.mid)
    for m in sorted(e.month.unique()):
        tr = (e.month < m).values
        if tr.sum() < min_train:
            continue
        te = (e.month == m).values
        Z = np.c_[lm, X[cols].values] if cols else lm[:, None]
        sc = StandardScaler().fit(Z[tr])
        lr = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(Z[tr]), e.y.values[tr])
        out[te] = lr.predict_proba(sc.transform(Z[te]))[:, 1]
    return out


def main():
    e = pd.read_pickle(HERE / "cache/edges.pkl").reset_index(drop=True)
    e["p_market"] = e.mid
    X = build_design(e)
    print(f"events: {len(e)}  ({e.settle.min():%Y-%m-%d} to {e.settle.max():%Y-%m-%d})")

    cov = coverage(e)
    cov.to_csv(OUT / "coverage.csv")
    print("\n== Coverage: events where the feature differs between the players (or is available) ==\n", cov.to_string())

    t = residual_tests(e, X)
    t.to_csv(OUT / "residual_tests.csv", index=False)
    print(f"\n== Pre-registered residual tests: y ~ logit(mid) + x, LR test; Bonferroni alpha = 0.05/{N_TESTS} = "
          f"{0.05 / N_TESTS:.4f} ==")
    print(t[["test", "coef", "lr_stat", "p_value", "expected", "sign_as_expected", "bonferroni_sig"]]
          .sort_values("p_value").round(4).to_string(index=False))

    # market calibration table (favourite-longshot)
    e["mbin"] = pd.cut(np.maximum(e.mid, 1 - e.mid), [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], include_lowest=True)
    fav_won = np.where(e.mid >= 0.5, e.y, 1 - e.y)
    cal = e.assign(fav_won=fav_won, fav_p=np.maximum(e.mid, 1 - e.mid)).groupby("mbin", observed=True).agg(
        n=("y", "size"), fav_price=("fav_p", "mean"), fav_win_rate=("fav_won", "mean")).reset_index()
    cal["gap"] = cal.fav_win_rate - cal.fav_price
    cal.to_csv(OUT / "favourite_calibration.csv", index=False)
    print("\n== Favourite calibration (price of the favourite vs how often it won) ==\n", cal.round(3).to_string(index=False))

    # out-of-sample stacks
    fam_cols = {f: [c for c in X.columns if c.startswith(p)] for f, p in FAMILIES.items()}
    fam_cols["all"] = list(X.columns)
    fam_cols["market_recalibrated"] = []
    for f, cols in fam_cols.items():
        e[f"p_{f}"] = rolling_stack(e, X, cols)
    has = e[[f"p_{f}" for f in fam_cols]].notna().all(axis=1)
    s = ev.score_table(e[has], ["p_market"] + [f"p_{f}" for f in fam_cols])
    s.to_csv(OUT / "stack_scores.csv", index=False)
    print(f"\n== Out-of-sample rolling stacks (monthly, >= 600 earlier events; n = {has.sum()}) ==\n",
          s[["forecast", "n", "logloss", "brier", "dlogloss_vs_market", "ci_lo", "ci_hi"]].round(4).to_string(index=False))

    # in-sample check of each family's joint contribution (LR test, df = number of features)
    y = e.y.values.astype(float)
    lm = ev.logit(e.mid)
    _, ll0 = fit_logit(lm[:, None], y)
    jt = []
    for f, cols in fam_cols.items():
        if not cols:
            continue
        _, ll1 = fit_logit(np.c_[lm, X[cols].values], y)
        stat = 2 * (ll1 - ll0)
        jt.append(dict(family=f, k=len(cols), lr_stat=stat, p_value=chi2.sf(stat, len(cols))))
    jt = pd.DataFrame(jt)
    jt.to_csv(OUT / "family_joint_tests.csv", index=False)
    print("\n== Joint in-sample LR test per family ==\n", jt.round(4).to_string(index=False))

    # taker backtest at real quotes on the stacked forecasts
    tk = pd.concat([ev.taker_backtest(e[has], f"p_{f}", thresholds=(0.0, 0.02, 0.04, 0.06, 0.08, 0.10))
                    for f in ["recovery", "crowd", "schedule", "conditions", "all"]])
    tk.to_csv(OUT / "taker_backtest.csv", index=False)
    print("\n== Taker backtest on the stacked forecasts (1 contract at Kalshi ask/bid, fee 0.07*P*(1-P)) ==\n",
          tk.round(4).to_string(index=False))

    # subsample robustness for the strongest single tests: liquidity terciles
    top = t[t.test != "2a_calibration_slope"].nsmallest(4, "p_value").test.tolist()
    e["liq"] = pd.qcut(e.vol_24h_pre.rank(method="first"), 3, labels=["low", "mid", "high"])
    rob = []
    for c in top:
        for k, g in e.groupby("liq", observed=True):
            idx = g.index
            _, l0 = fit_logit(lm[idx][:, None], y[idx])
            coef, l1 = fit_logit(np.c_[lm[idx], X.loc[idx, c].values], y[idx])
            rob.append(dict(test=c, liquidity=k, n=len(idx), coef=coef[2], p_value=chi2.sf(2 * (l1 - l0), 1)))
    rob = pd.DataFrame(rob)
    rob.to_csv(OUT / "robustness_liquidity.csv", index=False)
    print("\n== Strongest four tests by liquidity tercile ==\n", rob.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
