"""All Kalshi-benchmark analyses -> M3/results/*.csv and a printed summary.

Needs M3/cache/preds.pkl (run_models.py) and M3/cache/candles_by_ticker.pkl (build_matched.py).
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M3"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from kalshi_bench import evaluate as ev  # noqa: E402
from kalshi_bench.features import ANTI  # noqa: E402

OUT = ROOT / "M3/results"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200, "display.max_columns", 30)

df = pd.read_pickle(ROOT / "M3/cache/preds.pkl")
n0 = len(df)
ok = (df.bid >= 0.01) & (df.ask <= 0.99) & (df.spread > 0) & (df.spread <= 0.10) & (df.quote_age_min <= 120)
df = df[ok & df.p_ensemble.notna()].copy().reset_index(drop=True)
df["p_market"] = df.mid
df["month"] = df.settle.dt.to_period("M").astype(str)
print(f"evaluation set: {len(df)} of {n0} matched events (valid pre-match book)")
print(df.level.value_counts().to_dict())

MODELS = ["p_elo", "p_elo_rank_markov", "p_logistic_full", "p_gbm", "p_mlp", "p_ensemble"]

# ------------------------------------------------------------ 1. forecast accuracy
for c in MODELS:
    df[c.replace("p_", "p_stack_")] = ev.rolling_stack(df, c)
STACK = [c.replace("p_", "p_stack_") for c in MODELS]
has_stack = df[STACK].notna().all(axis=1)
s_all = ev.score_table(df, ["p_market"] + MODELS)
s_stack = ev.score_table(df[has_stack], ["p_market"] + MODELS + STACK)
s_all.to_csv(OUT / "scores_all.csv", index=False)
s_stack.to_csv(OUT / "scores_stack_period.csv", index=False)
print("\n== Forecast accuracy, all events ==\n", s_all.round(4))
print(f"\n== Rolling market+model combination (months with >=600 earlier events; n={has_stack.sum()}) ==\n",
      s_stack.round(4))

# by segment
seg = []
df["liq"] = pd.qcut(df.vol_24h_pre.rank(method="first"), 3, labels=["low", "mid", "high"])
df["lvl_group"] = df.level.map({"G": "Grand Slam", "M": "Masters"}).fillna("ATP 250/500/other")
for col in ["lvl_group", "liq", "surface"]:
    for k, g in df.groupby(col, observed=True):
        t = ev.score_table(g, ["p_market", "p_ensemble", "p_elo"])
        t.insert(0, "segment", f"{col}={k}")
        seg.append(t)
seg = pd.concat(seg)
seg.to_csv(OUT / "scores_by_segment.csv", index=False)
print("\n== By segment ==\n", seg[["segment", "forecast", "n", "logloss", "dlogloss_vs_market", "ci_lo", "ci_hi"]].round(4))

# ------------------------------------------------------------ 2. does the model add information?
enc = pd.DataFrame([dict(model=c, **ev.encompassing(df, c)) for c in MODELS])
enc.to_csv(OUT / "encompassing.csv", index=False)
print("\n== Encompassing regression y ~ logit(market) + logit(model) (in-sample) ==\n", enc.round(4))

# which single features does the market under-price? y ~ logit(mid) + feature
from scipy.stats import chi2  # noqa: E402
rows = []
sign = np.where(df.yes_is_p1, 1.0, -1.0)  # orient antisymmetric features to the YES player
base = LogisticRegression(C=np.inf).fit(ev.logit(df.p_market)[:, None], df.y)
ll0 = -ev.logloss(base.predict_proba(ev.logit(df.p_market)[:, None])[:, 1], df.y).sum()
for f_ in ANTI:
    x = df[f_].astype(float).fillna(0).values * sign
    x = (x - x.mean()) / (x.std() + 1e-12)
    X = np.c_[ev.logit(df.p_market), x]
    lr = LogisticRegression(C=np.inf).fit(X, df.y)
    ll1 = -ev.logloss(lr.predict_proba(X)[:, 1], df.y).sum()
    stat = 2 * (ll1 - ll0)
    rows.append(dict(feature=f_, coef_per_sd=lr.coef_[0][1], lr_stat=stat, p_value=chi2.sf(stat, 1)))
fe = pd.DataFrame(rows).sort_values("p_value")
fe["bonferroni_sig"] = fe.p_value < 0.05 / len(fe)
fe.to_csv(OUT / "market_residual_features.csv", index=False)
print("\n== Single features vs market residual (in-sample, Bonferroni over", len(fe), "tests) ==\n", fe.head(12).round(4))

# calibration of the market itself (favourite-longshot bias)
df["mbin"] = pd.cut(df.p_market, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1])
cal = df.groupby("mbin", observed=True).agg(n=("y", "size"), mean_mid=("p_market", "mean"), win_rate=("y", "mean"),
                                            mean_model=("p_ensemble", "mean")).reset_index()
cal.to_csv(OUT / "market_calibration.csv", index=False)
print("\n== Market calibration ==\n", cal.round(3))

# ------------------------------------------------------------ 3. taker backtest at real quotes
tk = pd.concat([ev.taker_backtest(df, c) for c in ["p_elo", "p_gbm", "p_mlp", "p_ensemble"]] +
               [ev.taker_backtest(df[has_stack], c) for c in ["p_stack_ensemble", "p_stack_gbm"]])
tk.to_csv(OUT / "taker_backtest.csv", index=False)
print("\n== Taker backtest: 1 contract at Kalshi ask/bid, 7% fee formula, held to settlement ==\n", tk.round(4))

# ------------------------------------------------------------ 4. market-maker comparison on the real tape
candles = pd.read_pickle(ROOT / "M3/cache/candles_by_ticker.pkl")
# rolling stack coefficients (fit on months before each event's month) for the blended MM
coef = {}
for m in sorted(df.month.unique()):
    tr = df[df.month < m]
    if len(tr) >= 600:
        X = np.c_[ev.logit(tr.p_market), ev.logit(tr.p_ensemble)]
        lr = LogisticRegression(C=10.0).fit(X, tr.y)
        coef[m] = (lr.intercept_[0], *lr.coef_[0])
sig = lambda z: 1 / (1 + np.exp(-z))
mm_rows = []
sub = df[df.month.isin(coef)]
for r in sub.itertuples(index=False):
    g = candles.get(r.ticker)
    if g is None:
        continue
    g = g[(g.t > r.T - pd.Timedelta(hours=6)) & (g.t <= r.T)].reset_index(drop=True)
    if len(g) < 5:
        continue
    a0, bm, bx = coef[r.month]
    lm = ev.logit(r.p_ensemble)
    fairs = {
        "market": lambda mid: mid,
        "model": lambda mid, p=r.p_ensemble: p,
        "blend": lambda mid, a0=a0, bm=bm, bx=bx, lm=lm: float(sig(a0 + bm * ev.logit(mid) + bx * lm)),
    }
    for half in (0.01, 0.02, 0.03):
        for name, fn in fairs.items():
            res = ev.simulate_mm(g, r.y, fn, half=half)
            mm_rows.append(dict(event=r.event_ticker, month=r.month, half=half, mm=name, **res))
mmr = pd.DataFrame(mm_rows)
mmr.to_csv(OUT / "mm_per_event.csv", index=False)
summ = []
for (half, name), g in mmr.groupby(["half", "mm"]):
    m, lo, hi = ev.boot_ci(g.pnl)
    summ.append(dict(half=half, mm=name, n_events=len(g), mean_pnl=m, ci_lo=lo, ci_hi=hi,
                     fills=g.fills.mean(), volume=g.volume.mean(), abs_final_inv=g.final_inv.abs().mean()))
summ = pd.DataFrame(summ)
pair = []
for half, g in mmr.groupby("half"):
    w = g.pivot(index="event", columns="mm", values="pnl")
    for other in ("model", "blend"):
        m, lo, hi = ev.boot_ci(w[other] - w["market"])
        pair.append(dict(half=half, diff=f"{other} - market", mean=m, ci_lo=lo, ci_hi=hi,
                         share_better=(w[other] > w["market"]).mean()))
pair = pd.DataFrame(pair)
summ.to_csv(OUT / "mm_summary.csv", index=False)
pair.to_csv(OUT / "mm_paired.csv", index=False)
print("\n== Pre-match market making on Kalshi's real tape (last 6h before start), $ per event, size 10, |inv|<=100 ==\n",
      summ.round(3))
print("\n== Paired differences ==\n", pair.round(3))
