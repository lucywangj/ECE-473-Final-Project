"""(a) Market vs model accuracy by time before the match; (b) in-play over/under-reaction.

(a) mid at T-24h, T-6h, T-1h, T, for events with a valid quote at every horizon.
(b) at in-play times start+10..start+90 min (start = T + 15 min), regress the outcome on
    logit(mid_t) and the 5-minute change in logit(mid). Under efficiency the change has
    zero coefficient; negative = overreaction (fade moves), positive = underreaction.
    Clustered (by event) bootstrap CI. Then a fade-the-move taker test at real quotes.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M3"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from kalshi_bench import evaluate as ev  # noqa: E402

OUT = ROOT / "M3/results"
pd.set_option("display.width", 200)
df = pd.read_pickle(ROOT / "M3/cache/preds.pkl")
candles = pd.read_pickle(ROOT / "M3/cache/candles_by_ticker.pkl")


def book_at(g, t):
    q = g[(g.t <= t) & (g.t > t - pd.Timedelta(minutes=30))]
    q = q[(q.yes_bid_close >= 0.01) & (q.yes_ask_close <= 0.99) & (q.yes_ask_close > q.yes_bid_close)]
    if q.empty:
        return np.nan, np.nan
    r = q.iloc[-1]
    return r.yes_bid_close, r.yes_ask_close


# ---------------------------------------------------------------- (a) horizons
H = {"T-24h": 24 * 60, "T-6h": 360, "T-1h": 60, "T": 0}
rows = []
for r in df.itertuples(index=False):
    g = candles.get(r.ticker)
    if g is None:
        continue
    rec = dict(event=r.event_ticker, y=r.y, p_ensemble=r.p_ensemble, p_elo=r.p_elo)
    for k, m in H.items():
        b, a = book_at(g, r.T - pd.Timedelta(minutes=m))
        rec[k] = (b + a) / 2 if a - b <= 0.10 else np.nan
    rows.append(rec)
hz = pd.DataFrame(rows).dropna()
res = []
for k in H:
    d_ll = ev.logloss(hz.p_ensemble, hz.y) - ev.logloss(hz[k], hz.y)
    m, lo, hi = ev.boot_ci(d_ll)
    res.append(dict(horizon=k, n=len(hz), market_logloss=ev.logloss(hz[k], hz.y).mean(),
                    model_minus_market=m, ci_lo=lo, ci_hi=hi))
res = pd.DataFrame(res)
res.to_csv(OUT / "horizon_scores.csv", index=False)
print("== Market vs model by time before start (same events at every horizon) ==\n", res.round(4))
print("model logloss", ev.logloss(hz.p_ensemble, hz.y).mean().round(4))

# ---------------------------------------------------------------- (b) in-play
obs = []
for r in df.itertuples(index=False):
    g = candles.get(r.ticker)
    if g is None:
        continue
    start = r.T + pd.Timedelta(minutes=15)
    for k in range(10, 100, 10):
        t = start + pd.Timedelta(minutes=k)
        if t > r.settle - pd.Timedelta(minutes=10):
            break
        b, a = book_at(g, t)
        b0, a0 = book_at(g, t - pd.Timedelta(minutes=5))
        if np.isnan(b) or np.isnan(b0) or a - b > 0.06:
            continue
        obs.append(dict(event=r.event_ticker, k=k, y=r.y, bid=b, ask=a, mid=(a + b) / 2, mid0=(a0 + b0) / 2))
ip = pd.DataFrame(obs)
ip["x"] = ev.logit(ip.mid)
ip["dx"] = ip.x - ev.logit(ip.mid0)


def fit(d):
    return LogisticRegression(C=np.inf).fit(d[["x", "dx"]], d.y).coef_[0]


coef = fit(ip)
events = ip.event.unique()
rng = np.random.default_rng(0)
grp = {e: g for e, g in ip.groupby("event")}
bs = []
for _ in range(300):
    pick = rng.choice(events, len(events))
    bs.append(fit(pd.concat([grp[e] for e in pick])))
bs = np.array(bs)
print(f"\n== In-play: y ~ logit(mid) + 5-min change, {len(ip)} snapshots from {len(events)} events ==")
print(f"coef logit(mid) {coef[0]:.3f} [{np.percentile(bs[:,0],2.5):.3f}, {np.percentile(bs[:,0],97.5):.3f}]")
print(f"coef change     {coef[1]:.3f} [{np.percentile(bs[:,1],2.5):.3f}, {np.percentile(bs[:,1],97.5):.3f}]")
pd.DataFrame([dict(n_snapshots=len(ip), n_events=len(events), b_mid=coef[0],
                   b_mid_lo=np.percentile(bs[:, 0], 2.5), b_mid_hi=np.percentile(bs[:, 0], 97.5),
                   b_change=coef[1], b_change_lo=np.percentile(bs[:, 1], 2.5),
                   b_change_hi=np.percentile(bs[:, 1], 97.5))]).to_csv(OUT / "inplay_reaction.csv", index=False)

# in-play calibration
ip["bin"] = pd.cut(ip.mid, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1])
print(ip.groupby("bin", observed=True).agg(n=("y", "size"), mid=("mid", "mean"), win=("y", "mean")).round(3))

# fade/follow test: first qualifying snapshot per event, trade against (or with) a big move
rows = []
for th in (0.3, 0.5, 0.8):
    for mode in ("fade", "follow"):
        s = ip[ip.dx.abs() > th].groupby("event").head(1)
        up = s.dx > 0
        buy_yes = (~up) if mode == "fade" else up
        pnl = np.where(buy_yes, s.y - s.ask - ev.kalshi_fee(s.ask), (1 - s.y) - (1 - s.bid) - ev.kalshi_fee(s.bid))
        m, lo, hi = ev.boot_ci(pnl) if len(pnl) > 5 else (np.nan,) * 3
        rows.append(dict(threshold_logit=th, mode=mode, n=len(s), pnl_per_contract=m, ci_lo=lo, ci_hi=hi))
fd = pd.DataFrame(rows)
fd.to_csv(OUT / "inplay_fade_follow.csv", index=False)
print("\n== In-play fade/follow a 5-minute move (1 contract at real quotes, with fees) ==\n", fd.round(4))
