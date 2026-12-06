"""Independent check of the early-window result: does (model - mid) at T-24h predict the
mid's drift to T-6h and to T? OLS slope with event bootstrap CI, per period, and by
liquidity / spread bucket. Also: does (model - mid_T) predict y - mid_T (late, through the match)?"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmsim as M  # noqa: E402

with open(M.CACHE / "events.pkl", "rb") as f:
    df, coef, prep = pickle.load(f)
candles = pd.read_pickle(M.ROOT / "M3/cache/candles_by_ticker.pkl")


def asof(g, t):
    g = g[(g.t <= t) & (g.yes_bid_close >= 0.01) & (g.yes_ask_close <= 0.99) & (g.yes_ask_close > g.yes_bid_close)]
    if len(g) == 0:
        return np.nan, np.nan
    r = g.iloc[-1]
    return 0.5 * (r.yes_bid_close + r.yes_ask_close), r.yes_ask_close - r.yes_bid_close


rows = []
for r in df.itertuples(index=False):
    g = candles[r.ticker]
    m24, s24 = asof(g, r.T - pd.Timedelta(hours=24))
    m12, s12 = asof(g, r.T - pd.Timedelta(hours=12))
    m6, _ = asof(g, r.T - pd.Timedelta(hours=6))
    m0, _ = asof(g, r.T)
    rows.append(dict(event_ticker=r.event_ticker, period=r.period, liq=r.liq_tercile, p=r.p_ensemble, y=r.y,
                     m24=m24, s24=s24, m12=m12, s12=s12, m6=m6, mT=m0))
d = pd.DataFrame(rows)


def slope(x, y, n=2000, seed=0):
    x, y = np.asarray(x), np.asarray(y)
    rng = np.random.default_rng(seed)
    b = (x * y).sum() / (x * x).sum()  # no intercept: drift should be 0 when model == mid
    idx = rng.integers(0, len(x), (n, len(x)))
    bb = (x[idx] * y[idx]).sum(1) / (x[idx] ** 2).sum(1)
    return b, np.percentile(bb, 2.5), np.percentile(bb, 97.5), len(x)


out = []
for start in ("m24", "m12"):
    for end in ("m6", "mT"):
        for per in ("train", "test"):
            for liq in ("all", "low", "mid", "high"):
                s = d[(d.period == per) & d[start].notna() & d[end].notna()]
                if liq != "all":
                    s = s[s.liq == liq]
                b, lo, hi, n = slope(s.p - s[start], s[end] - s[start])
                out.append(dict(start=start, end=end, period=per, liq=liq, n=n, slope=b, lo=lo, hi=hi,
                                med_spread=s[start.replace("m", "s")].median() if start.replace("m", "s") in s else np.nan))
for per in ("train", "test"):
    s = d[(d.period == per) & d.mT.notna()]
    b, lo, hi, n = slope(s.p - s.mT, s.y - s.mT)
    out.append(dict(start="mT", end="y", period=per, liq="all", n=n, slope=b, lo=lo, hi=hi))
out = pd.DataFrame(out)
out.to_csv(M.ROOT / "M3/ws3_mm/results/drift_check.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(3).to_string(index=False))

# leakage guard: features such as the previous match at this event are only known once that
# match ends. Repeat the T-24h test on events where neither player had played at this event yet.
pre = pd.read_pickle(M.ROOT / "M3/cache/preds.pkl").set_index("event_ticker")
d["first_at_event"] = ((pre.loc[d.event_ticker, "ev_matches_1"].values == 0)
                       & (pre.loc[d.event_ticker, "ev_matches_2"].values == 0))
rows = []
for fa in (True, False):
    for per in ("train", "test"):
        s = d[(d.period == per) & (d.first_at_event == fa) & d.m24.notna() & d.m6.notna()]
        b, lo, hi, n = slope(s.p - s.m24, s.m6 - s.m24)
        rows.append(dict(first_match_at_event=fa, period=per, n=n, slope_m24_to_m6=b, lo=lo, hi=hi))
fa = pd.DataFrame(rows)
fa.to_csv(M.ROOT / "M3/ws3_mm/results/drift_check_first_match.csv", index=False)
print(fa.round(3).to_string(index=False))
