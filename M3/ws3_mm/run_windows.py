"""Robustness of the early market-making edge to where the time windows are drawn.

Fixed in advance, never re-tuned per window: the two early-window strategies ws3 selected on its
training period (settled before 2026-03-01):
  baseline : mid|h3|sk0.05|inv100          (quote around the Kalshi mid)
  filter   : mid|h2|sk0.05|inv100|d0.04-pull (same, but pull the side the model says is >4c mispriced)
Windows (hours before T): 48-24, 24-12, 12-6, 6-2, 2-0. Base fill model, no maker fee, inventory
held to settlement. Also: the mid's drift toward the model over each window,
slope of (mid_end - mid_start) on (model - mid_start), no intercept.
"""
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mmsim as M  # noqa: E402

ROOT = M.ROOT
OUT = HERE / "results"
WINS = {"48-24h": (48.0, 24.0), "24-12h": (24.0, 12.0), "12-6h": (12.0, 6.0), "6-2h": (6.0, 2.0), "2-0h": (2.0, 0.0)}
grid = {s["name"]: s for s in M.strategy_grid()}
STRATS = {"baseline": grid["mid|h3|sk0.05|inv100"], "filter": grid["mid|h2|sk0.05|inv100|d0.04-pull"]}

with open(M.CACHE / "events.pkl", "rb") as f:
    edf, coef, _ = pickle.load(f)
candles = pd.read_pickle(ROOT / "M3/cache/candles_by_ticker.pkl")
M.WINDOWS.update(WINS)

rows, drift = [], []
for r in edf.itertuples(index=False):
    g = candles.get(r.ticker)
    if g is None:
        continue
    row = r._asdict()
    for w in WINS:
        e = M.prep_event(g, r.T, w)
        if e is None:
            continue
        # drift: mid at window start (as of start) vs mid at window end
        h0 = WINS[w][0]
        k0 = (np.searchsorted(e["tm"], np.datetime64(r.T - pd.Timedelta(hours=h0)), side="right") - 1
              if "tm" in e else -1)
        if k0 >= 0:
            m0 = e["mm"][k0] / 100
            drift.append(dict(event=r.event_ticker, period=r.period, window=w,
                              x=r.p_ensemble - m0, dy=e["end_mid"] / 100 - m0))
        if e["n"] == 0:
            for lab in STRATS:
                rows.append(dict(event=r.event_ticker, period=r.period, window=w, strategy=lab, pnl=0.0, fills=0))
            continue
        for lab, s in STRATS.items():
            fair, hb, ha = M.quote_params(e, row, s)
            fills = M.simulate(e, fair, hb, ha, skew=s["skew"], max_inv=s["max_inv"])
            o, _ = M.summarize(e, fills, r.y)
            rows.append(dict(event=r.event_ticker, period=r.period, window=w, strategy=lab,
                             pnl=o["pnl"], fills=o["n_fills"]))
mm = pd.DataFrame(rows)
mm.to_csv(OUT / "windows_per_event.csv.gz", index=False)


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


res = []
for per in ("all", "test"):
    for w in WINS:
        g = mm[(mm.window == w) & ((mm.period == per) if per != "all" else True)]
        piv = g.pivot_table(index="event", columns="strategy", values="pnl").dropna()
        if piv.empty:
            continue
        hrs = WINS[w][0] - WINS[w][1]
        mb, lb, hb_ = boot(piv.baseline)
        mf, lf, hf = boot(piv["filter"])
        md, ld, hd = boot(piv["filter"] - piv.baseline)
        res.append(dict(period=per, window=w, hours=hrs, n_events=len(piv),
                        baseline=mb, baseline_lo=lb, baseline_hi=hb_, filter=mf, filter_lo=lf, filter_hi=hf,
                        filter_minus_baseline=md, diff_lo=ld, diff_hi=hd, diff_per_hour=md / hrs))
res = pd.DataFrame(res)
res.to_csv(OUT / "windows_summary.csv", index=False)

d = pd.DataFrame(drift)
dr = []
for per in ("all", "test"):
    for w in WINS:
        s = d[(d.window == w) & ((d.period == per) if per != "all" else True)]
        x, y = s.x.values, s.dy.values
        b = (x * y).sum() / (x * x).sum()
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(x), (2000, len(x)))
        bb = (x[idx] * y[idx]).sum(1) / (x[idx] ** 2).sum(1)
        dr.append(dict(period=per, window=w, n=len(x), drift_slope=b,
                       lo=np.percentile(bb, 2.5), hi=np.percentile(bb, 97.5)))
dr = pd.DataFrame(dr)
dr.to_csv(OUT / "windows_drift.csv", index=False)
pd.set_option("display.width", 220)
print("== $ per event, strategies fixed in advance (95% CI) ==\n",
      res[["period", "window", "n_events", "baseline", "filter", "filter_minus_baseline", "diff_lo", "diff_hi",
           "diff_per_hour"]].round(3).to_string(index=False))
print("\n== Drift of Kalshi's mid toward the model over each window ==\n", dr.round(3).to_string(index=False))
