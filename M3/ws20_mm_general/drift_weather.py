"""WS20 step 1: is the ws3 mechanism tennis-specific? Simulator-free drift check on Kalshi temperature markets.

ws3 found that early Kalshi tennis prices drift toward our public-data model (slope 0.34, T-24h -> T-6h),
and that this is what makes a model filter profitable for a slow market maker. Here: do Kalshi weather
bucket prices drift toward the ws14/ws17 agents' forecasts after the agents' decision time T?

    mid(T + h) - mid(T) = slope * (p_model - mid(T))      (no intercept; CI: bootstrap over events)

    python M3/ws20_mm_general/drift_weather.py   # -> results/drift_weather.csv, results/drift_log.txt
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data/kalshi_ws6"
OUT = HERE / "results"
RNG = np.random.default_rng(0)
HORIZONS = [1, 3, 6, 12]
MODELS = {  # one prediction per ticker: each series belongs to one primary agent
    "ws17 agents (NWP + MOS + live obs)": ROOT / "M3/ws17_fresh/results",
    "ws14 agents (NWP only)": ROOT / "M3/ws14_agent/results",
}


def load_preds(folder):
    return pd.concat([pd.read_csv(folder / f"preds_agent_{i}.csv") for i in range(1, 7)]).drop_duplicates("ticker").set_index("ticker").p


def candles(series, ticker):
    f = DATA / "candles" / series / f"{ticker}.json"
    if not f.exists():
        return None
    c = json.loads(f.read_text())
    if not c:
        return None
    return pd.DataFrame({"t": pd.to_datetime([x["end_period_ts"] for x in c], unit="s", utc=True),
                         "bid": [float(x["yes_bid"]["close"]) if x["yes_bid"].get("close") else np.nan for x in c],
                         "ask": [float(x["yes_ask"]["close"]) if x["yes_ask"].get("close") else np.nan for x in c]})


def asof(g, t):
    """mid of the last valid hourly quote at or before t (same validity rule as ws3)."""
    g = g[(g.t <= t) & (g.bid >= 0.01) & (g.ask <= 0.99) & (g.ask > g.bid)]
    return np.nan if g.empty else 0.5 * (g.bid.iat[-1] + g.ask.iat[-1])


def slope(x, y, clusters, B=2000):
    x, y = np.asarray(x), np.asarray(y)
    est = (x @ y) / (x @ x)
    u, inv = np.unique(clusters, return_inverse=True)
    idx = [np.flatnonzero(inv == k) for k in range(len(u))]
    bs = []
    for _ in range(B):
        ii = np.concatenate([idx[k] for k in RNG.integers(0, len(u), len(u))])
        bs.append((x[ii] @ y[ii]) / (x[ii] @ x[ii]))
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b = pd.read_csv(DATA / "built_ws17/test_inputs/buckets.csv")
    b["T"] = pd.to_datetime(b.T_utc, utc=True)
    scan = pd.read_csv(ROOT / "M3/ws14_agent/results/series_scan.csv").set_index("series").median_contracts_per_event
    b["thin"] = b.series.map(scan).fillna(0) < 10_000
    rows = []
    for r in b.itertuples(index=False):
        g = candles(r.series, r.ticker)
        if g is None:
            continue
        rec = dict(ticker=r.ticker, event=r.event_ticker, series=r.series, kind=r.kind, thin=r.thin, mT=asof(g, r.T))
        # price-only placebo: mean of the hourly valid mids over the 6 h before T (no weather information)
        w = g[(g.t > r.T - pd.Timedelta(hours=6)) & (g.t <= r.T) & (g.bid >= 0.01) & (g.ask <= 0.99) & (g.ask > g.bid)]
        rec["past6"] = (0.5 * (w.bid + w.ask)).mean() if len(w) else np.nan
        for h in HORIZONS:
            rec[f"m{h}"] = asof(g, r.T + pd.Timedelta(hours=h))
        rows.append(rec)
    d = pd.DataFrame(rows)
    d = d[d.mT.between(0.03, 0.97)]
    log = open(OUT / "drift_log.txt", "w", encoding="utf-8")

    def say(*a):
        print(*a)
        print(*a, file=log, flush=True)

    say(f"markets with a valid quote at T (mid 0.03-0.97): {len(d)} in {d.event.nunique()} events, "
        f"{d.series.nunique()} series; thin {d.thin.mean():.0%}")
    out = []
    for name, folder in MODELS.items():
        p = load_preds(folder)
        dd = d.assign(p=d.ticker.map(p)).dropna(subset=["p"])
        for h in HORIZONS:
            for seg, m in [("all", dd.index == dd.index), ("thin", dd.thin), ("liquid", ~dd.thin),
                           ("highs", dd.kind == "high"), ("lows", dd.kind == "low")]:
                s = dd[m & dd[f"m{h}"].notna()]
                if len(s) < 200:
                    continue
                est, lo, hi = slope(s.p - s.mT, s[f"m{h}"] - s.mT, s.event.to_numpy())
                out.append(dict(model=name, horizon_h=h, segment=seg, n=len(s), n_events=s.event.nunique(),
                                slope=est, ci_lo=lo, ci_hi=hi, mean_abs_gap=(s.p - s.mT).abs().mean()))
    # placebo and both together: does the forecast predict drift beyond what the price's own recent path does?
    p9 = load_preds(MODELS["ws17 agents (NWP + MOS + live obs)"])
    dd = d.assign(p=d.ticker.map(p9)).dropna(subset=["p", "past6"])
    for h in HORIZONS:
        s = dd[dd[f"m{h}"].notna()]
        est, lo, hi = slope(s.past6 - s.mT, s[f"m{h}"] - s.mT, s.event.to_numpy())
        out.append(dict(model="placebo: mean mid over the previous 6 h", horizon_h=h, segment="all", n=len(s),
                        n_events=s.event.nunique(), slope=est, ci_lo=lo, ci_hi=hi, mean_abs_gap=(s.past6 - s.mT).abs().mean()))
        # joint: forecast gap and placebo gap together (forecast coefficient, bootstrap over events)
        X = np.column_stack([s.p - s.mT, s.past6 - s.mT])
        yv = (s[f"m{h}"] - s.mT).to_numpy()
        est2 = np.linalg.lstsq(X, yv, rcond=None)[0]
        u, inv = np.unique(s.event.to_numpy(), return_inverse=True)
        idx = [np.flatnonzero(inv == k) for k in range(len(u))]
        bs = []
        for _ in range(2000):
            ii = np.concatenate([idx[k] for k in RNG.integers(0, len(u), len(u))])
            bs.append(np.linalg.lstsq(X[ii], yv[ii], rcond=None)[0])
        bs = np.array(bs)
        out.append(dict(model="ws17 agents, controlling for the placebo", horizon_h=h, segment="all", n=len(s),
                        n_events=s.event.nunique(), slope=est2[0], ci_lo=np.percentile(bs[:, 0], 2.5),
                        ci_hi=np.percentile(bs[:, 0], 97.5), mean_abs_gap=np.nan))
    out = pd.DataFrame(out)
    out.to_csv(OUT / "drift_weather.csv", index=False)
    say("\nslope of mid(T+h) - mid(T) on p_model - mid(T)  (tennis, ws3: 0.34 [0.26, 0.42] over 18 h)")
    say(out.round(3).to_string(index=False))
    log.close()


if __name__ == "__main__":
    main()
