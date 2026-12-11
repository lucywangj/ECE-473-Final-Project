"""WS12 step 3: when does Kalshi ATP volume trade, and what does the model earn as a taker at each time?

* Volume share by window relative to T (= estimated start - 15 min): > 24 h before, T-24h -> T-6h (the
  maker window), T-6h -> T, and in play (after T). Kalshi's 1-minute candles, the event's M3 ticker.
* Taker at T-24h, T-6h and T: buy YES at the ask if p - ask - fee(ask) > theta, or NO at 1 - bid if
  (1 - p) - (1 - bid) - fee(1 - bid) > theta; 1 contract, held to settlement; fee 0.07 P (1 - P). Same model
  (p_ensemble), same events and period as the ws3/ws12 maker result (test: settled 2026-03-01 on).

    python M3/ws12_mm_general/windows.py      # -> results/windows_*.csv, results/windows_log.txt
"""
from pathlib import Path
import importlib.util
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("ws3_mmsim", ROOT / "M3/ws3_mm/mmsim.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
sys.path.insert(0, str(ROOT / "M3"))
from kalshi_bench import kalshi  # noqa: E402

OUT = HERE / "results"
RNG = np.random.default_rng(0)
DECISIONS = {"T-24h": 24, "T-6h": 6, "T (just before the match)": 0}
THETAS = [0.0, 0.02, 0.04]


def quote_asof(g, t, max_age_min=120):
    q = g[(g.t <= t) & (g.yes_bid_close >= 0.01) & (g.yes_ask_close <= 0.99) & (g.yes_ask_close > g.yes_bid_close)]
    if q.empty or (t - q.t.iat[-1]) > pd.Timedelta(minutes=max_age_min):
        return np.nan, np.nan
    return q.yes_bid_close.iat[-1], q.yes_ask_close.iat[-1]


def boot(x, B=4000):
    x = np.asarray(x)
    bs = [x[RNG.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    OUT.mkdir(exist_ok=True)
    df, _ = M.load_events()
    candles = kalshi.load_candles(df.ticker)
    vol, quotes = [], []
    for r in df.itertuples(index=False):
        g = candles.get(r.ticker)
        if g is None:
            continue
        h = (r.T - g.t) / pd.Timedelta(hours=1)  # hours before T (negative = in play)
        v = g.volume.fillna(0)
        vol.append(dict(period=r.period, total=v.sum(), early_gt24=v[h > 24].sum(), maker_24_6=v[(h <= 24) & (h > 6)].sum(),
                        late_6_0=v[(h <= 6) & (h > 0)].sum(), inplay=v[h <= 0].sum()))
        rec = dict(event=r.event_ticker, period=r.period, y=r.y, p=r.p_ensemble)
        for lab, hrs in DECISIONS.items():
            rec[lab] = quote_asof(g, r.T - pd.Timedelta(hours=hrs))
        quotes.append(rec)
    V = pd.DataFrame(vol)
    Q = pd.DataFrame(quotes)
    log = open(OUT / "windows_log.txt", "w", encoding="utf-8")

    def say(*a):
        print(*a)
        print(*a, file=log, flush=True)

    rows = []
    for per in ["all", "test"]:
        v = V if per == "all" else V[V.period == "test"]
        tot = v.total.sum()
        for c, lab in [("early_gt24", "> 24 h before the match"), ("maker_24_6", "T-24h -> T-6h (maker window)"),
                       ("late_6_0", "T-6h -> T (last 6 h)"), ("inplay", "in play (after T)")]:
            rows.append(dict(period=per, window=lab, contracts=v[c].sum(), share_of_volume=v[c].sum() / tot))
    vt = pd.DataFrame(rows)
    vt.to_csv(OUT / "windows_volume.csv", index=False)
    say(f"events with candles: {len(V)} (test {int((V.period == 'test').sum())})")
    say("\n== share of all contracts traded, by time relative to the match start")
    say(vt.round(4).to_string(index=False))

    rows = []
    q = Q[Q.period == "test"]
    for lab in DECISIONS:
        bid = np.array([x[0] for x in q[lab]])
        ask = np.array([x[1] for x in q[lab]])
        ok = ~np.isnan(bid)
        p, y = q.p.to_numpy()[ok], q.y.to_numpy(float)[ok]
        b, a = bid[ok], ask[ok]
        for th in THETAS:
            ey, en = p - a - M.fee(a, M.TAKER), (1 - p) - (1 - b) - M.fee(1 - b, M.TAKER)
            by = (ey > th) & (ey >= en)
            bn = (en > th) & ~by
            prof = np.where(by, y - a - M.fee(a, M.TAKER), np.nan)
            prof = np.where(bn, (1 - y) - (1 - b) - M.fee(1 - b, M.TAKER), prof)
            pr = prof[~np.isnan(prof)]
            lo, hi = boot(pr) if len(pr) else (np.nan, np.nan)
            rows.append(dict(decision_time=lab, theta=th, events_quoted=int(ok.sum()), bets=len(pr),
                             cents_per_contract=100 * pr.mean() if len(pr) else np.nan, ci_lo=100 * lo, ci_hi=100 * hi,
                             win_rate=(pr > 0).mean() if len(pr) else np.nan))
    tk = pd.DataFrame(rows)
    tk.to_csv(OUT / "windows_taker.csv", index=False)
    say("\n== taker with our model at each decision time (test period, 1 contract, real bid/ask + fee, held to settlement)")
    say(tk.round(3).to_string(index=False))
    log.close()


if __name__ == "__main__":
    main()
