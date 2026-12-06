"""Explicit early drift trade at real Kalshi quotes: does betting on the model 24h out pay?

Entry at T-24h: if model - ask > th, buy YES at the ask; if bid - model > th, sell YES at the bid
(i.e. buy NO at 1 - bid). One contract. Taker fee 0.07*P*(1-P) on every leg.
Exits: (a) close at T-6h at the opposite side of the book (sell at bid / buy back at ask),
       (b) close at T, (c) hold to settlement.
Also reported: the frictionless version (mid-to-mid, no fees) to show the signal vs the costs.
Threshold is chosen on the training period (settled before 2026-03-01) and reported on test.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M3"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kalshi_bench import evaluate as ev  # noqa: E402

OUT = ROOT / "M3/results/drift_trade"
OUT.mkdir(parents=True, exist_ok=True)
SPLIT = pd.Timestamp("2026-03-01")
pd.set_option("display.width", 200)

df = pd.read_pickle(ROOT / "M3/cache/preds.pkl")
ok = (df.bid >= 0.01) & (df.ask <= 0.99) & (df.spread > 0) & (df.spread <= 0.10) & (df.quote_age_min <= 120)
df = df[ok & df.p_ensemble.notna()].reset_index(drop=True)
candles = pd.read_pickle(ROOT / "M3/cache/candles_by_ticker.pkl")


def book_at(g, t):
    q = g[(g.t <= t) & (g.t > t - pd.Timedelta(minutes=30))]
    q = q[(q.yes_bid_close >= 0.01) & (q.yes_ask_close <= 0.99) & (q.yes_ask_close > q.yes_bid_close)
          & (q.yes_ask_close - q.yes_bid_close <= 0.10)]
    if q.empty:
        return np.nan, np.nan
    return q.yes_bid_close.iloc[-1], q.yes_ask_close.iloc[-1]


rows = []
for r in df.itertuples(index=False):
    g = candles.get(r.ticker)
    if g is None:
        continue
    b24, a24 = book_at(g, r.T - pd.Timedelta(hours=24))
    b6, a6 = book_at(g, r.T - pd.Timedelta(hours=6))
    if np.isnan(b24) or np.isnan(b6):
        continue
    rows.append(dict(event=r.event_ticker, settle=r.settle, y=r.y, p=r.p_ensemble,
                     b24=b24, a24=a24, b6=b6, a6=a6, bT=r.bid, aT=r.ask))
d = pd.DataFrame(rows)
d["period"] = np.where(d.settle < SPLIT, "train", "test")
d["m24"], d["m6"], d["mT"] = (d.b24 + d.a24) / 2, (d.b6 + d.a6) / 2, (d.bT + d.aT) / 2
print(f"events with a book at T-24h and T-6h: {len(d)} (train {int((d.period=='train').sum())}, "
      f"test {int((d.period=='test').sum())}); median spread at T-24h {(d.a24-d.b24).median()*100:.0f}c")

fee = ev.kalshi_fee


def trade(d, th):
    long_ = (d.p - d.a24) > th
    short = (d.b24 - d.p) > th
    side = np.where(long_, 1, np.where(short, -1, 0))
    entry = np.where(long_, d.a24, d.b24)
    res = {}
    for ex, (bx, ax) in {"exit_T-6h": ("b6", "a6"), "exit_T": ("bT", "aT")}.items():
        exitp = np.where(side == 1, d[bx], d[ax])
        res[ex] = side * (exitp - entry) - fee(entry) - fee(exitp)
    res["hold_to_settle"] = side * (d.y - entry) - fee(entry)
    res["frictionless_mid_T-6h"] = side * (d.m6 - d.m24)
    res["frictionless_mid_T"] = side * (d.mT - d.m24)
    return side, res


rows = []
for th in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10):
    for per in ("train", "test"):
        s = d[d.period == per]
        side, res = trade(s, th)
        tr = side != 0
        for k, v in res.items():
            x = np.asarray(v)[tr]
            if len(x) < 10:
                continue
            m, lo, hi = ev.boot_ci(x)
            rows.append(dict(threshold=th, period=per, exit=k, n_trades=int(tr.sum()),
                             pnl_cents=100 * m, ci_lo=100 * lo, ci_hi=100 * hi))
t = pd.DataFrame(rows)
t.to_csv(OUT / "drift_trade_grid.csv", index=False)
best = (t[(t.period == "train") & ~t.exit.str.startswith("frictionless")]
        .sort_values("pnl_cents").groupby("exit").tail(1)[["exit", "threshold"]])
head = t[(t.period == "test")].merge(best, on=["exit", "threshold"])
fr = t[(t.period == "test") & t.exit.str.startswith("frictionless")]
head.to_csv(OUT / "drift_trade_headline.csv", index=False)
print("\n== Threshold chosen on train; TEST period, cents per contract (95% CI) ==\n",
      head.round(2).to_string(index=False))
print("\n== Frictionless (mid-to-mid, no fees), test period: the signal before costs ==\n",
      fr.round(2).to_string(index=False))
print("\n== Full grid ==\n", t.round(2).to_string(index=False))
