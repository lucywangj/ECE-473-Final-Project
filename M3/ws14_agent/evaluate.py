"""Score agent models and comparators against the Kalshi mid on the test period (PROTOCOL.md).

    python M3/ws14_agent/evaluate.py   -> results/*.csv, results/evaluate_log.txt
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import DATA, HERE, TEST_END, TEST_START

R = HERE / "results"
BUILT = DATA / "built"
CLIP = (0.01, 0.99)
THETAS = [0.02, 0.03, 0.05, 0.08, 0.10, 0.15]
COMMON_START = "2026-10-09"  # first test date with prices for every series (PROTOCOL.md)
rng = np.random.default_rng(0)


def ll(p, y):
    p = np.clip(p, *CLIP)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def logit(p):
    p = np.clip(p, *CLIP)
    return np.log(p / (1 - p))


def cluster_ci(x, ev, n=2000):
    """Mean of x with a 95% CI from resampling events (clusters)."""
    df = pd.DataFrame({"x": x, "e": ev}).groupby("e").x.agg(["sum", "size"])
    s, c = df["sum"].values, df["size"].values
    idx = rng.integers(0, len(s), (n, len(s)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), np.quantile(boots, 0.025), np.quantile(boots, 0.975)


def fee(p):
    return 0.07 * p * (1 - p)


def taker(p, bid, ask, y, theta):
    """Per-market P&L of one contract: buy YES if p - ask > theta, buy NO if bid - p > theta."""
    buy_yes = p - ask > theta
    buy_no = (bid - p > theta) & ~buy_yes
    pnl = np.where(buy_yes, y - ask - fee(ask), 0.0) + np.where(buy_no, (1 - y) - (1 - bid) - fee(bid), 0.0)
    cost = np.where(buy_yes, ask, 0.0) + np.where(buy_no, 1 - bid, 0.0)
    return pnl, buy_yes | buy_no, cost


def calib(p, y):
    lr = LogisticRegression(C=1e6).fit(logit(p).reshape(-1, 1), y)
    pc = np.clip(p, *CLIP)
    bins = np.minimum((pc * 10).astype(int), 9)
    ece = sum(abs(pc[bins == k].mean() - y[bins == k].mean()) * (bins == k).mean() for k in range(10) if (bins == k).any())
    return lr.coef_[0, 0], lr.intercept_[0], ece


def load():
    a = json.load(open(R / "assignment.json"))
    b = pd.read_csv(BUILT / "buckets.csv")
    b = b[(b.date >= TEST_START) & (b.date <= TEST_END)].copy()
    b["y"] = (b.result == "yes").astype(int)
    b["mid"] = (b.bid + b.ask) / 2
    b["thin"] = b.series.map(a["thin"])
    parts = []
    for g in (g for g in a["groups"] if g.startswith("agent_")):
        p = pd.read_csv(R / f"preds_{g}.csv")
        parts.append(p[p.ticker.isin(b[b.series.isin(a["groups"][g])].ticker)].assign(agent=g))
    ag = pd.concat(parts).set_index("ticker")
    b["agent"] = b.ticker.map(ag.p)
    b["agent_id"] = b.ticker.map(ag.agent)
    for name in ("simple", "recal", "replicate_1", "replicate_2"):
        f = R / f"preds_{name}.csv"
        if f.exists():
            b[name] = b.ticker.map(pd.read_csv(f).set_index("ticker").p)
    ev_vol = b.groupby("event_ticker").volume.sum()  # stratification only, never a model input
    b["vol_tercile"] = b.event_ticker.map(pd.qcut(ev_vol, 3, labels=["low", "mid", "high"])).astype(str)
    return b, a


def score_table(d, cols, label):
    rows = []
    base = ll(d.mid.values, d.y.values)
    for c in cols:
        m = d[c].notna().values
        if m.sum() < 20:
            continue
        x = ll(d[c].values[m], d.y.values[m]) - base[m]
        mean, lo, hi = cluster_ci(x, d.event_ticker.values[m])
        slope, icpt, ece = calib(d[c].values[m], d.y.values[m])
        rows.append({"sample": label, "forecast": c, "markets": int(m.sum()), "events": d.event_ticker[m].nunique(),
                     "logloss": ll(d[c].values[m], d.y.values[m]).mean(), "mid_logloss": base[m].mean(),
                     "delta_vs_mid": mean, "ci_lo": lo, "ci_hi": hi,
                     "brier": ((np.clip(d[c].values[m], *CLIP) - d.y.values[m]) ** 2).mean(),
                     "calib_slope": slope, "calib_icpt": icpt, "ece": ece})
    return rows


def trade_table(d, cols, label):
    rows = []
    for c in cols:
        m = d[c].notna().values
        for th in THETAS:
            pnl, traded, cost = taker(d[c].values[m], d.bid.values[m], d.ask.values[m], d.y.values[m], th)
            if traded.sum() < 10:
                continue
            ev = d.event_ticker.values[m][traded]
            mean, lo, hi = cluster_ci(pnl[traded], ev)
            rows.append({"sample": label, "forecast": c, "theta": th, "trades": int(traded.sum()),
                         "events": len(set(ev)), "pnl_per_contract": mean, "ci_lo": lo, "ci_hi": hi,
                         "roi": pnl[traded].sum() / cost[traded].sum(), "total_pnl": pnl[traded].sum()})
    return rows


def rolling_stack(d):
    """Month m predicted from sigmoid(a + b*logit(mid) + c*logit(agent)) fit on test months before m."""
    d = d[d.agent.notna()].copy()
    d["month"] = d.date.str[:7]
    X = lambda z: np.c_[logit(z.mid.values), logit(z.agent.values)]
    out, coefs = [], []
    for mth in sorted(d.month.unique())[1:]:
        tr, te = d[d.month < mth], d[d.month == mth]
        lr = LogisticRegression(C=1e6).fit(X(tr), tr.y)
        coefs.append((mth, *lr.coef_[0].round(3)))
        out.append(te.assign(p_stack=lr.predict_proba(X(te))[:, 1]))
    return pd.concat(out), coefs


def main():
    b, a = load()
    valid = b.bid.notna() & b.ask.notna() & (b.ask - b.bid <= 0.10) & (b.ask >= b.bid)
    log = []

    def p(*s):
        log.append(" ".join(map(str, s)))
        print(*s, flush=True)

    p(f"test buckets {len(b)}, valid quote at T {valid.sum()} ({valid.mean():.1%}); "
      f"events {b.event_ticker.nunique()} -> {b[valid].event_ticker.nunique()}")
    p("valid share thin / liquid:", valid[b.thin].mean().round(3), valid[~b.thin].mean().round(3))
    p("agent coverage on valid:", b[valid].agent.notna().mean().round(4))
    d = b[valid].copy()
    cols = [c for c in ("agent", "simple", "recal") if c in d]
    common = d.date >= COMMON_START  # liquid series only have test prices from here on
    samples = {"thin": d[d.thin], "liquid": d[~d.thin], "all": d,
               "thin_common": d[d.thin & common], "liquid_common": d[~d.thin & common],
               **{f"vol_{t}": d[d.vol_tercile == t] for t in ("low", "mid", "high")},
               **{f"thin_{k}": d[d.thin & (d.kind == k)] for k in ("high", "low")},
               **{f"liquid_{k}": d[~d.thin & (d.kind == k)] for k in ("high", "low")}}
    sc = pd.DataFrame([r for k, s in samples.items() for r in score_table(s, cols, k)])
    sc.to_csv(R / "scores.csv", index=False)
    p("\n== log-loss vs mid (delta < 0: forecast beats the market) ==\n" + sc.round(4).to_string(index=False))

    tr = pd.DataFrame([r for k in ("thin", "liquid", "thin_common", "liquid_common") for r in trade_table(samples[k], cols, k)])
    tr.to_csv(R / "trading.csv", index=False)
    p("\n== taker, 1 contract, Kalshi fee, held to settlement ==\n" + tr.round(4).to_string(index=False))

    per = []
    for s, g in d.groupby("series"):
        rows = score_table(g, ["agent"], s)
        if not rows:
            continue
        r = rows[0]
        pnl, traded, _ = taker(g.agent.values, g.bid.values, g.ask.values, g.y.values, 0.05)
        r.update(thin=bool(a["thin"][s]), agent_id=g.agent_id.iloc[0], trades=int(traded.sum()),
                 pnl_per_contract=pnl[traded].mean() if traded.any() else np.nan)
        per.append(r)
    per = pd.DataFrame(per).sort_values("delta_vs_mid")
    per.to_csv(R / "per_series.csv", index=False)
    p("\n== per series (agent) ==\n" + per[["sample", "thin", "agent_id", "markets", "logloss", "mid_logloss",
                                            "delta_vs_mid", "ci_lo", "ci_hi", "trades", "pnl_per_contract"]].round(4).to_string(index=False))
    agents = pd.DataFrame([r | {"agent_id": g} for g, s in d.groupby("agent_id") for r in score_table(s, ["agent"], g)])
    p("\n== per primary agent ==\n" + agents[["agent_id", "markets", "delta_vs_mid", "ci_lo", "ci_hi", "calib_slope"]].round(4).to_string(index=False))

    if "replicate_2" in d:
        reps = d[d.replicate_1.notna() & d.replicate_2.notna()]
        rp = pd.DataFrame(score_table(reps, ["agent", "replicate_1", "replicate_2", "simple"], "thinnest8"))
        rp.to_csv(R / "replicates.csv", index=False)
        p("\n== replicate agents on the 8 thinnest series ==\n" + rp.round(4).to_string(index=False))
        x = ll(reps.replicate_1.values, reps.y.values) - ll(reps.replicate_2.values, reps.y.values)
        p("rep1 - rep2 log-loss:", np.round(cluster_ci(x, reps.event_ticker.values), 4),
          " corr(p):", np.corrcoef(reps.replicate_1, reps.replicate_2)[0, 1].round(3))
        for c in ("replicate_1", "replicate_2"):
            pnl, traded, _ = taker(reps[c].values, reps.bid.values, reps.ask.values, reps.y.values, 0.05)
            p(c, "taker theta=0.05:", int(traded.sum()), "trades", np.round(cluster_ci(pnl[traded], reps.event_ticker.values[traded]), 4))

    st, coefs = rolling_stack(d)
    p("\n== rolling stack mid+agent vs mid (months after the first): sample, n, delta, lo, hi ==")
    p("monthly coefs (month, b_mid, c_agent):", coefs)
    for k, g in (("thin", st[st.thin]), ("thin_common", st[st.thin & (st.date >= COMMON_START)]),
                 ("liquid_common", st[~st.thin & (st.date >= COMMON_START)])):
        x = ll(g.p_stack.values, g.y.values) - ll(g.mid.values, g.y.values)
        p(k, len(g), np.round(cluster_ci(x, g.event_ticker.values), 4))

    th = d[d.thin]
    bins = pd.cut(np.clip(th.agent, *CLIP), np.linspace(0, 1, 11))
    rel = th.groupby(bins, observed=True).agg(n=("y", "size"), agent=("agent", "mean"), mid=("mid", "mean"), freq=("y", "mean"))
    rel.to_csv(R / "reliability_thin.csv")
    p("\n== reliability (thin, binned by agent p) ==\n" + rel.round(3).to_string())
    by_m = d.assign(month=d.date.str[:7]).groupby(["month", "thin"]).apply(
        lambda g: pd.Series({"n": len(g), "delta": (ll(g.agent.values, g.y.values) - ll(g.mid.values, g.y.values)).mean()}),
        include_groups=False)
    by_m.to_csv(R / "by_month.csv")
    p("\n== delta by month ==\n" + by_m.round(4).to_string())
    (R / "evaluate_log.txt").write_text("\n".join(log), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
