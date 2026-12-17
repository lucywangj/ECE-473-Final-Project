"""WS20 step 2: does the ws3 filter need our model, or would any forecast do?

Re-runs ws3's training-selected early-window filter (pull the side the forecast says is mispriced by
> 4c, half-width 2c, skew 0.05, max inventory 100, base fills, T-24h -> T-6h) with the forecast swapped:

* ensemble : our M3 model (p_ensemble), as in ws3
* elo      : plain Elo rating only (p_elo, oriented to YES)
* placebo  : price only, the mean valid mid over (T-30h, T-24h], i.e. before the window (mean reversion)
* random   : the mid at T-24h plus a random-sign gap with the same size as |ensemble - mid| (pull-rate
             control: pulling quotes at random also cuts losses when mid-quoting loses money)
* nn, nn_ft: Josh's serve network + Markov chain, pretrained (A) and fine-tuned per player (B), from
             data/josh_nn_forecasts.csv (lucy/modifications 57e10d0, ws11_tour_finetune/cache/forecasts.csv;
             two perspectives per event, averaged). Main-draw only, so every strategy is also scored on the
             events the network covers ("nn_linked"); there, ws11's train-selected NN filter (half-width 3,
             8c) is run as a secondary for both models.

Baselines: ws3's mid MM (half-width 3) and the same h2 quoting with no filter.
ws3's files are imported, never modified (ws21's forward test hashes them).

    python M3/ws20_mm_general/model_swap.py      # -> results/model_swap.csv, results/model_swap_log.txt
"""
from pathlib import Path
import importlib.util
import pickle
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
CACHE = HERE / "cache"
B = 4000
N_RANDOM = 5
FILTER = dict(fair="mid", half=2, skew=0.05, max_inv=100, filt_d=0.04, filt_act="pull")
NOFILTER = dict(fair="mid", half=2, skew=0.05, max_inv=100)
BASELINE = dict(fair="mid", half=3, skew=0.05, max_inv=100)
FILTER_WS11 = dict(fair="mid", half=3, skew=0.05, max_inv=100, filt_d=0.08, filt_act="pull")
NN_FILE = HERE / "data/josh_nn_forecasts.csv"


def asof_mid(g, t):
    q = g[(g.t <= t) & (g.yes_bid_close >= 0.01) & (g.yes_ask_close <= 0.99) & (g.yes_ask_close > g.yes_bid_close)]
    return np.nan if q.empty else 0.5 * (q.yes_bid_close.iat[-1] + q.yes_ask_close.iat[-1])


def prepare():
    f = CACHE / "early_events.pkl"
    if f.exists():
        return pd.read_pickle(f)
    df, _ = M.load_events()
    candles = kalshi.load_candles(df.ticker)
    rows = []
    for r in df.itertuples(index=False):
        g = candles.get(r.ticker)
        if g is None:
            continue
        e = M.prep_event(g, r.T, "early")
        if e is None:
            continue
        w = g[(g.t > r.T - pd.Timedelta(hours=30)) & (g.t <= r.T - pd.Timedelta(hours=24)) & (g.yes_bid_close >= 0.01)
              & (g.yes_ask_close <= 0.99) & (g.yes_ask_close > g.yes_bid_close)]
        rows.append(dict(event_ticker=r.event_ticker, period=r.period, y=r.y, p_ensemble=r.p_ensemble,
                         p_elo=r.p_elo if r.yes_is_p1 else 1 - r.p_elo,
                         p_placebo=(0.5 * (w.yes_bid_close + w.yes_ask_close)).mean() if len(w) else np.nan,
                         mid24=asof_mid(g, r.T - pd.Timedelta(hours=24)), e=e))
    d = pd.DataFrame(rows)
    CACHE.mkdir(exist_ok=True)
    d.to_pickle(f)
    return d


def run(d, strat, pcol=None):
    """$ per event for one strategy; pcol = column used as the forecast (NaN -> no filtering)."""
    out = np.zeros(len(d))
    pulls = np.zeros(len(d))
    for i, r in enumerate(d.itertuples(index=False)):
        e = r.e
        if e["n"] == 0:
            continue
        s = dict(strat)
        p = getattr(r, pcol) if pcol else np.nan
        if pcol is None or np.isnan(p):
            s.pop("filt_d", None)
        fair, hb, ha = M.quote_params(e, {"p_ensemble": p if pcol else np.nan}, s)
        pulls[i] = np.mean(np.isinf(hb) | np.isinf(ha))
        out[i] = M.summarize(e, M.simulate(e, fair, hb, ha, skew=s["skew"], max_inv=s["max_inv"], fill="base"), r.y)[0]["pnl"]
    return out, pulls


def boot(x, rng):
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    OUT.mkdir(exist_ok=True)
    d = prepare()
    nn = pd.read_csv(NN_FILE).groupby("event_ticker").agg(p_nn=("pA", "mean"), p_nn_ft=("pB", "mean"))
    d = d.merge(nn, left_on="event_ticker", right_index=True, how="left")
    rng = np.random.default_rng(0)
    gap = (d.p_ensemble - d.mid24).abs()
    for k in range(N_RANDOM):
        sign = rng.choice([-1, 1], len(d))
        d[f"p_random{k}"] = (d.mid24 + sign * gap).clip(0.01, 0.99)
    log = open(OUT / "model_swap_log.txt", "w", encoding="utf-8")

    def say(*a):
        print(*a)
        print(*a, file=log, flush=True)

    linked = d.p_nn.notna().to_numpy()
    say(f"early-window events: {len(d)} (train {int((d.period == 'train').sum())}, test {int((d.period == 'test').sum())}); "
        f"placebo available for {d.p_placebo.notna().mean():.0%}; Josh's NN for {linked.sum()} "
        f"(train {int((linked & (d.period == 'train')).sum())}, test {int((linked & (d.period == 'test')).sum())})")
    res = {"baseline: mid MM, h3 (ws3)": run(d, BASELINE),
           "h2 quoting, no filter": run(d, NOFILTER),
           "filter: ensemble (our model, ws3)": run(d, FILTER, "p_ensemble"),
           "filter: Elo only": run(d, FILTER, "p_elo"),
           "filter: price-only placebo": run(d, FILTER, "p_placebo")}
    rnd = [run(d, FILTER, f"p_random{k}") for k in range(N_RANDOM)]
    res["filter: random direction (mean of 5)"] = (np.mean([r[0] for r in rnd], axis=0), np.mean([r[1] for r in rnd], axis=0))
    nn_only = {"filter: Josh's serve NN (pretrained)": run(d, FILTER, "p_nn"),
               "filter: Josh's serve NN (fine-tuned)": run(d, FILTER, "p_nn_ft"),
               "ws11 config (h3, 8c): Josh's serve NN": run(d, FILTER_WS11, "p_nn"),
               "ws11 config (h3, 8c): ensemble": run(d, FILTER_WS11, "p_ensemble")}
    base = res["baseline: mid MM, h3 (ws3)"][0]
    ens = res["filter: ensemble (our model, ws3)"][0]
    rows = []
    for subset in ["all", "nn_linked"]:
        strategies = res if subset == "all" else {**res, **nn_only}
        for period in ["train", "test"]:
            m = (d.period == period).to_numpy() & (linked if subset == "nn_linked" else True)
            for name, (pnl, pulls) in strategies.items():
                lo, hi = boot(pnl[m], rng)
                dlo, dhi = boot(pnl[m] - base[m], rng)
                elo, ehi = boot(pnl[m] - ens[m], rng)
                rows.append(dict(subset=subset, period=period, strategy=name, n=int(m.sum()), usd_per_event=pnl[m].mean(),
                                 ci_lo=lo, ci_hi=hi, vs_baseline=(pnl[m] - base[m]).mean(), vs_base_lo=dlo, vs_base_hi=dhi,
                                 vs_ensemble=(pnl[m] - ens[m]).mean(), vs_ens_lo=elo, vs_ens_hi=ehi,
                                 share_minutes_pulled=pulls[m].mean()))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "model_swap.csv", index=False)
    pd.set_option("display.width", 250)
    say("\n$ per event, early window (T-24h -> T-6h), base fills, no fee; CIs: bootstrap over events")
    say(out.round(3).to_string(index=False))

    # how good is each forecast? Brier on the NN-linked test events (Kalshi = mid at T-24h, the filter's start)
    t = d[linked & (d.period == "test").to_numpy()]
    y = t.y.to_numpy(float)
    rows = []
    for name, c in [("Kalshi mid at T-24h", "mid24"), ("ensemble", "p_ensemble"), ("Elo", "p_elo"),
                    ("Josh's serve NN (pretrained)", "p_nn"), ("Josh's serve NN (fine-tuned)", "p_nn_ft")]:
        ok = t[c].notna().to_numpy() & t.mid24.notna().to_numpy()
        se, sk = (t[c].to_numpy()[ok] - y[ok]) ** 2, (t.mid24.to_numpy()[ok] - y[ok]) ** 2
        lo, hi = boot(se - sk, rng)
        rows.append(dict(forecast=name, n=int(ok.sum()), brier=se.mean(), minus_kalshi=(se - sk).mean(), ci_lo=lo, ci_hi=hi))
    br = pd.DataFrame(rows)
    br.to_csv(OUT / "model_swap_brier.csv", index=False)
    say("\nBrier on NN-linked test events (all with a Kalshi mid at T-24h); minus Kalshi with 95% CI")
    say(br.round(4).to_string(index=False))
    log.close()


if __name__ == "__main__":
    main()
