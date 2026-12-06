"""Select strategy parameters on the training period, report the test period.

Reads results/grid_per_event.csv.gz (run_grid.py) and cache/events.pkl.
Writes results/*.csv and results/analyze_log.txt.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmsim as M  # noqa: E402

OUT = M.ROOT / "M3/ws3_mm/results"
pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200)
NB = 4000
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def boot(x, n=NB, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(axis=1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def ratio_boot(num, den, n=NB, seed=0):
    """Per-contract quantity = sum(num)/sum(den), event-clustered bootstrap."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n, len(num)))
    r = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-9)
    return num.sum() / den.sum(), np.percentile(r, 2.5), np.percentile(r, 97.5)


# ------------------------------------------------------------------ load
with open(M.CACHE / "events.pkl", "rb") as f:
    df, coef, prep = pickle.load(f)
grid = pd.read_csv(OUT / "grid_per_event.csv.gz")
S = pd.read_csv(OUT / "strategy_grid.csv")
fam = S.set_index("name").family.to_dict()
grid["family"] = grid.strategy.map(fam)
grid["pnl_maker"] = grid.pnl - grid.maker_fee
grid["inv_risk"] = grid.pnl - grid.spread_cap - grid.mk_end  # sum q*s*(y - mid_end)
meta = df[["event_ticker", "period", "level", "liq_tercile", "mid", "y", "p_ensemble", "settle"]].copy()
meta["fav_bucket"] = np.where((meta.mid - 0.5).abs() < 0.15, "close (mid 0.35-0.65)", "lopsided")
grid = grid.merge(meta, on="event_ticker", how="left")
log(f"events {df.event_ticker.nunique()} (train {int((df.period == 'train').sum())}, "
    f"test {int((df.period == 'test').sum())}); split at {M.SPLIT.date()} by settlement time")
log(f"blend uses rolling stack coefficients fit on earlier months only; months: {sorted(coef)}")

base = grid[grid.fill == "base"]

# ------------------------------------------------------------------ 1. training grid
rows = []
for (w, s), g in base[base.period == "train"].groupby(["window", "strategy"]):
    m, lo, hi = boot(g.pnl)
    rows.append(dict(window=w, strategy=s, family=fam[s], n=len(g), pnl=m, ci_lo=lo, ci_hi=hi,
                     pnl_maker=g.pnl_maker.mean(), pnl_mtm_end=g.pnl_mtm_end.mean(),
                     pnl_liq_end=g.pnl_liq_end.mean(), fills=g.n_fills.mean(), volume=g.volume.mean(),
                     abs_inv=g.final_inv.abs().mean()))
tg = pd.DataFrame(rows).sort_values(["window", "family", "pnl"], ascending=[True, True, False])
tg.to_csv(OUT / "train_grid.csv", index=False)

# ------------------------------------------------------------------ 2. selection (training only)
BASELINE_FILTER = dict(skew=0.05, max_inv=100)  # plain mid-centered quoting as in M3/results/mm_summary.csv
sel = {}
for w in M.WINDOWS:
    t = tg[tg.window == w]
    plain = list(S.loc[(S.family == "mid") & (S["skew"] == 0.05) & (S.max_inv == 100), "name"])
    sel[(w, "a_baseline_mid")] = t[t.strategy.isin(plain)].sort_values("pnl").strategy.iloc[-1]
    for f, lab in [("filter", "b_model_filter"), ("blend", "c_blend"), ("mid", "d_mid_skew_inv"),
                   ("liq", "e_liquidity"), ("model", "ref_model_centered")]:
        sel[(w, lab)] = t[t.family == f].sort_values("pnl").strategy.iloc[-1]
selected = pd.DataFrame([dict(window=w, label=l, strategy=s) for (w, l), s in sel.items()])
selected = selected.merge(tg[["window", "strategy", "pnl", "ci_lo", "ci_hi", "fills"]], on=["window", "strategy"])
selected = selected.rename(columns={"pnl": "train_pnl", "ci_lo": "train_lo", "ci_hi": "train_hi", "fills": "train_fills"})
selected.to_csv(OUT / "selected_strategies.csv", index=False)
log("\n== Strategies selected on the TRAINING period (max mean $/event, fee 0, base fill) ==")
log(selected.round(3).to_string(index=False))

# best-of-grid sanity: how much does the best training strategy regress on test?
log("\n== Selection-bias check: train vs test mean for the top-5 training strategies per window (base fill) ==")
for w in M.WINDOWS:
    top = tg[tg.window == w].sort_values("pnl").strategy.iloc[-5:][::-1]
    te = base[(base.period == "test") & (base.window == w) & base.strategy.isin(top)].groupby("strategy").pnl.mean()
    log(w, pd.DataFrame(dict(train=tg[tg.window == w].set_index("strategy").pnl[top], test=te[top])).round(3).to_string())


# ------------------------------------------------------------------ 3. test-period headline + paired diffs
def headline(fill, pnl_col):
    rows = []
    for w in M.WINDOWS:
        te = grid[(grid.period == "test") & (grid.window == w) & (grid.fill == fill)]
        wide = te.pivot(index="event_ticker", columns="strategy", values=pnl_col)
        b = wide[sel[(w, "a_baseline_mid")]]
        for (ww, lab), s in sel.items():
            if ww != w:
                continue
            g = te[te.strategy == s]
            m, lo, hi = boot(g[pnl_col])
            d = wide[s] - b
            dm, dlo, dhi = boot(d)
            rows.append(dict(window=w, fill=fill, pnl_def=pnl_col, label=lab, strategy=s, n=len(g),
                             pnl=m, ci_lo=lo, ci_hi=hi, diff_vs_base=dm, diff_lo=dlo, diff_hi=dhi,
                             share_better=(d > 1e-9).mean(), share_worse=(d < -1e-9).mean(),
                             fills=g.n_fills.mean(), volume=g.volume.mean(), abs_inv=g.final_inv.abs().mean(),
                             pnl_sd=g[pnl_col].std()))
    return pd.DataFrame(rows)


H = headline("base", "pnl")
H.to_csv(OUT / "test_headline.csv", index=False)
log("\n== TEST period (2026-03-01 onward), base fill, no maker fee, inventory held to settlement: $ per event ==")
log(H.drop(columns=["fill", "pnl_def", "strategy"]).round(3).to_string(index=False))

# alternative PnL definitions (same fills): mark-to-mid at window end; flatten as taker at window end
alt = pd.concat([headline("base", c) for c in ("pnl_mtm_end", "pnl_liq_end", "pnl_maker")])
alt.to_csv(OUT / "test_alt_pnl_defs.csv", index=False)
log("\n== TEST: alternative PnL accounting (mtm_end: inventory marked at window-end mid; liq_end: "
    "flattened at window-end bid/ask with taker fee; maker: 0.0175*P*(1-P) maker fee) ==")
log(alt[["window", "pnl_def", "label", "pnl", "ci_lo", "ci_hi", "diff_vs_base", "diff_lo", "diff_hi"]]
    .round(3).to_string(index=False))

# ------------------------------------------------------------------ 4. fill-model x fee sensitivity
sens = pd.concat([headline(fm, c) for fm in ("strict", "base", "lenient") for c in ("pnl", "pnl_maker")])
sens.to_csv(OUT / "test_sensitivity_fill_fee.csv", index=False)
log("\n== TEST sensitivity: fill model x maker fee (selected strategies; $ per event) ==")
log(sens[["window", "fill", "pnl_def", "label", "pnl", "ci_lo", "ci_hi", "diff_vs_base", "diff_lo", "diff_hi", "fills"]]
    .round(3).to_string(index=False))

# does the training-optimal choice change under the other fill models? (selection redone per fill model)
rows = []
for fm in ("strict", "base", "lenient"):
    for pc in ("pnl", "pnl_maker"):
        for w in M.WINDOWS:
            tr = grid[(grid.period == "train") & (grid.window == w) & (grid.fill == fm)]
            te = grid[(grid.period == "test") & (grid.window == w) & (grid.fill == fm)]
            mt = tr.groupby("strategy")[pc].mean()
            for f in ("mid", "filter", "blend", "liq"):
                best = mt[[s for s in mt.index if fam[s] == f]].idxmax()
                m, lo, hi = boot(te[te.strategy == best][pc])
                rows.append(dict(fill=fm, pnl_def=pc, window=w, family=f, best_on_train=best,
                                 train=mt[best], test=m, test_lo=lo, test_hi=hi))
reselect = pd.DataFrame(rows)
reselect.to_csv(OUT / "test_reselected_per_assumption.csv", index=False)
log("\n== Re-selecting on training under each fill/fee assumption, then testing ==")
log(reselect.drop(columns=["best_on_train"]).round(3).to_string(index=False))

# ------------------------------------------------------------------ 5. decomposition (test, base fill)
log("\n== TEST decomposition, selected strategies (base fill). Per contract in cents [95% event-cluster CI]. ==")
log("   spread = mid_at_quote - fill price (signed); AS_h = mid move h min after the fill (signed, capped at window end);")
log("   AS_end = move to window end; inv_risk = settlement minus window-end mid on inventory still held")
rows = []
for (w, lab), s in sel.items():
    g = base[(base.period == "test") & (base.window == w) & (base.strategy == s)]
    v = g.volume.values
    r = dict(window=w, label=lab, volume=v.mean())
    for c in ("spread_cap", "mk1", "mk5", "mk30", "mk_end", "inv_risk", "pnl"):
        m, lo, hi = ratio_boot(100 * g[c].values, v)
        r[c] = m
        r[c + "_ci"] = f"[{lo:.2f}, {hi:.2f}]"
    r["pnl_sd_per_event"] = g.pnl.std()
    r["share_var_from_inv_risk"] = 1 - g.pnl_mtm_end.var() / g.pnl.var()
    rows.append(r)
dec = pd.DataFrame(rows)
dec.to_csv(OUT / "test_decomposition.csv", index=False)
log(dec.round(2).to_string(index=False))

# ------------------------------------------------------------------ 6. fill-level analysis (rerun with detail)
log("\n== Fill-level analysis (test period, base fill) ==")
rowd = df.set_index("event_ticker")
recs = []
smap = S.set_index("name").to_dict("index")
for (w, lab), sname in sel.items():
    if lab not in ("a_baseline_mid", "b_model_filter", "c_blend", "e_liquidity"):
        continue
    s = {k: v for k, v in smap[sname].items() if not (isinstance(v, float) and np.isnan(v))}
    if "filt_act" in s and s["filt_act"] != "pull":
        s["filt_act"] = float(s["filt_act"])
    for ev in df[df.period == "test"].event_ticker:
        e = prep.get((ev, w))
        if e is None or e["n"] == 0:
            continue
        r = rowd.loc[ev]
        fair, hb, ha = M.quote_params(e, r, s)
        fl = M.simulate(e, fair, hb, ha, skew=s["skew"], max_inv=int(s["max_inv"]), fill="base")
        _, det = M.summarize(e, fl, r.y, detail=True)
        if det is None:
            continue
        det["event_ticker"], det["window"], det["label"], det["y"] = ev, w, lab, r.y
        # did the fill come from a real trade at or through our price? (sanity: never better than tape)
        j = [x[0] for x in fl]
        det["tape_lo"], det["tape_hi"] = e["lo"][j], e["hi"][j]
        recs.append(det)
F = pd.concat(recs, ignore_index=True)
bad = ((F.side == 1) & (F.price < F.tape_lo)) | ((F.side == -1) & (F.price > F.tape_hi))
log(f"sanity: fills priced better than the real tape: {int(bad.sum())} of {len(F)}")
log(f"sanity: bids at/above Kalshi ask or asks at/below Kalshi bid (crossing): "
    f"{int(((F.side == 1) & (F.price >= F.kal_ask)).sum() + ((F.side == -1) & (F.price <= F.kal_bid)).sum())}")
F["through"] = np.where(F.side == 1, F.tape_lo < F.price, F.tape_hi > F.price)
F["improve"] = np.where(F.side == 1, F.price > F.kal_bid, F.price < F.kal_ask)
F["taker"] = np.where(F.side == 1, "taker SOLD yes (our bid hit)", "taker BOUGHT yes (our ask lifted)")
fav = np.where(F.side == -1, F.m0 > 50, F.m0 < 50)  # taker bought the side priced > 50
F["taker_bought"] = np.where(np.abs(F.m0 - 50) < 0.5, "pick'em", np.where(fav, "favourite", "underdog"))
F["ttT"] = pd.cut(F.mins_to_T, [-1, 60, 180, 360, 720, 1440], labels=["0-1h", "1-3h", "3-6h", "6-12h", "12-24h"])
for c in ("m1", "m5", "m30", "m_end"):
    F["as_" + c] = F.side * (F[c] - F.m0)
F["spread"] = F.side * (F.m0 - F.price)
F["settle"] = F.side * (100 * F.y - F.price)
F.to_csv(OUT / "test_fills_selected.csv.gz", index=False)


def fill_table(by):
    rows = []
    for key, g in F.groupby(by, observed=True):
        ge = g.assign(wq=g.qty).groupby("event_ticker")
        q = ge.qty.sum().values
        r = dict(zip(by, key if isinstance(key, tuple) else (key,)), n_fills=len(g), contracts=int(q.sum()))
        for c in ("spread", "as_m1", "as_m5", "as_m30", "as_m_end", "settle"):
            num = (g[c] * g.qty).groupby(g.event_ticker).sum().values
            m, lo, hi = ratio_boot(num, q)
            r[c] = m
            r[c + "_lo"], r[c + "_hi"] = lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


ft = pd.concat([fill_table(["window", "label", "taker"]).assign(cut="taker side"),
                fill_table(["window", "label", "taker_bought"]).assign(cut="favourite/underdog"),
                fill_table(["window", "label", "through"]).assign(cut="trade-through vs at-price"),
                fill_table(["window", "label", "ttT"]).assign(cut="time to start")])
ft.to_csv(OUT / "test_fill_markouts.csv", index=False)
show = ["window", "label", "taker", "taker_bought", "through", "ttT", "n_fills", "spread", "as_m1", "as_m5",
        "as_m30", "as_m_end", "settle", "settle_lo", "settle_hi"]
log("cents per contract; settle = spread + all later moves = realised edge to settlement (before fees)")
log(ft[[c for c in show if c in ft]].round(2).to_string(index=False))

# ------------------------------------------------------------------ 7. segments (event level)
rows = []
for (w, lab), s in sel.items():
    if lab not in ("a_baseline_mid", "b_model_filter", "c_blend", "e_liquidity"):
        continue
    te = base[(base.period == "test") & (base.window == w)]
    b = te[te.strategy == sel[(w, "a_baseline_mid")]].set_index("event_ticker")
    g = te[te.strategy == s].set_index("event_ticker")
    for seg in ("level", "liq_tercile", "fav_bucket"):
        for v, gg in g.groupby(seg):
            m, lo, hi = boot(gg.pnl)
            d = gg.pnl - b.loc[gg.index, "pnl"]
            dm, dlo, dhi = boot(d)
            rows.append(dict(window=w, label=lab, segment=seg, value=v, n=len(gg), pnl=m, ci_lo=lo, ci_hi=hi,
                             mtm_end=gg.pnl_mtm_end.mean(), diff_vs_base=dm, diff_lo=dlo, diff_hi=dhi,
                             fills=gg.n_fills.mean()))
seg = pd.DataFrame(rows)
seg.to_csv(OUT / "test_segments.csv", index=False)
log("\n== TEST segments ($ per event, base fill, no fee) ==")
log(seg.round(3).to_string(index=False))

(OUT / "analyze_log.txt").write_text("\n".join(LOG) + "\n")
