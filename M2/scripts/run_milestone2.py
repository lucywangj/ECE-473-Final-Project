from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from pipeline import (DATA, KEY, as_model, baseline_predictions, data_fingerprint,  # noqa: E402
                      domain_predictions, eval_mask, load)
from analysis import match_info, paired_pnl_diff, pnl_consistency, seed_consistency  # noqa: E402
from evaluation.metrics import summarize_market_making  # noqa: E402
from mm.simulator import (MarketConfig, QuotePolicy, draw_flow, markout_by_counterparty,  # noqa: E402
                          pnl_by_counterparty, signed_qty, simulate)

BASELINES = ["constant", "elo", "point_share", "logistic"]
DOMAIN_VARIANTS = {
    "domain": ("p1_win", True),
    "domain_ewma_spread": ("p1_win", False),
    "domain_static_serve": ("p_static", False),
    "domain_prematch_held": ("p_prematch", False),
}
REFERENCE_MODELS = ["point_share", "logistic", "domain"]
BUNDLE_MODELS = BASELINES + ["domain"]


def load_bundle(d: Path):
    ev = pd.read_csv(d / "evaluation_points.csv.gz", parse_dates=["date"])
    meta = pd.read_csv(d / "matches.csv")[["match_id", "tournament", "indoor"]]
    points = ev.merge(meta, on="match_id", how="left", validate="many_to_one").sort_values(KEY).reset_index(drop=True)
    models = {n: points[KEY].merge(pd.read_csv(d / f"predictions_{n}.csv.gz"), on=KEY, how="left", validate="1:1")
              for n in BUNDLE_MODELS}
    dom = models["domain"]
    models["domain_prematch_held"] = dom[KEY].assign(p1_win=dom.groupby("match_id")["p1_win"].transform("first"))
    return points, models


def build(pts, serve, start, end, cache: Path, log, fingerprint: dict | None = None):
    meta = cache.with_suffix(".json")
    if cache.exists():
        cached = json.loads(meta.read_text()) if meta.exists() else None
        if cached == fingerprint:
            log(f"using cached predictions {cache.name}")
            return pickle.loads(cache.read_bytes())
        log(f"cache {cache.name} was built from different data; recomputing")
    mask = eval_mask(pts, start, end)
    points = pts[mask].sort_values(KEY).reset_index(drop=True)
    log(f"{start}..{end or 'latest'}: {points['match_id'].nunique()} matches, {len(points)} points")
    base = baseline_predictions(pts, start, mask)
    dom = domain_predictions(pts, serve, mask, log=log)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps((points, base, dom)))
    meta.write_text(json.dumps(fingerprint, indent=2))
    return points, base, dom


def mm_models(base, dom):
    out = dict(base)
    for name, (col, jump) in DOMAIN_VARIANTS.items():
        m = as_model(dom, col)
        if jump:
            m["p_up"], m["p_down"] = dom["p_up"].to_numpy(), dom["p_down"].to_numpy()
        out[name] = m
    return out


def consensus_reference(models, members=REFERENCE_MODELS) -> pd.DataFrame:
    ref = models[members[0]][KEY].copy()
    ref["ref"] = np.mean([models[m]["p1_win"].to_numpy() for m in members], axis=0)
    return ref


def make_flows(points, market, seeds, reference):
    return [draw_flow(points, market, s, reference) for s in seeds]


def run_seeds(preds, points, market, policy, flows):
    pnl, summ, decomp, extra, mo, seed_mean = [], [], [], [], [], []
    for flow in flows:
        tr, qt = simulate(preds, points, flow, market, policy)
        marks = qt[KEY + ["fair"]].rename(columns={"fair": "mark"})
        summ.append(summarize_market_making(tr, qt, points, marks=marks))
        cp = pnl_by_counterparty(tr, points)
        n = len(cp)
        decomp.append(cp)
        mo.append(pd.concat([markout_by_counterparty(tr) / n,
                             (markout_by_counterparty(tr, "ref_next") / n).add_prefix("ref_")]))
        per = cp.sum(axis=1)
        pnl.append(per)
        seed_mean.append(float(per.mean()))
        pre = tr["pt"] == 0
        pre_pnl = float(pnl_by_counterparty(tr[pre], points).to_numpy().sum())
        noise = tr[tr["counterparty"] == "noise"]
        e = {"prematch_pnl": pre_pnl / n,
             "inplay_pnl": (float(cp.to_numpy().sum()) - pre_pnl) / n,
             "prematch_volume": float(tr.loc[pre, "qty"].sum()) / n,
             "inplay_volume": float(tr.loc[~pre, "qty"].sum()) / n,
             "noise_fill_rate": len(noise) / max(int(flow["n_noise"].sum()), 1),
             "mean_trade_size": float(tr["qty"].mean()) if len(tr) else 0.0,
             "time_at_limit": float((qt["inventory"].abs() >= policy.max_inventory).mean())}
        fin = signed_qty(tr).groupby(tr["match_id"]).sum()
        e["mean_abs_final_inventory"] = float(fin.abs().reindex(cp.index, fill_value=0).mean())
        for c in ("noise", "informed", "latency"):
            e[f"volume_{c}"] = float(tr.loc[tr["counterparty"] == c, "qty"].sum()) / n
        extra.append(e)
    per_match = pd.concat(pnl, axis=1).mean(axis=1)
    summary = pd.DataFrame(summ).mean().to_dict()
    summary.update(pd.DataFrame(extra).mean().to_dict())
    cp = pd.concat(decomp).fillna(0.0).groupby(level=0).mean().mean()
    cp = {**cp.to_dict(),
          **pd.concat(mo, axis=1).fillna(0.0).mean(axis=1).add_prefix("markout1_").to_dict()}
    return per_match, summary, cp, seed_mean


def tune_policies(models, points, market, grid, flows, log):
    rows, best = [], {}
    for name, preds in models.items():
        scores = []
        for jm, base in itertools.product(grid["jump_mult"], grid["base_half_spread"]):
            pol = replace(QuotePolicy(), jump_mult=jm, base_half_spread=base)
            per_match, summ, _, _ = run_seeds(preds, points, market, pol, flows)
            rows.append({"model": name, "jump_mult": jm, "base_half_spread": base,
                         "val_mean_pnl": float(per_match.mean()),
                         "val_sharpe": summ["sharpe_per_match"], "val_mean_spread": summ["mean_spread"]})
            scores.append((float(per_match.mean()), jm, base))
        _, jm, base = max(scores)
        best[name] = replace(QuotePolicy(), jump_mult=jm, base_half_spread=base)
        log(f"  {name:22s} jump_mult={jm} base={base}")
    return best, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-start", default="2024-01-01")
    ap.add_argument("--test-start", default="2025-01-01")
    ap.add_argument("--test-end", default=None)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--refresh", action="store_true", help="recompute cached predictions")
    ap.add_argument("--data", default=str(DATA),
                    help="cleaned data (default data/processed) or the raw source data")
    ap.add_argument("--preds", type=Path, help="prediction folder for the test set (run_backtests.py output)")
    ap.add_argument("--val-preds", type=Path, help="prediction folder for validation (default: compute 2024)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "cache"
    if args.refresh:
        for f in [*cache.glob("*.pkl"), *cache.glob("*.json")]:
            f.unlink()
    t0 = time.time()
    log_lines = []

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log_lines.append(s)

    fp = data_fingerprint(args.data)
    log(f"data: {args.data} ({fp.get('source')})")
    if args.preds:
        tpoints, tmodels = load_bundle(args.preds)
        log(f"test predictions: {args.preds} ({tpoints['match_id'].nunique()} matches, {len(tpoints)} points)")
    if args.val_preds:
        vpoints, vmodels = load_bundle(args.val_preds)
        log(f"validation predictions: {args.val_preds} ({vpoints['match_id'].nunique()} matches)")
    if not (args.preds and args.val_preds):
        _, pts, serve = load(args.data)
    if not args.val_preds:
        vpoints, vbase, vdom = build(pts, serve, args.val_start, args.test_start,
                                     cache / f"val_{args.val_start}.pkl", log, fp)
        vmodels = mm_models(vbase, vdom)
    if not args.preds:
        tag = f"{args.test_start}_{args.test_end or 'latest'}"
        tpoints, tbase, tdom = build(pts, serve, args.test_start, args.test_end,
                                     cache / f"test_{tag}.pkl", log, fp)
        tmodels = mm_models(tbase, tdom)
    if "p_up" not in tmodels["domain"]:
        vmodels = {k: v.drop(columns=["p_up", "p_down"], errors="ignore") for k, v in vmodels.items() if k in tmodels}

    market = MarketConfig()
    seeds = list(range(5 if args.quick else args.seeds))
    grid = {"jump_mult": [0.0, 0.5, 1.0, 2.0], "base_half_spread": [0.01, 0.02, 0.04, 0.06, 0.08]}
    if args.quick:
        grid = {"jump_mult": [0.5, 1.0], "base_half_spread": [0.01, 0.02]}

    vflows = make_flows(vpoints, market, [1000, 1001, 1002], consensus_reference(vmodels))
    log("tuning quoting policy per model on validation:")
    policies, tuning = tune_policies(vmodels, vpoints, market, grid, vflows, log)
    tuning.to_csv(out / "mm_policy_tuning.csv", index=False)

    tref = consensus_reference(tmodels)
    tflows = make_flows(tpoints, market, seeds, tref)
    pnl, summary, decomp, seed_pnl = {}, {}, {}, {}
    for name, preds in tmodels.items():
        pnl[name], summary[name], decomp[name], seed_pnl[name] = run_seeds(
            preds, tpoints, market, policies[name], tflows)
        log(f"  test {name:22s} mean PnL/match {pnl[name].mean():7.3f}")
    pnl, seed_pnl = pd.DataFrame(pnl), pd.DataFrame(seed_pnl, index=seeds)
    summ = pd.DataFrame(summary).T
    summ.insert(0, "jump_mult", [policies[m].jump_mult for m in summ.index])
    summ.insert(1, "base_half_spread", [policies[m].base_half_spread for m in summ.index])
    dec = pd.DataFrame(decomp).T.fillna(0.0)
    settle_cols = [c for c in dec.columns if not c.startswith("markout1_")]
    dec.insert(len(settle_cols), "total", dec[settle_cols].sum(axis=1))
    others = [m for m in tmodels if m != "domain"]
    diffs = pd.DataFrame([paired_pnl_diff(pnl, "domain", b) for b in others])
    prematch = tmodels["domain"].groupby("match_id")["p1_win"].first()
    info = match_info(tpoints, prematch)
    cons = pnl_consistency(pnl, info, "domain", BASELINES)
    seeds_cons = seed_consistency(seed_pnl, "domain", others)
    for df, f in [(summ, "mm_summary.csv"), (dec, "mm_pnl_by_counterparty.csv"),
                  (pnl, "mm_pnl_per_match.csv"), (seed_pnl, "mm_pnl_per_seed.csv")]:
        df.to_csv(out / f)
    diffs.to_csv(out / "mm_paired_diffs.csv", index=False)
    cons.to_csv(out / "mm_consistency.csv", index=False)
    seeds_cons.to_csv(out / "mm_seed_consistency.csv", index=False)
    log(f"test simulation done ({time.time()-t0:.0f}s)")

    refs = {"consensus": tref, "own": None,
            "no_domain": consensus_reference(tmodels, ["point_share", "logistic"])}
    scen = {
        "baseline": ({}, "consensus"),
        "no informed": ({"informed_rate": 0.0}, "consensus"),
        "more informed (x3)": ({"informed_rate": 0.09}, "consensus"),
        "no courtsiders": ({"latency_prob": 0.0}, "consensus"),
        "more courtsiders": ({"latency_prob": 0.5}, "consensus"),
        "courtsiders vs MM's own price": ({}, "own"),
        "courtsider reference excludes domain": ({}, "no_domain"),
        "price-sensitive noise": ({"noise_elasticity": 0.015}, "consensus"),
        "thin pre-match": ({"prematch_mult": 5.0}, "consensus"),
        "no pre-match window": ({"prematch_mult": 1.0}, "consensus"),
    }
    sens, s_seeds = [], seeds[:5]
    for sname, (kw, ref_name) in scen.items():
        mk = replace(market, **kw)
        flows = make_flows(tpoints, mk, s_seeds, refs[ref_name])
        for name in BASELINES + ["domain", "domain_prematch_held"]:
            pm, sm, _, _ = run_seeds(tmodels[name], tpoints, mk, policies[name], flows)
            sens.append({"scenario": sname, "model": name, "mean_pnl": float(pm.mean()),
                         "sharpe": sm["sharpe_per_match"], "cvar_0.05": sm["cvar_0.05"]})
    sens = pd.DataFrame(sens)
    sens.to_csv(out / "mm_sensitivity.csv", index=False)
    log(f"sensitivity done ({time.time()-t0:.0f}s)")

    cfg = {"data": fp, "preds": str(args.preds or ""), "val_preds": str(args.val_preds or ""),
           "val_start": args.val_start, "test_start": args.test_start, "test_end": args.test_end,
           "seeds": len(seeds), "market": asdict(market), "reference_models": REFERENCE_MODELS,
           "policies": {k: asdict(v) for k, v in policies.items()}}
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2))
    (out / "run_log.txt").write_text("\n".join(log_lines) + f"\ndone in {time.time()-t0:.0f}s\n")
    print(f"done in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
