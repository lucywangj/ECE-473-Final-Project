from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent / "M1"), str(HERE.parent), str(HERE)]

from analysis import paired_pnl_diff  # noqa: E402
from evaluation.metrics import log_loss  # noqa: E402
from generate import KEY, forecasters, generate  # noqa: E402
from dataclasses import replace  # noqa: E402

from mm.simulator import (MarketConfig, QuotePolicy, draw_flow, markout_by_counterparty,  # noqa: E402
                          pnl_by_counterparty, simulate)

CONSENSUS = ["serve_noise_0.02", "serve_noise_0.05", "lag1"]   # stand-ins for 3 imperfect live models
POLICY = QuotePolicy(base_half_spread=0.04, jump_mult=0.0)      # what tuning chose on real data


def quality(points, F) -> pd.DataFrame:
    w = 1.0 / points.groupby("match_id")["pt"].transform("size")
    y = (points["match_winner"] == 1).astype(float)
    pre = points["pt"] == 0
    rows = {}
    for name, f in F.items():
        p = f["p1_win"].to_numpy()
        rows[name] = {"mean_abs_err_vs_truth": float(np.average(np.abs(p - points["p_true"]), weights=w)),
                      "live_log_loss": log_loss(p, y, w),
                      "prematch_log_loss": log_loss(p[pre], y[pre])}
    return pd.DataFrame(rows).T


def run(points, F, reference, seeds, market):
    per_match, cp = {}, {}
    flows = [draw_flow(points, market, s, reference) for s in seeds]
    n = points["match_id"].nunique()
    for name, preds in F.items():
        pm, parts, mo = [], [], []
        for flow in flows:
            tr, _ = simulate(preds, points, flow, market, POLICY)
            c = pnl_by_counterparty(tr, points)
            parts.append(c)
            pm.append(c.sum(axis=1))
            mo.append(markout_by_counterparty(tr, "ref_next").get("latency", 0.0) / n)
        per_match[name] = pd.concat(pm, axis=1).mean(axis=1)
        cp[name] = pd.concat(parts).fillna(0.0).groupby(level=0).mean().mean()
        cp[name]["latency_markout_ref"] = float(np.mean(mo))
    return pd.DataFrame(per_match), pd.DataFrame(cp).T.fillna(0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    points = generate(a.matches, seed=0)
    F = forecasters(points)
    q = quality(points, F)
    print(f"{a.matches} synthetic matches, {len(points)} points ({time.time()-t0:.0f}s)")

    truth_ref = points[KEY].assign(ref=points["p_true"].to_numpy())
    cons_ref = points[KEY].assign(ref=np.mean([F[m]["p1_win"].to_numpy() for m in CONSENSUS], axis=0))
    refs = {"truth": truth_ref, "consensus": cons_ref, "own": None}
    market, seeds = MarketConfig(), list(range(a.seeds))
    pnl, cps = {}, {}
    for r, ref in refs.items():
        pnl[r], cps[r] = run(points, F, ref, seeds, market)
        print(f"  reference={r} done ({time.time()-t0:.0f}s)")

    mean = pd.DataFrame({r: p.mean() for r, p in pnl.items()})
    table = q.join(mean.add_prefix("pnl_ref_")).sort_values("mean_abs_err_vs_truth")
    table["courtsider_settle_truth_ref"] = cps["truth"]["latency"]
    table["courtsider_markout_truth_ref"] = cps["truth"]["latency_markout_ref"]

    # attribution check: rerun the two key forecasters with informed traders switched off
    no_inf = replace(market, informed_rate=0.0)
    _, cp_ni = run(points, {k: F[k] for k in ("truth", "prematch_held")}, truth_ref, seeds, no_inf)
    attrib = pd.DataFrame({
        "courtsider_settle_with_informed": cps["truth"].loc[["truth", "prematch_held"], "latency"],
        "courtsider_settle_no_informed": cp_ni["latency"],
        "courtsider_markout_vs_truth": cps["truth"].loc[["truth", "prematch_held"], "latency_markout_ref"],
    }).rename_axis("forecaster").reset_index()
    diffs = pd.concat([pd.DataFrame([paired_pnl_diff(p, "truth", b) for b in F if b != "truth"]).assign(reference=r)
                       for r, p in pnl.items()], ignore_index=True)

    # ------------------------------------------------------------------ checks
    T = mean["truth"]
    sig = [f"serve_noise_{s:g}" for s in (0.01, 0.02, 0.03, 0.05)]
    live = ["truth"] + sig + ["lag1", "lag2"]
    rank = lambda ref: table["mean_abs_err_vs_truth"].corr(-table[f"pnl_ref_{ref}"], method="spearman")  # noqa: E731
    d_truth = diffs[diffs.reference == "truth"].set_index("vs")
    members_bonus = (mean["consensus"] - mean["truth"])
    checks = [
        ("C1 perfect forecaster has the highest PnL (truth reference)", T.idxmax() == "truth",
         f"best = {T.idxmax()}"),
        ("C2 PnL falls as serve-probability noise grows", bool(np.all(np.diff(T[["truth"] + sig].to_numpy()) < 0)),
         ", ".join(f"{T[m]:.2f}" for m in ["truth"] + sig)),
        ("C3 PnL falls as the price lags further behind", T["truth"] > T["lag1"] > T["lag2"],
         f"{T['truth']:.2f} > {T['lag1']:.2f} > {T['lag2']:.2f}"),
        ("C4 frozen pre-match prices lose to courtsiders and trail every live forecaster",
         bool((cps["truth"].loc[["prematch_held", "noisy_held", "constant"], "latency"] < 0).all()
              and T[["prematch_held", "noisy_held", "constant"]].max() < T[live].min()),
         f"held {T['prematch_held']:.2f} vs worst live {T[live].min():.2f}"),
        ("C5 PnL rank matches true forecast-error rank (truth ref, Spearman >= 0.9)", rank("truth") >= 0.9,
         f"rho = {rank('truth'):.3f}"),
        ("C6 consensus reference preserves that rank (Spearman >= 0.9)", rank("consensus") >= 0.9,
         f"rho = {rank('consensus'):.3f}"),
        ("C7 truth beats each serve-noise level significantly (95% CI > 0)",
         bool((d_truth.loc[sig, "ci_lo"] > 0).all()),
         ", ".join(f"{m[-4:]}: [{d_truth.loc[m, 'ci_lo']:.2f}, {d_truth.loc[m, 'ci_hi']:.2f}]" for m in sig)),
        ("C8 courtsiders always cost the MM, measured by markout vs the reference (every forecaster)",
         bool((cps["truth"]["latency_markout_ref"] < 0).all()),
         f"max = {cps['truth']['latency_markout_ref'].max():.3f}/match"),
        ("C9 settlement split by counterparty is biased by informed flow (truth MM: courtsider "
         "settlement > 0 with informed, < 0 without)",
         bool(attrib.loc[0, "courtsider_settle_with_informed"] > 0 > attrib.loc[0, "courtsider_settle_no_informed"]),
         f"{attrib.loc[0, 'courtsider_settle_with_informed']:.2f} with vs "
         f"{attrib.loc[0, 'courtsider_settle_no_informed']:.2f} without"),
        ("C10 own-price rule flatters frozen prices (held PnL higher than with truth reference)",
         bool(mean.loc["prematch_held", "own"] > mean.loc["prematch_held", "truth"]),
         f"held: own {mean.loc['prematch_held', 'own']:.2f} vs truth {mean.loc['prematch_held', 'truth']:.2f}"),
    ]
    chk = pd.DataFrame(checks, columns=["check", "pass", "detail"])
    for c in checks:
        print(f"  {'PASS' if c[1] else 'FAIL'}  {c[0]}  ({c[2]})")

    bonus = pd.DataFrame({"in_consensus": [m in CONSENSUS for m in mean.index],
                          "pnl_consensus_minus_truth_ref": members_bonus}).rename_axis("model").reset_index()
    attrib.to_csv(out / "attribution_check.csv", index=False)
    table.to_csv(out / "forecaster_quality_and_pnl.csv")
    diffs.to_csv(out / "paired_diffs_vs_truth.csv", index=False)
    chk.to_csv(out / "checks.csv", index=False)
    bonus.to_csv(out / "consensus_bonus.csv", index=False)
    for r, c in cps.items():
        c.to_csv(out / f"pnl_by_counterparty_ref_{r}.csv")
    print(f"done in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
