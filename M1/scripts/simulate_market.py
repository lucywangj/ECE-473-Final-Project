"""Market-making simulation: one market maker per forecasting model, same order flow.

Reads predictions_<set>.csv.gz from evaluate_models.py, runs simulation/market_maker.py
for each model, spread and seed, and scores the runs with evaluation.metrics.market.

  python M1/scripts/simulate_market.py --set walkforward
  python M1/scripts/simulate_market.py --set paris2026 --seeds 50
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.metrics.market import settle, summarize_market_making  # noqa: E402
from evaluation.schema import KEY  # noqa: E402
from simulation.market_maker import MarketConfig, order_flow, simulate  # noqa: E402

MODELS = ["domain", "domain_elo", "logistic", "point_share", "elo", "constant"]


def main():
    project = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="walkforward", help="walkforward, walkforward_indoor or paris2026")
    ap.add_argument("--results", type=Path, default=project / "M1/results/official")
    ap.add_argument("--out", type=Path, default=project / "M1/results/market")
    ap.add_argument("--spreads", type=float, nargs="+", default=[0.01, 0.02, 0.04])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--noise-rate", type=float, default=MarketConfig.noise_rate)
    ap.add_argument("--informed-rates", type=float, nargs="+", default=[0.02, 0.05, 0.1],
                    help="probability per point that a trader who knows the winner arrives")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    preds = pd.read_csv(args.results / f"predictions_{args.set}.csv.gz").sort_values(KEY).reset_index(drop=True)
    points = preds[KEY + ["date", "match_winner"]]
    outcomes = preds.drop_duplicates("match_id").set_index("match_id")["match_winner"].eq(1).astype(float)
    base = MarketConfig(noise_rate=args.noise_rate)
    rows, per_match = [], []
    for informed, spread in [(i, s) for i in args.informed_rates for s in args.spreads]:
        cfg = replace(base, half_spread=spread, informed_rate=informed)
        for seed in range(args.seeds):
            flow = order_flow(preds[KEY], cfg, seed)
            for model in MODELS:
                quotes, trades, marks = simulate(preds[KEY].assign(p1_win=preds[model]), outcomes, cfg, flow)
                s = summarize_market_making(trades, quotes, points, marks)
                rows.append({"model": model, "informed_rate": informed, "half_spread": spread, "seed": seed, **s})
                if seed == 0:
                    per_match.append(settle(trades, points).assign(model=model, informed_rate=informed,
                                                                   half_spread=spread))
    runs = pd.DataFrame(rows)
    cols = ["total_pnl", "mean_pnl", "sharpe_per_match", "hit_rate", "cvar_0.05", "worst_match",
            "max_drawdown", "pnl_per_contract", "volume", "mean_spread", "quote_uptime",
            "mean_max_abs_inventory", "markout_1", "markout_20"]
    group = ["informed_rate", "half_spread", "model"]
    summary = runs.groupby(group)[cols].mean()
    summary["total_pnl_sd_over_seeds"] = runs.groupby(group).total_pnl.std()
    # Same order flow for every model, so compare PnL seed by seed (paired) against the domain model.
    ref = runs[runs.model.eq("domain")].set_index(["informed_rate", "half_spread", "seed"]).total_pnl
    diff = runs.total_pnl - runs.set_index(["informed_rate", "half_spread", "seed"]).index.map(ref).to_numpy()
    paired = runs.assign(d=diff).groupby(group).d
    summary["pnl_minus_domain"] = paired.mean()
    summary["pnl_minus_domain_se"] = paired.std() / max(args.seeds, 1) ** 0.5
    summary = summary.sort_values(group[:2] + ["total_pnl"], ascending=[True, True, False])
    runs.to_csv(args.out / f"runs_{args.set}.csv", index=False)
    summary.to_csv(args.out / f"summary_{args.set}.csv")
    pd.concat(per_match).to_csv(args.out / f"per_match_{args.set}.csv", index=False)
    print(f"{args.set}: {preds.match_id.nunique()} matches, {len(preds)} points, {args.seeds} seeds; "
          f"noise_rate={base.noise_rate}")
    print(summary[["total_pnl", "total_pnl_sd_over_seeds", "pnl_minus_domain", "pnl_minus_domain_se",
                   "sharpe_per_match", "cvar_0.05", "pnl_per_contract", "markout_20"]].to_string(float_format="%.3f"))


if __name__ == "__main__":
    main()
