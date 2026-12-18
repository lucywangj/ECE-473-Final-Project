"""Per-player and pooled results across the 8 players (plan in README.md).

    python -I M3/ws10_player_nets/scripts/pool.py   ->  results/per_player.csv, results/pooled.csv, results/beliefs_all.csv

Per match: Brier = mean over its checkpoints (in play: pre-match + every game end but the last), ours minus
Kalshi. Per player: mean over his matches. Pooled: mean over players; 95% interval from a two-level bootstrap
(resample players, then matches within each resampled player).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tennis_kalshi.config import OUTPUTS, PLAYERS  # noqa: E402
from tennis_kalshi.names import norm_name  # noqa: E402

MIN_TEST = 5


def per_match(d: pd.DataFrame) -> pd.DataFrame:
    d = d.assign(b_o=(d.p_ours - d.y) ** 2, b_k=(d.p_kalshi - d.y) ** 2)
    g = d.groupby("event").agg(b_o=("b_o", "mean"), b_k=("b_k", "mean"), y=("y", "first"))
    g["diff"] = g.b_o - g.b_k
    return g


def boot_two_level(groups: list[np.ndarray], B: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    k = len(groups)
    for b in range(B):
        pick = rng.integers(0, k, k)
        out[b] = np.mean([groups[i][rng.integers(0, len(groups[i]), len(groups[i]))].mean() for i in pick])
    return float(np.mean([g.mean() for g in groups])), float(np.quantile(out, .025)), float(np.quantile(out, .975))


def boot_one(x: np.ndarray, B: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))


def main() -> None:
    rows, pooled_in, beliefs = [], {}, []
    for name in PLAYERS:
        d = OUTPUTS / "players" / norm_name(name).replace(" ", "_")
        if not (d / "summary.csv").exists():
            print("missing", name)
            continue
        cp = pd.read_csv(d / "checkpoints.csv") if (d / "checkpoints.csv").stat().st_size > 1 else pd.DataFrame()
        pre = pd.read_csv(d / "prematch.csv")
        b = pd.read_csv(d / "beliefs_table.csv").assign(player=name)
        beliefs.append(b)
        for cfg in sorted(set(pre.config)):
            parts = []
            if len(cp):
                c = cp[(cp.config == cfg) & (cp.group == "test")]
                parts += [("in play (charted, test)", c), ("charted, pre-match checkpoint only", c[c.kind == "pre"])]
                t = cp[(cp.config == cfg) & (cp.group == "tune")]
                parts += [("in play (charted, tuned on)", t)]
            parts += [("pre-match (all Kalshi, test)", pre[(pre.config == cfg) & (pre.group == "test_prematch")])]
            for lab, dd in parts:
                if dd.empty:
                    continue
                g = per_match(dd)
                m, lo, hi = boot_one(g["diff"].to_numpy())
                enough = not (lab.startswith("in play (charted, test)") and len(g) < MIN_TEST)
                rows.append(dict(player=name, config=cfg, set=lab, matches=len(g), wins=int(g.y.sum()),
                                 brier_ours=g.b_o.mean(), brier_kalshi=g.b_k.mean(), ours_minus_kalshi=m,
                                 lo=lo, hi=hi, enough=enough))
                if enough:
                    pooled_in.setdefault((cfg, lab), []).append(g["diff"].to_numpy())
    per = pd.DataFrame(rows)
    per.to_csv(OUTPUTS / "per_player.csv", index=False)
    pooled = []
    for (cfg, lab), groups in sorted(pooled_in.items()):
        m, lo, hi = boot_two_level(groups)
        pooled.append(dict(config=cfg, set=lab, players=len(groups), matches=int(sum(len(g) for g in groups)),
                           mean_over_players_ours_minus_kalshi=m, lo=lo, hi=hi,
                           players_ours_better=int(sum(g.mean() < 0 for g in groups))))
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(OUTPUTS / "pooled.csv", index=False)
    if beliefs:
        pd.concat(beliefs).to_csv(OUTPUTS / "beliefs_all.csv", index=False)
    pd.set_option("display.width", 250)
    print(per.round(4).to_string(index=False))
    print(pooled.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
