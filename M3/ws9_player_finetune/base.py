"""Out-of-sample M3 ensemble predictions for every TML match 2019-01-01 .. 2026-11-30 (walk-forward).

    python M3/ws9_player_finetune/base.py   ->  M3/cache/ws9_base.pkl  (match_key, date, p_base = P(p1 wins))
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M3"))
from kalshi_bench.models import make_models, walk_forward  # noqa: E402


def blocks():
    b = [(pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 1}-01-01")) for y in range(2019, 2025)]
    b.append((pd.Timestamp("2025-01-01"), pd.Timestamp("2025-06-01")))
    q = pd.date_range("2025-06-01", "2027-01-01", freq="3MS")
    b += list(zip(q[:-1], q[1:]))
    return b


def main():
    feat = pd.read_pickle(ROOT / "M3/cache/features.pkl")
    test = feat[feat.date >= "2019-01-01"]
    models = {k: v for k, v in make_models().items() if k in ("logistic_full", "gbm", "mlp")}
    t0 = time.time()
    p = walk_forward(feat, test, blocks(), models=models,
                     log=lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True))
    out = test[["match_key", "date"]].copy()
    out["p_base"] = p["ensemble"].values
    out.to_pickle(ROOT / "M3/cache/ws9_base.pkl")
    print("done", out.p_base.notna().sum())


if __name__ == "__main__":
    main()
