"""Walk-forward model predictions (same models and monthly refits as M3) for the joined
Challenger matches -> cache/preds.pkl with p_<model> = P(Polymarket outcome 0 wins)."""
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3"))
from kalshi_bench.models import walk_forward  # noqa: E402

feat = pd.read_pickle(ROOT / "M3/cache/features.pkl")
j = pd.read_pickle(HERE / "cache/joined.pkl")
blocks = [(s, s + pd.offsets.MonthBegin(1)) for s in pd.date_range("2025-05-01", "2026-12-01", freq="MS")]
t0 = time.time()
p = walk_forward(feat, j.assign(date=j.gs.dt.normalize()), blocks,
                 log=lambda s: print(f"[{time.time()-t0:5.0f}s] {s}", flush=True))
for c in p.columns:
    j[f"p_{c}"] = np.where(j.yes_is_p1, p[c], 1 - p[c])
j.to_pickle(HERE / "cache/preds.pkl")
print(j[[c for c in j.columns if c.startswith("p_")]].describe().T)
