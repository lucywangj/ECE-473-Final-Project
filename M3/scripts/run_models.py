"""Walk-forward predictions for every Kalshi-matched event -> M3/cache/preds.pkl."""
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M3"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from kalshi_bench.models import walk_forward  # noqa: E402

feat = pd.read_pickle(ROOT / "M3/cache/features.pkl")
mm = pd.read_pickle(ROOT / "M3/cache/matched.pkl")
# Features are oriented to TML p1; the Kalshi row uses the same feature columns (from the
# joined TML row), so predict P(p1 wins) and flip where the YES player is p2.
test = mm.copy()
test["date"] = test.date  # TML estimated match date (feature row)
# training cut-off must respect the real settlement time too
blocks = []
for start in pd.date_range("2025-06-01", pd.Timestamp.today().normalize(), freq="MS"):  # monthly refits through this month
    blocks.append((start, start + pd.offsets.MonthBegin(1)))
t0 = time.time()
p = walk_forward(feat, test.assign(date=test.settle.dt.normalize()), blocks,
                 log=lambda s: print(f"[{time.time()-t0:5.0f}s] {s}", flush=True))
for c in p.columns:
    test[f"p_{c}"] = np.where(test.yes_is_p1, p[c], 1 - p[c])
test.to_pickle(ROOT / "M3/cache/preds.pkl")
print(test[[c for c in test.columns if c.startswith("p_")]].describe().T)
