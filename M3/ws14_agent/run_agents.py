"""Harness: fit each agent's frozen model on its train folder and predict the test inputs.

Each model runs in its own subprocess with the workspace as cwd; it never sees test outcomes, and it is
called walk-forward, one (date, kind) at a time, with only feature rows public by that decision time.
Writes results/preds_<agent>.csv (ticker, p) and copies model.py / NOTES.md to agent_models/.

    python M3/ws14_agent/run_agents.py [agent ...]
"""
import json
import shutil
import subprocess
import sys

import pandas as pd

from common import DATA, HERE

AGENTS = DATA / "agents"
TEST_INPUTS = DATA / "built/test_inputs"
RESULTS = HERE / "results"

RUNNER = r'''
import sys, os, numpy as np, pandas as pd
ws, ti, out = sys.argv[1:4]
os.chdir(ws); sys.path.insert(0, ws)
import model
series = set(pd.read_csv("train/series.csv").series)
b = pd.read_csv(os.path.join(ti, "buckets.csv")); b = b[b.series.isin(series)]
f = pd.read_csv(os.path.join(ti, "features.csv"))
keys = set(zip(b.station, b.kind)); f = f[[k in keys for k in zip(f.station, f.kind)]]
fT = pd.to_datetime(f.T_utc)
predict = model.build("train")
# Walk forward: one call per (date, kind). The model sees feature rows whose decision time is
# at or before the group's earliest T (history: last_cli_* of row d+1 is the outcome of day d,
# so later rows would leak), plus the group's own target rows.
parts = []
for (d, k), g in b.groupby(["date", "kind"]):
    t0 = pd.to_datetime(g.T_utc).min()
    tgt = set(zip(g.station, g.kind, g.date))
    own = np.array([x in tgt for x in zip(f.station, f.kind, f.date)])
    ff = f[(fT <= t0) | own].reset_index(drop=True)
    p = pd.Series(predict(ff, g.reset_index(drop=True)))
    parts.append(p.reindex(g.ticker.values))
p = pd.concat(parts).reindex(b.ticker.values)
print("calls", len(parts), "missing", int(p.isna().sum()), "of", len(p))
p.rename("p").rename_axis("ticker").reset_index().to_csv(out, index=False)
'''


def run(name):
    ws = AGENTS / name
    out = RESULTS / f"preds_{name}.csv"
    r = subprocess.run([sys.executable, "-c", RUNNER, str(ws), str(TEST_INPUTS), str(out)],
                       capture_output=True, text=True, timeout=1800)
    print(name, r.returncode, r.stdout.strip()[-300:], r.stderr.strip()[-600:] if r.returncode else "")
    keep = RESULTS.parent / "agent_models" / name
    keep.mkdir(parents=True, exist_ok=True)
    for fn in ("model.py", "NOTES.md"):
        if (ws / fn).exists():
            shutil.copy(ws / fn, keep / fn)


if __name__ == "__main__":
    groups = json.load(open(RESULTS / "assignment.json"))["groups"]
    for name in sys.argv[1:] or groups:
        run(name)
