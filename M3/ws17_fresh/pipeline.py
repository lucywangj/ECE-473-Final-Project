"""WS17 pipeline: the WS14 harness and scoring, pointed at the WS17 features and agent folders.

    python M3/ws17_fresh/pipeline.py workspaces     # agent sandboxes (train only) + test inputs
    python M3/ws17_fresh/pipeline.py test-inputs    # refresh outcome-free test inputs only
    python M3/ws17_fresh/pipeline.py run [agent..]  # walk-forward predictions -> results/preds_*.csv
    python M3/ws17_fresh/pipeline.py baseline       # Gaussian around NBS txn (non-agent)
    python M3/ws17_fresh/pipeline.py evaluate       # WS14 evaluation + H3 (ws17 vs ws14 agents)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws14_agent"))
import evaluate as ev  # noqa: E402
import make_workspaces as mw  # noqa: E402
import run_agents as ra  # noqa: E402
from common import DATA, TEST_END, TEST_START, TRAIN_END  # noqa: E402

BUILT = DATA / "built_ws17"
AGENTS = DATA / "agents_ws17"
R = HERE / "results"
WS14_R = HERE.parent / "ws14_agent" / "results"


def configure():
    mw.BUILT, mw.AGENTS, mw.HERE = BUILT, AGENTS, HERE
    ra.AGENTS, ra.TEST_INPUTS, ra.RESULTS = AGENTS, BUILT / "test_inputs", R
    ev.R, ev.BUILT = R, BUILT


def baseline():
    """Gaussian around NBS txn with per-(station, kind) linear bias and residual sd fit on train."""
    f = pd.read_csv(BUILT / "features.csv")
    b = pd.read_csv(BUILT / "buckets.csv")
    tr = f[(f.date <= TRAIN_END) & f.mos_nbs.notna() & f.y.notna()]
    params = {}
    for key, g in tr.groupby(["station", "kind"]):
        a, c = np.polyfit(g.mos_nbs, g.y, 1)
        params[key] = (a, c, (g.y - (a * g.mos_nbs + c)).std())
    te = f[(f.date >= TEST_START) & (f.date <= TEST_END)].set_index(["station", "kind", "date"]).mos_nbs
    bt = b[(b.date >= TEST_START) & (b.date <= TEST_END)]
    out = {}
    for r in bt.itertuples():
        m = te.get((r.station, r.kind, r.date), np.nan)
        if np.isnan(m) or (r.station, r.kind) not in params:
            out[r.ticker] = np.nan
            continue
        a, c, s = params[(r.station, r.kind)]
        mu = a * m + c
        out[r.ticker] = norm.cdf((r.hi + 0.5 - mu) / s) - norm.cdf((r.lo - 0.5 - mu) / s)
    pd.Series(out).rename("p").rename_axis("ticker").reset_index().to_csv(R / "preds_simple.csv", index=False)


def h3():
    """Same markets: ws17 agent vs ws14 agent (and vs mid), thin and liquid-common."""
    b, a = ev.load()
    ws14 = pd.concat(pd.read_csv(WS14_R / f"preds_{g}.csv") for g in a["groups"] if g.startswith("agent_"))
    ws14 = ws14.drop_duplicates("ticker").set_index("ticker").p
    b["ws14"] = b.ticker.map(ws14)
    v = b.bid.notna() & b.ask.notna() & (b.ask - b.bid <= 0.10) & (b.ask >= b.bid) & b.ws14.notna() & b.agent.notna()
    d = b[v]
    lines = ["\n== H3: ws17 agent - ws14 agent log-loss (delta < 0: fresher inputs helped) =="]
    for name, g in (("thin", d[d.thin]), ("thin_common", d[d.thin & (d.date >= ev.COMMON_START)]),
                    ("liquid_common", d[~d.thin & (d.date >= ev.COMMON_START)])):
        for k in (None, "high", "low"):
            h = g if k is None else g[g.kind == k]
            x = ev.ll(h.agent.values, h.y.values) - ev.ll(h.ws14.values, h.y.values)
            lines.append(f"{name:14s} {k or 'all':5s} n={len(h):6d} delta={np.round(ev.cluster_ci(x, h.event_ticker.values), 4)}")
    for k in ("high", "low"):
        for t in (True, False):
            h = d[(d.thin == t) & (d.kind == k) & (d.date >= ev.COMMON_START if not t else True)]
            x = ev.ll(h.agent.values, h.y.values) - ev.ll(h.mid.values, h.y.values)
            lines.append(f"vs mid {'thin' if t else 'liquid_common':14s} {k:5s} n={len(h):6d} "
                         f"delta={np.round(ev.cluster_ci(x, h.event_ticker.values), 4)}")
    print("\n".join(lines))
    with open(R / "evaluate_log.txt", "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    configure()
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "workspaces":
        mw.main()
    elif cmd == "test-inputs":
        sys.argv.append("--test-inputs-only")
        mw.main()
    elif cmd == "run":
        import json
        for name in args or json.load(open(R / "assignment.json"))["groups"]:
            ra.run(name)
    elif cmd == "baseline":
        baseline()
    elif cmd == "evaluate":
        ev.main()
        h3()
