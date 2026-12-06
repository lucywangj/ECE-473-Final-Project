"""Run every strategy in the grid on every event (both windows) under the base fill model,
plus the fill-model variants for every strategy (cheap enough). Selection happens later in
analyze.py using training-period rows only.

Outputs M3/ws3_mm/results/grid_per_event.parquet-like CSV (gz) and the prepared event cache.
"""
from __future__ import annotations

import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmsim as M  # noqa: E402

OUT = M.ROOT / "M3/ws3_mm/results"
OUT.mkdir(parents=True, exist_ok=True)
M.CACHE.mkdir(parents=True, exist_ok=True)
EV_CACHE = M.CACHE / "events.pkl"
FILLS = ("base", "strict", "lenient")


def build_cache():
    df, coef = M.load_events()
    candles = pd.read_pickle(M.ROOT / "M3/cache/candles_by_ticker.pkl")
    prep = {}
    for r in df.itertuples(index=False):
        g = candles.get(r.ticker)
        if g is None:
            continue
        for w in M.WINDOWS:
            e = M.prep_event(g, r.T, w)
            if e is not None:
                prep[(r.event_ticker, w)] = e
    with open(EV_CACHE, "wb") as f:
        pickle.dump((df, coef, prep), f)
    return df, coef, prep


def work(args):
    key, e, row, strats = args
    rows = []
    if e["n"] == 0:
        for s in strats:
            for fm in FILLS:
                rows.append(dict(event_ticker=key[0], window=key[1], strategy=s["name"], fill=fm,
                                 **M.summarize(e, [], row["y"])[0]))
        return rows
    for s in strats:
        fair, hb, ha = M.quote_params(e, row, s)
        for fm in FILLS:
            fl = M.simulate(e, fair, hb, ha, skew=s["skew"], max_inv=s["max_inv"], fill=fm)
            res, _ = M.summarize(e, fl, row["y"])
            rows.append(dict(event_ticker=key[0], window=key[1], strategy=s["name"], fill=fm, **res))
    return rows


if __name__ == "__main__":
    t0 = time.time()
    if EV_CACHE.exists() and "--rebuild" not in sys.argv:
        with open(EV_CACHE, "rb") as f:
            df, coef, prep = pickle.load(f)
    else:
        df, coef, prep = build_cache()
    print(f"events {len(df)}, event-windows {len(prep)}, prep {time.time() - t0:.0f}s", flush=True)
    strats = M.strategy_grid()
    pd.DataFrame(strats).to_csv(OUT / "strategy_grid.csv", index=False)
    rowd = df.set_index("event_ticker")[["y", "p_ensemble", "st_a", "st_bm", "st_bx"]].to_dict("index")
    tasks = [(k, e, rowd[k[0]], strats) for k, e in prep.items()]
    with Pool(12) as pool:
        res = pool.map(work, tasks, chunksize=20)
    out = pd.DataFrame([r for rr in res for r in rr])
    out.to_csv(OUT / "grid_per_event.csv.gz", index=False)
    print(f"rows {len(out)}, total {time.time() - t0:.0f}s")
