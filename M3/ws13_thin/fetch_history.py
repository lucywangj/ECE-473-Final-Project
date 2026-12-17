"""Polymarket 1-minute price history for the joined Challenger markets, from 30 h before the
scheduled start to 3 h after it (one request each, 4 parallel workers, cached per token in
data/polymarket/history/)."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import time

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3/ws12_odds"))
from collect_polymarket import _get, CLOB, OUT  # noqa: E402

j = pd.read_pickle(HERE / "cache/joined.pkl")
(OUT / "history").mkdir(parents=True, exist_ok=True)
todo = [(t, int((g - pd.Timedelta(hours=30)).timestamp()), int((g + pd.Timedelta(hours=3)).timestamp()))
        for t, g in zip(j.pm_token0, j.gs) if not (OUT / "history" / f"{t}.json").exists()]
print(f"{len(todo)} markets to fetch", flush=True)


def one(args):
    tok, a, b = args
    h = _get(CLOB, dict(market=tok, startTs=a, endTs=b, fidelity=1)).get("history", [])
    (OUT / "history" / f"{tok}.json").write_text(json.dumps(h))
    time.sleep(0.2)


with ThreadPoolExecutor(4) as ex:
    for k, _ in enumerate(ex.map(one, todo)):
        if k % 500 == 0:
            print(f"{k} done", flush=True)
print("done", flush=True)
