"""Extend the ws13 Challenger price histories that stop before the match ended (ws13 fetched up to
scheduled start + 3 h). Fetches start + 2.5 h -> start + 18 h into data/polymarket/history_ext/,
leaving ws13's cache unchanged."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import time

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3/ws12_odds"))
sys.path.insert(0, str(HERE))
from collect_polymarket import _get, CLOB, OUT  # noqa: E402
from pm_end import load_history, detect_end  # noqa: E402

EXT = OUT / "history_ext"
EXT.mkdir(parents=True, exist_ok=True)
j = pd.read_pickle(ROOT / "M3/ws13_thin/cache/joined.pkl")
todo = []
for t, g in zip(j.pm_token0, j.gs):
    s = load_history(t)
    if s is not None and detect_end(s) is None and not (EXT / f"{t}.json").exists():
        todo.append((t, int((g + pd.Timedelta(hours=2.5)).timestamp()), int((g + pd.Timedelta(hours=18)).timestamp())))
print(f"{len(todo)} histories to extend", flush=True)


def one(args):
    tok, a, b = args
    h = _get(CLOB, dict(market=tok, startTs=a, endTs=b, fidelity=1)).get("history", [])
    (EXT / f"{tok}.json").write_text(json.dumps(h))
    time.sleep(0.2)


with ThreadPoolExecutor(4) as ex:
    for k, _ in enumerate(ex.map(one, todo)):
        if k % 100 == 0:
            print(f"{k} done", flush=True)
print("done", flush=True)
