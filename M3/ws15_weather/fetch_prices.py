"""Polymarket 1-minute price history for every 2026 Australian Open singles moneyline, from 30 h
before the listed start to 1 h after the market closed. The listed start (gameStartTime) of AO
main-draw matches is a placeholder (the session or even round start), so the whole path is needed
to find when the match actually ended. Cached per token in cache/history/ (2-day request chunks)."""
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

HIST = HERE / "cache/history"
CHUNK = pd.Timedelta(days=2)

m = pd.read_csv(OUT / "markets.csv", dtype={"token0": str, "token1": str})
for c in ["game_start", "closed_time"]:
    m[c] = pd.to_datetime(m[c], utc=True, format="mixed")
m = m[m.title.str.startswith("Australian Open") & m.game_start.between("2026-01-08", "2026-02-03")]
m.to_csv(HERE / "cache/ao_markets.csv", index=False)
HIST.mkdir(parents=True, exist_ok=True)
todo = [(t, g - pd.Timedelta(hours=30), c + pd.Timedelta(hours=1))
        for t, g, c in zip(m.token0, m.game_start, m.closed_time) if not (HIST / f"{t}.json").exists()]
print(f"{len(m)} markets, {len(todo)} to fetch", flush=True)


def one(args):
    tok, a, b = args
    h = []
    while a < b:
        e = min(a + CHUNK, b)
        h += _get(CLOB, dict(market=tok, startTs=int(a.timestamp()), endTs=int(e.timestamp()),
                             fidelity=1)).get("history", [])
        a = e
        time.sleep(0.2)
    (HIST / f"{tok}.json").write_text(json.dumps(h))


with ThreadPoolExecutor(4) as ex:
    list(ex.map(one, todo))
print("done", flush=True)
