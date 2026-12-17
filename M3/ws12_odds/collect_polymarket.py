"""Collect Polymarket tennis moneyline markets and their 1-minute price history.

Public, unauthenticated endpoints:
  * gamma-api.polymarket.com/events   (event + market metadata, incl. gameStartTime)
  * clob.polymarket.com/prices-history (per-token price series, fidelity in minutes)

Step 1 (`events`): list every closed tennis event ending 2025-06-01 .. today and keep
singles moneyline markets -> data/polymarket/markets.csv.
Step 2 (`history`): for the markets that join a Kalshi event (see pm.py), fetch the price of
outcome 0 from 30 h before the scheduled start to market close at 1-minute fidelity ->
data/polymarket/history/<token>.json (cached; reruns skip what exists).

    python M3/ws12_odds/collect_polymarket.py events
    python M3/ws12_odds/collect_polymarket.py history
"""
from __future__ import annotations

from pathlib import Path
import json
import sys
import time

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "data/polymarket"
GAMMA = "https://gamma-api.polymarket.com/events"
CLOB = "https://clob.polymarket.com/prices-history"
S = requests.Session()
S.headers.update({"User-Agent": "ece473-coursework", "Accept-Encoding": "gzip"})


def _get(url, params, tries=5):
    for k in range(tries):
        try:
            r = S.get(url, params=params, timeout=60)
        except requests.exceptions.RequestException:
            time.sleep(2 ** k)
            continue
        if r.status_code == 200:
            return r.json()
        time.sleep(2 ** k)
    r.raise_for_status()


def collect_events(start="2025-06-01", end=None, step_days=3, limit=500):
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    end = end or today
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    rows = []
    for a in pd.date_range(start, end, freq=f"{step_days}D"):
        b = a + pd.Timedelta(days=step_days)
        cache = OUT / "raw" / f"events_{a:%Y%m%d}.json"
        if cache.exists():
            evs = json.loads(cache.read_text())
        else:
            evs, off = [], 0
            while True:
                page = _get(GAMMA, dict(tag_slug="tennis", closed="true", limit=limit, offset=off,
                                        end_date_min=f"{a:%Y-%m-%d}T00:00:00Z",
                                        end_date_max=f"{b:%Y-%m-%d}T00:00:00Z"))
                evs += page
                if not page:  # the server caps pages (at 100), so stop only on an empty page
                    break
                off += len(page)
                time.sleep(0.3)
            if b <= today:  # never cache a window that is still open (ws21 forward refreshes)
                cache.write_text(json.dumps(evs))
            time.sleep(0.3)
        for e in evs:
            title = e.get("title", "")
            if "doubles" in title.lower() or "/" in title:
                continue
            for m in e.get("markets", []):
                outs, toks = json.loads(m.get("outcomes") or "[]"), json.loads(m.get("clobTokenIds") or "[]")
                # before ~2025-09 match markets have no sportsMarketType and surname-only outcomes
                legacy = (m.get("sportsMarketType") is None and m.get("gameStartTime")
                          and " vs" in (m.get("question") or "") and "Yes" not in outs)
                if m.get("sportsMarketType") != "moneyline" and not legacy:
                    continue
                outs = [o.strip() for o in outs]
                prices = json.loads(m.get("outcomePrices") or "[]")
                if len(outs) != 2 or len(toks) != 2:
                    continue
                rows.append(dict(event_id=e["id"], title=title, question=m.get("question"),
                                 player0=outs[0], player1=outs[1], token0=toks[0], token1=toks[1],
                                 settle0=float(prices[0]) if prices else None,
                                 game_start=m.get("gameStartTime"), closed_time=m.get("closedTime"),
                                 end_date=e.get("endDate"), volume=float(m.get("volumeNum") or m.get("volume") or 0)))
        print(f"{a:%Y-%m-%d}: {len(evs)} events, {len(rows)} singles moneylines so far", flush=True)
    d = pd.DataFrame(rows).drop_duplicates("token0")
    d.to_csv(OUT / "markets.csv", index=False)
    return d


def collect_history(tokens_starts_ends, fidelity=1, pause=0.25):
    (OUT / "history").mkdir(parents=True, exist_ok=True)
    n = 0
    for tok, t0, t1 in tokens_starts_ends:
        f = OUT / "history" / f"{tok}.json"
        if f.exists():
            continue
        h = []
        # ask in 3-day chunks (one request for almost every match)
        for a in range(int(t0), int(t1), 3 * 86400):
            h += _get(CLOB, dict(market=tok, startTs=a, endTs=min(a + 3 * 86400, int(t1)),
                                 fidelity=fidelity)).get("history", [])
            time.sleep(pause)
        f.write_text(json.dumps(h))
        n += 1
        if n % 100 == 0:
            print(f"history: {n} markets fetched", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["events"]:
        collect_events()
    elif sys.argv[1:] == ["history"]:
        sys.path.insert(0, str(HERE))
        from pm import joined_markets
        j = joined_markets()
        gs = pd.to_datetime(j.pm_game_start, utc=True, format="ISO8601")
        ct = pd.to_datetime(j.pm_closed_time, utc=True, format="ISO8601")
        sec = lambda ts: [int(x.timestamp()) for x in ts]  # unit-safe (pandas 3 uses us)
        todo = zip(j.pm_token0, sec(gs - pd.Timedelta(hours=30)), sec(ct))
        print(f"fetching history for {len(j)} joined markets", flush=True)
        collect_history(todo)
    else:
        sys.exit(__doc__)
