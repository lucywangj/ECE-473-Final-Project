"""Scan candidate recurring Kalshi series: settled events, date range, volume per event.

Caches raw settled-market metadata per series under data/kalshi_ws6/raw/<series>/markets.jsonl
and writes M3/ws14_agent/results/series_scan.csv.

    python M3/ws14_agent/scan_series.py
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M2/scripts"))
from collect_kalshi import Client, read_jsonl, write_jsonl  # noqa: E402

RAW = ROOT / "data/kalshi_ws6/raw"
OUT = Path(__file__).resolve().parent / "results"
PAT = re.compile(r"^KX(HIGHT|LOWT|HIGHC|LOWC|HIGH|LOW)[A-Z]+$|^KX(TSAD|TXERCOTPEAKD|SOFRD|DIESELD|AAAGASD)$")


def candidates():
    series = json.load(open(ROOT / "data/kalshi_ws6/series.json", encoding="utf-8"))["series"]
    return sorted(s["ticker"] for s in series if s["frequency"] == "daily" and PAT.match(s["ticker"]))


def fetch(series):
    path = RAW / series / "markets.jsonl"
    if not path.exists():
        c = Client(4)
        live = c.paginate("/markets", "markets", series_ticker=series, status="settled")
        hist = c.paginate("/historical/markets", "markets", series_ticker=series)
        by = {m["ticker"]: dict(m, _source="historical") for m in hist}
        by.update({m["ticker"]: dict(m, _source="live") for m in live})
        write_jsonl(path, sorted(by.values(), key=lambda m: m["close_time"]))
    ms = read_jsonl(path)
    if not ms:
        return {"series": series, "events": 0}
    df = pd.DataFrame([{"event": m["event_ticker"], "close": m["close_time"],
                        "vol": float(m.get("volume_fp") or m.get("volume") or 0),
                        "dollar": float(m.get("dollar_volume") or 0)} for m in ms])
    ev = df.groupby("event").agg(close=("close", "max"), vol=("vol", "sum"), n=("vol", "size"))
    return {"series": series, "events": len(ev), "markets_per_event": ev.n.median(),
            "first": ev.close.min()[:10], "last": ev.close.max()[:10],
            "median_contracts_per_event": ev.vol.median(), "p25": ev.vol.quantile(.25),
            "p75": ev.vol.quantile(.75)}


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    cands = candidates()
    print(len(cands), "candidate series", flush=True)
    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(fetch, cands))
    OUT.mkdir(exist_ok=True)
    df = pd.DataFrame(rows).sort_values("median_contracts_per_event")
    df.to_csv(OUT / "series_scan.csv", index=False)
    print(df.to_string())
