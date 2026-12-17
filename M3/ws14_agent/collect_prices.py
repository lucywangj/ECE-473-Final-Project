"""Hourly Kalshi bid/ask candles for every temperature bucket market with target date >= PRICE_START.

Markets settled before Kalshi's historical cutoff are served one at a time from
/historical/markets/{t}/candlesticks; later ones in batches from /markets/candlesticks.
Cached as data/kalshi_ws6/candles/<series>/<ticker>.json (resumable).

    python M3/ws14_agent/collect_prices.py
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from common import DATA, HERE, PRICE_START, RAW, TEST_END, TEST_START, event_date, read_jsonl, temp_series

sys.path.insert(0, str(DATA.parents[1] / "M2/scripts"))
from collect_kalshi import Client, ts  # noqa: E402

OUT = DATA / "candles"


def jobs():
    cutoff = ts(Client(2).get("/historical/cutoff")["market_settled_ts"])
    hist, live = [], []
    for s in temp_series():
        (OUT / s).mkdir(parents=True, exist_ok=True)
        for m in read_jsonl(RAW / s / "markets.jsonl"):
            d = event_date(m["event_ticker"]).isoformat()
            if not (TEST_START <= d <= TEST_END) or (OUT / s / f"{m['ticker']}.json").exists():
                continue
            settled = ts(m.get("settlement_ts") or m["close_time"])
            (hist if settled < cutoff else live).append((s, m))
    # train prices were frozen at what had downloaded (rate limits); test: thin series first, most recent first
    scan = __import__("pandas").read_csv(HERE / "results/series_scan.csv").set_index("series").median_contracts_per_event
    pri = lambda sm: (scan.get(sm[0], 0) >= 10_000, -event_date(sm[1]["event_ticker"]).toordinal())
    return sorted(hist, key=pri), live


def window(m):
    return ts(m.get("open_time") or m["created_time"]), ts(m["close_time"]) + 60


def save(s, ticker, candles):
    (OUT / s / f"{ticker}.json").write_text(json.dumps(candles))


def run_hist(chunk):
    c = Client(1.2)
    for i, (s, m) in enumerate(chunk):
        a, b = window(m)
        d = c.get(f"/historical/markets/{m['ticker']}/candlesticks", start_ts=a, end_ts=b, period_interval=60) or {}
        save(s, m["ticker"], d.get("candlesticks", []))
        if i % 500 == 0:
            print("hist", i, len(chunk), m["ticker"], flush=True)


def run_live(items):
    c = Client(4)
    by_event = {}
    for s, m in items:
        by_event.setdefault((s, m["event_ticker"]), []).append(m)
    for i, ((s, _), ms) in enumerate(by_event.items()):
        a = min(window(m)[0] for m in ms)
        b = max(window(m)[1] for m in ms)
        d = c.get("/markets/candlesticks", market_tickers=",".join(m["ticker"] for m in ms),
                  start_ts=a, end_ts=b, period_interval=60) or {}
        got = {x["market_ticker"]: x["candlesticks"] for x in d.get("markets", [])}
        for m in ms:
            save(s, m["ticker"], got.get(m["ticker"], []))
        if i % 200 == 0:
            print("live", i, len(by_event), flush=True)


if __name__ == "__main__":
    hist, live = jobs()
    print(len(hist), "historical-tier markets,", len(live), "live-tier", flush=True)
    k = 1
    with ThreadPoolExecutor(k + 1) as ex:
        fs = [ex.submit(run_live, live)] + [ex.submit(run_hist, hist[i::k]) for i in range(k)]
        for f in fs:
            f.result()
    print("done", flush=True)
