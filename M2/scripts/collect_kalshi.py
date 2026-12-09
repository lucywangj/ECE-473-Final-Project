"""Collect settled Kalshi ATP match markets and their 1-minute price candles.

Public, unauthenticated Kalshi trade API. Raw API responses are cached under
``data/kalshi/raw`` so the run can be interrupted and resumed; flat tables are
written to ``data/kalshi/processed``:

  markets.csv       one row per market (one per player per match): players,
                    competition, round, open/close/settlement times, result, volume
  candles.csv.gz    1-minute candles per market: last-trade OHLC/mean, yes bid and
                    yes ask OHLC, volume, open interest (minutes with no activity
                    are absent)

Kalshi splits data at a "historical cutoff": markets that settled before it are
served from /historical/... endpoints, later ones from the live endpoints.

    python M2/scripts/collect_kalshi.py                    # everything in KXATPMATCH
    python M2/scripts/collect_kalshi.py --since 2026-10-25 # e.g. only Paris onward
    python M2/scripts/collect_kalshi.py --process-only     # rebuild tables from cache
"""
import argparse
import datetime as dt
import gzip
import json
import os
import re
from pathlib import Path
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
BASE = "https://api.elections.kalshi.com/trade-api/v2"
UA = {"User-Agent": "ece473-coursework", "Accept": "application/json"}
CANDLE_WINDOW = 3 * 24 * 3600  # seconds per candlestick request


def _ssl_context():
    for cafile in (os.environ.get("SSL_CERT_FILE"), "/etc/ssl/cert.pem"):
        if cafile and Path(cafile).exists():
            return ssl.create_default_context(cafile=cafile)
    return ssl.create_default_context()


class Client:
    def __init__(self, rate):
        self.ctx = _ssl_context()
        self.min_gap = 1.0 / rate
        self.last = 0.0

    def get(self, path, **params):
        params = {k: v for k, v in params.items() if v not in (None, "")}
        url = BASE + path + ("?" + urllib.parse.urlencode(params) if params else "")
        for attempt in range(8):
            wait = self.min_gap - (time.monotonic() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60, context=self.ctx) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                if e.code not in (429, 500, 502, 503, 504):
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                pass
            time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"giving up on {url}")

    def paginate(self, path, key, **params):
        out, cursor = [], None
        while True:
            d = self.get(path, limit=1000 if key != "events" else 200, cursor=cursor, **params) or {}
            out += d.get(key, [])
            cursor = d.get("cursor")
            if not cursor:
                return out


def ts(s):
    return int(dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def collect(client, series, raw, since):
    cutoff = client.get("/historical/cutoff")
    (raw / "cutoff.json").write_text(json.dumps(cutoff, indent=2))
    cutoff_ts = ts(cutoff["market_settled_ts"])

    events = client.paginate("/events", "events", series_ticker=series)
    write_jsonl(raw / "events.jsonl", events)
    print(f"{len(events)} events", flush=True)

    live = client.paginate("/markets", "markets", series_ticker=series, status="settled")
    hist = client.paginate("/historical/markets", "markets", series_ticker=series)
    by_ticker = {m["ticker"]: dict(m, _source="historical") for m in hist}
    by_ticker.update({m["ticker"]: dict(m, _source="live") for m in live})
    markets = sorted(by_ticker.values(), key=lambda m: m["close_time"])
    if since:
        markets = [m for m in markets if m["close_time"] >= since]
    write_jsonl(raw / "markets.jsonl", markets)
    print(f"{len(markets)} settled markets ({len(live)} live-tier, {len(hist)} historical-tier)", flush=True)

    cdir = raw / "candles"
    cdir.mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(markets):
        out = cdir / f"{m['ticker']}.json"
        if out.exists():
            continue
        settled = m.get("settlement_ts") or m["close_time"]
        historical = ts(settled) < cutoff_ts
        path = (f"/historical/markets/{m['ticker']}/candlesticks" if historical
                else f"/series/{series}/markets/{m['ticker']}/candlesticks")
        start, end = ts(m.get("open_time") or m["created_time"]), ts(m["close_time"]) + 60
        candles = []
        for a in range(start, end, CANDLE_WINDOW):
            d = client.get(path, start_ts=a, end_ts=min(end, a + CANDLE_WINDOW), period_interval=1) or {}
            candles += d.get("candlesticks", [])
        out.write_text(json.dumps({"ticker": m["ticker"], "historical": historical, "candlesticks": candles}))
        if i % 100 == 0:
            print(f"candles {i + 1}/{len(markets)}  {m['ticker']}  {len(candles)} rows", flush=True)


RULE_RE = re.compile(r"If (?P<player>.+?) wins the (?P<match>.+?) professional tennis match in the (?P<event>.+?) after a ball")
ROUND_RE = re.compile(r"(Qualifying.*|Round [Oo]f \d+|\d+(st|nd|rd|th) Round|Round \d+|Round Robin|Quarter ?[Ff]inals?|Semi ?[Ff]inals?|Finals?)$")


def _parse_rules(text):
    """Split 'If X wins the A vs B professional tennis match in the 2026 ATP Paris Final ...'."""
    m = RULE_RE.search(text or "")
    if not m:
        return None, None, None
    event = m["event"].strip()
    if " Group" in event:  # ATP Finals round-robin groups ("... Group A", "... Ivan Lendl Group")
        return m["player"].strip(), event.split(" Men Singles")[0], "Round Robin"
    r = ROUND_RE.search(event)
    rnd = r.group(0) if r else None
    tournament = event[: r.start()].strip() if r else event
    return m["player"].strip(), tournament, rnd


def _f(x):
    return None if x in (None, "") else float(x)


def process(raw, out):
    import pandas as pd

    events = {e["event_ticker"]: e for e in read_jsonl(raw / "events.jsonl")}
    rows = []
    for m in read_jsonl(raw / "markets.jsonl"):
        e = events.get(m["event_ticker"], {})
        player, tournament, rnd = _parse_rules(m.get("rules_primary"))
        rows.append({
            "ticker": m["ticker"], "event_ticker": m["event_ticker"],
            "player": player or m.get("yes_sub_title"),
            "competition": (e.get("product_metadata") or {}).get("competition"),
            "tournament": tournament, "round": rnd, "event_title": e.get("title"),
            "open_time": m.get("open_time"), "close_time": m.get("close_time"),
            "expected_expiration_time": m.get("expected_expiration_time"),
            "occurrence_datetime": m.get("occurrence_datetime"),  # scheduled start (when present)
            "settlement_ts": m.get("settlement_ts"), "result": m.get("result"),
            "settlement_value": _f(m.get("settlement_value_dollars")),
            "volume": _f(m.get("volume_fp")), "status": m.get("status"),
            "tier": m.get("_source"),
        })
    mk = pd.DataFrame(rows)
    # opponent = the other market's player in the same two-market event
    players = mk.groupby("event_ticker")["player"].agg(list)
    mk["n_markets_in_event"] = mk.event_ticker.map(players.str.len())
    mk["opponent"] = [next((q for q in players[e] if q != p), None) for e, p in zip(mk.event_ticker, mk.player)]
    out.mkdir(parents=True, exist_ok=True)
    mk.to_csv(out / "markets.csv", index=False)

    cols = ["ticker", "end_period_ts", "price_open", "price_high", "price_low", "price_close", "price_mean",
            "yes_bid_open", "yes_bid_high", "yes_bid_low", "yes_bid_close",
            "yes_ask_open", "yes_ask_high", "yes_ask_low", "yes_ask_close", "volume", "open_interest"]
    n = 0
    with gzip.open(out / "candles.csv.gz", "wt") as f:
        f.write(",".join(cols) + "\n")
        for p in sorted((raw / "candles").glob("*.json")):
            d = json.loads(p.read_text())
            for c in d["candlesticks"]:
                pr, bid, ask = c.get("price") or {}, c.get("yes_bid") or {}, c.get("yes_ask") or {}
                # older responses: plain numbers; newer (live, ~Oct 2026 on): "<k>_dollars" / "<k>_fp" strings
                g = lambda o, k: o.get(k) if o.get(k) is not None else _f(o.get(f"{k}_dollars"))
                vals = [d["ticker"], c["end_period_ts"],
                        *(g(pr, k) for k in ("open", "high", "low", "close", "mean")),
                        *(g(bid, k) for k in ("open", "high", "low", "close")),
                        *(g(ask, k) for k in ("open", "high", "low", "close")),
                        c.get("volume") if c.get("volume") is not None else _f(c.get("volume_fp")),
                        c.get("open_interest") if c.get("open_interest") is not None else _f(c.get("open_interest_fp"))]
                f.write(",".join("" if v is None else str(v) for v in vals) + "\n")
                n += 1
    print(json.dumps({
        "markets": len(mk), "events": mk.event_ticker.nunique(),
        "markets_with_candles": len(list((raw / "candles").glob("*.json"))), "candle_rows": n,
        "first_close": mk.close_time.min(), "last_close": mk.close_time.max(),
        "results": mk.result.value_counts().to_dict(),
    }, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--series", default="KXATPMATCH")
    ap.add_argument("--since", help="only markets closing on/after this ISO date")
    ap.add_argument("--rate", type=float, default=8.0, help="max requests per second")
    ap.add_argument("--raw", type=Path, default=ROOT / "data/kalshi/raw")
    ap.add_argument("--out", type=Path, default=ROOT / "data/kalshi/processed")
    ap.add_argument("--process-only", action="store_true")
    args = ap.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    if not args.process_only:
        collect(Client(args.rate), args.series, args.raw, args.since)
    process(args.raw, args.out)


if __name__ == "__main__":
    sys.exit(main())
