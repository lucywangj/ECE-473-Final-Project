"""Collect Bluesky posts naming each player before each Kalshi-matched match.

Window per (event, player): [T - 48h, T - 60min], T = pre-match decision time (M3).
A post is kept only if BOTH its server index time and its claimed createdAt are inside
the window (createdAt is client-set and can be backdated; indexedAt is server time).
Raw search results are cached per query, so the run can stop and resume.

    python M3/ws4_bluesky/collect.py --limit-events 20     # timing sample
    python M3/ws4_bluesky/collect.py                        # everything
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import unicodedata

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bsky import Client, ROOT  # noqa: E402

RAW = ROOT / "data/bluesky/raw"
OUT = ROOT / "data/bluesky/posts.pkl"


def norm(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()


def events():
    df = pd.read_pickle(ROOT / "M3/cache/preds.pkl")
    ok = (df.bid >= 0.01) & (df.ask <= 0.99) & (df.spread > 0) & (df.spread <= 0.10) & (df.quote_age_min <= 120)
    df = df[ok].copy()
    df = df.sort_values("vol_24h_pre", ascending=False)  # most liquid first
    return df[["event_ticker", "player", "opponent", "T", "settle"]].reset_index(drop=True)


def iso(ts):
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-events", type=int)
    ap.add_argument("--max-pages", type=int, default=3)
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    ev = events()
    if args.limit_events:
        ev = ev.head(args.limit_events)
    c = Client(min_gap=0.4)
    rows, t0, n_req = [], time.time(), 0
    for i, r in enumerate(ev.itertuples(index=False)):
        lo, hi = r.T - pd.Timedelta(hours=48), r.T - pd.Timedelta(minutes=60)
        for side, name in (("yes", r.player), ("no", r.opponent)):
            key = hashlib.sha1(f"{name}|{iso(lo)}|{iso(hi)}".encode()).hexdigest()[:16]
            f = RAW / f"{key}.json"
            if f.exists():
                posts = json.loads(f.read_text())
            else:
                posts = c.search(name, since=iso(lo), until=iso(hi), max_pages=args.max_pages)
                n_req += 1
                f.write_text(json.dumps(posts))
            surname = norm(name.split()[-1])
            for p in posts:
                rec = p.get("record", {})
                text = rec.get("text", "")
                created = pd.to_datetime(rec.get("createdAt"), utc=True, errors="coerce")
                indexed = pd.to_datetime(p.get("indexedAt"), utc=True, errors="coerce")
                if pd.isna(created) or pd.isna(indexed):
                    continue
                created, indexed = created.tz_localize(None), indexed.tz_localize(None)
                if not (lo <= created <= hi and lo <= indexed <= hi):
                    continue
                if surname not in norm(text):
                    continue
                rows.append(dict(event_ticker=r.event_ticker, side=side, name=name, T=r.T,
                                 uri=p.get("uri"), author=p["author"].get("handle"),
                                 created=created, indexed=indexed, ts=max(created, indexed),
                                 text=text, langs=",".join(rec.get("langs") or []),
                                 likes=p.get("likeCount", 0), reposts=p.get("repostCount", 0),
                                 hit_cap=len(posts) >= 100 * args.max_pages))
        if (i + 1) % 50 == 0 or i + 1 == len(ev):
            print(f"[{time.time()-t0:6.0f}s] events {i+1}/{len(ev)}  new queries {n_req}  posts kept {len(rows)}", flush=True)
    out = pd.DataFrame(rows).drop_duplicates(["event_ticker", "side", "uri"])
    out.to_pickle(OUT if not args.limit_events else OUT.with_name("posts_sample.pkl"))
    print(out.groupby("side").size().to_dict(), "events with any post:", out.event_ticker.nunique(), "/", len(ev))


if __name__ == "__main__":
    main()
