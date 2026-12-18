"""Pull Kalshi data for WTA matches. Public endpoints only; no API key.

Stages (each one is resumable: finished files are skipped):

    python -I scripts/pull_kalshi.py markets
        every KXWTAMATCH market, historical and current
        -> data/raw/kalshi/markets_KXWTAMATCH.jsonl

    python -I scripts/pull_kalshi.py events --players target
    python -I scripts/pull_kalshi.py events --players top20 --no-trades
        for each chosen match: its milestone (start time, Sportradar id, set-market tickers),
        1-minute candles for both players' markets, trades in the focus player's market,
        the set-winner markets, and Kalshi's live-data record
        -> data/raw/kalshi/events/<event_ticker>.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone

from tennis_kalshi.config import (KALSHI_DIR, KALSHI_MATCH_SERIES, KALSHI_SET_SERIES, PLAYERS)
from tennis_kalshi.kalshi.api import KalshiPublic, to_ts
from tennis_kalshi.names import norm_name

KDIR = KALSHI_DIR
EDIR = KDIR / "events"
MARKETS_FILE = KDIR / f"markets_{KALSHI_MATCH_SERIES}.jsonl"
EARLIEST = "2025-06-01T00:00:00Z"
PRE_OPEN_PAD_S = 0          # candles from market open...
POST_CLOSE_PAD_S = 120      # ...to two minutes after close

log = logging.getLogger("pull_kalshi")


def stage_markets(api: KalshiPublic) -> None:
    KDIR.mkdir(parents=True, exist_ok=True)
    markets = api.markets_for_series(KALSHI_MATCH_SERIES)
    with open(MARKETS_FILE, "w", encoding="utf-8") as f:
        for m in markets:
            f.write(json.dumps(m) + "\n")
    print(f"{len(markets)} markets -> {MARKETS_FILE}")


def load_markets() -> list[dict]:
    with open(MARKETS_FILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def events_for_players(markets: list[dict], players: set[str]) -> dict[str, dict]:
    """event_ticker -> {"markets": [...], "focus": ticker of a chosen player's market}."""
    by_event: dict[str, list[dict]] = {}
    for m in markets:
        if to_ts(m.get("open_time") or m["close_time"]) < to_ts(EARLIEST):
            continue
        by_event.setdefault(m["event_ticker"], []).append(m)
    chosen = {}
    for ev, ms in by_event.items():
        focus = [m for m in ms if norm_name(m.get("yes_sub_title")) in players]
        if focus and len(ms) == 2:
            # if both players are chosen, focus on the one listed first alphabetically (stable)
            focus.sort(key=lambda m: norm_name(m.get("yes_sub_title")))
            chosen[ev] = {"markets": ms, "focus": focus[0]["ticker"]}
    return chosen


def compact_trades(trades: list[dict]) -> list[list]:
    return [[t["created_time"], t["yes_price_dollars"], t["count_fp"], t.get("taker_side")] for t in trades]


def pull_event(api: KalshiPublic, ev: str, info: dict, with_trades: bool) -> dict:
    ms = info["markets"]
    milestone = next((x for x in api.milestones(related_event_ticker=ev)
                      if str(x.get("type", "")).startswith("tennis")), None)
    out = {"event_ticker": ev, "pulled_at": datetime.now(timezone.utc).isoformat(), "focus": info["focus"],
           "markets": ms, "milestone": milestone, "candles": {}, "trades": {}, "set_markets": [], "live_data": None}
    for m in ms:
        t0 = to_ts(m.get("open_time") or m["close_time"]) - PRE_OPEN_PAD_S
        t1 = to_ts(m["close_time"]) + POST_CLOSE_PAD_S
        out["candles"][m["ticker"]] = api.candles(m, KALSHI_MATCH_SERIES, t0, t1, period=1)
        if with_trades and m["ticker"] == info["focus"]:
            out["trades"][m["ticker"]] = compact_trades(api.trades(m))
    set_events = []
    if milestone:
        set_events = [e for e in milestone.get("primary_event_tickers", []) if e.startswith(KALSHI_SET_SERIES)]
        try:
            out["live_data"] = api.live_data(milestone["id"])
        except Exception as e:  # live data is a bonus; never fail the event for it
            log.warning("live data failed for %s: %s", ev, e)
    else:  # fall back to the naming pattern KXWTASETWINNER-<code>-<n>
        code = ev.split("-", 1)[1]
        set_events = [f"{KALSHI_SET_SERIES}-{code}-{n}" for n in (1, 2, 3, 4, 5)]
    for se in set_events:
        out["set_markets"].extend(api.markets_for_event(se))
    return out


def stage_events(api: KalshiPublic, players_arg: str, with_trades: bool, limit: int | None) -> None:
    EDIR.mkdir(parents=True, exist_ok=True)
    if players_arg == "target":
        players = {norm_name(p) for p in PLAYERS}
    elif players_arg == "top20":
        from tennis_kalshi.data.sackmann import power_sample_names
        players = {norm_name(n) for n in power_sample_names()}
    else:
        players = {norm_name(p) for p in players_arg.split(",")}
    chosen = events_for_players(load_markets(), players)
    todo = [ev for ev in sorted(chosen, reverse=REVERSE) if not (EDIR / f"{ev}.json").exists()]
    print(f"{len(chosen)} matches for {len(players)} players; {len(todo)} still to pull", flush=True)
    for i, ev in enumerate(todo[:limit] if limit else todo, 1):
        try:
            bundle = pull_event(api, ev, chosen[ev], with_trades)
        except Exception as e:
            log.error("failed %s: %s", ev, e)
            continue
        if (EDIR / f"{ev}.json").exists():          # another puller got it first
            continue
        tmp = EDIR / f"{ev}.json.{__import__('os').getpid()}.part"
        tmp.write_text(json.dumps(bundle), encoding="utf-8")
        tmp.replace(EDIR / f"{ev}.json")
        if i % 10 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} {ev}", flush=True)


LDIR = KDIR / "live"
REVERSE = False


def stage_livedata(api: KalshiPublic, limit: int | None) -> None:
    """Milestone + live-data record (final set scores, match statistics) for every WTA match.

    These give results and serve statistics after Sackmann's files end (May 2026),
    plus scheduled start and end times for fatigue features."""
    LDIR.mkdir(parents=True, exist_ok=True)
    events = sorted({m["event_ticker"] for m in load_markets()})
    todo = [ev for ev in events if not (LDIR / f"{ev}.json").exists()]
    print(f"{len(events)} WTA matches; {len(todo)} still to pull", flush=True)
    for i, ev in enumerate(todo[:limit] if limit else todo, 1):
        try:
            ms = next((x for x in api.milestones(related_event_ticker=ev)
                       if str(x.get("type", "")).startswith("tennis")), None)
            live = api.live_data(ms["id"]) if ms else None
        except Exception as e:
            log.error("failed %s: %s", ev, e)
            continue
        (LDIR / f"{ev}.json").write_text(json.dumps({"event_ticker": ev, "milestone": ms, "live_data": live}),
                                         encoding="utf-8")
        if i % 250 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}", flush=True)


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["markets", "events", "livedata"])
    p.add_argument("--players", default="target", help="target | top20 | comma-separated names")
    p.add_argument("--no-trades", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-rps", type=float, default=8.0)
    p.add_argument("--reverse", action="store_true", help="pull from the end of the list (a second puller)")
    a = p.parse_args(argv)
    global REVERSE
    REVERSE = a.reverse
    api = KalshiPublic(max_rps=a.max_rps)
    if a.stage == "markets":
        stage_markets(api)
    elif a.stage == "livedata":
        stage_livedata(api, a.limit)
    else:
        stage_events(api, a.players, with_trades=not a.no_trades, limit=a.limit)


if __name__ == "__main__":
    sys.exit(main())
