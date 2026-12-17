"""WTA sample for the late-finish confirmation test (PROTOCOL.md addendum).

  python M3/ws16_edges/wta.py           # join, fetch pre-match candles (cached), -> cache/wta_events.pkl

Kalshi KXWTAMATCH markets (collected with M2/scripts/collect_kalshi.py into data/kalshi_wta/raw;
only markets.jsonl is needed) are joined to Polymarket's scheduled start. Kalshi's
occurrence_datetime is a placeholder, not the start, so it is not used. For one market per event
(alphabetical ticker, as in M3) the 1-minute candles from start - 3 h to start are fetched.
"""
from __future__ import annotations

from pathlib import Path
import json
import re
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M2/scripts"))
sys.path.insert(0, str(ROOT / "M3/ws12_odds"))
from collect_kalshi import Client, _parse_rules, ts  # noqa: E402
from pm import join  # noqa: E402

RAW = ROOT / "data/kalshi_wta/raw"
CANDLES = RAW / "prematch_candles"
SERIES = "KXWTAMATCH"

WTA_TZ = {
    "Wimbledon": "Europe/London", "US Open": "America/New_York", "Australian Open": "Australia/Melbourne",
    "French Open": "Europe/Paris", "Beijing": "Asia/Shanghai", "Wuhan": "Asia/Shanghai", "Miami": "America/New_York",
    "Madrid": "Europe/Madrid", "Rome": "Europe/Rome", "Indian Wells": "America/Los_Angeles",
    "Cincinnati": "America/New_York", "Toronto": "America/Toronto", "Montreal": "America/Toronto",
    "Dubai": "Asia/Dubai", "Iasi": "Europe/Bucharest", "Prague": "Europe/Prague", "Hamburg": "Europe/Berlin",
    "Osaka": "Asia/Tokyo", "Guangzhou": "Asia/Shanghai", "Doha": "Asia/Qatar", "Eastbourne": "Europe/London",
    "Sao Paulo": "America/Sao_Paulo", "Ningbo": "Asia/Shanghai", "Hong Kong": "Asia/Hong_Kong",
    "Chennai": "Asia/Kolkata", "Tokyo": "Asia/Tokyo", "Seoul": "Asia/Seoul", "Bad Homburg": "Europe/Berlin",
    "Washington": "America/New_York", "Charleston": "America/New_York", "Nottingham": "Europe/London",
    "Guadalajara": "America/Mexico_City", "Berlin": "Europe/Berlin", "Brisbane": "Australia/Brisbane",
    "Rouen": "Europe/Paris", "Hobart": "Australia/Hobart", "Adelaide": "Australia/Adelaide",
    "Austin": "America/Chicago", "Auckland": "Pacific/Auckland", "Bogota": "America/Bogota",
    "Athens": "Europe/Athens", "Merida": "America/Merida", "London": "Europe/London",
    "Cluj Napoca": "Europe/Bucharest", "Memphis": "America/Chicago", "Abu Dhabi": "Asia/Dubai",
    "Rabat": "Africa/Casablanca", "S-Hertogenbosch": "Europe/Amsterdam", "Ostrava": "Europe/Prague",
    "Linz": "Europe/Vienna", "Monterrey": "America/Monterrey", "Singapore": "Asia/Singapore",
    "Stuttgart": "Europe/Berlin", "Strasbourg": "Europe/Paris", "Jiujiang": "Asia/Shanghai",
    "Finals": "Asia/Riyadh",
}
# Polymarket title prefixes (fallback when Kalshi's rules do not name the event)
PM_ALIASES = {
    "Wimbledon WTA": "Wimbledon", "US Open WTA": "US Open", "Roland Garros WTA": "French Open",
    "Australian Open Women's": "Australian Open", "National Bank Open": "Montreal", "Omnia Tennis Cup": "Montreal",
    "Cincinnati Open": "Cincinnati", "Mubadala Citi DC Open": "Washington", "China Open": "Beijing",
    "Wuhan Tennis Open": "Wuhan", "Toray Pan Pacific Open": "Tokyo", "Korea Open": "Seoul",
    "Ningbo Open": "Ningbo", "Japan Open": "Osaka", "Guangzhou Open": "Guangzhou", "Hong Kong Open": "Hong Kong",
    "Chennai Open": "Chennai", "SP Open": "Sao Paulo", "Guadalajara Open": "Guadalajara",
    "Jiujiang Open": "Jiujiang", "WTA Finals": "Finals", "Bad Homburg Open": "Bad Homburg",
    "Hamburg Open": "Hamburg", "Prague Open": "Prague", "Iasi Open": "Iasi", "Berlin Tennis Open": "Berlin",
    "Eastbourne Open": "Eastbourne", "Lexus Eastbourne Open": "Eastbourne",
}
RULE_EVENT = re.compile(r"in the (?:(?:19|20)\d\d )?(.+?) (?:professional tennis|after a ball)")


def venue_of(rules: str | None, pm_title: str | None):
    g = RULE_EVENT.search(rules or "")
    if g:
        raw = g.group(1)
        if "Billie Jean King" in raw:
            return None  # team event, venue varies
        if "Finals" in raw and ("WTA" in raw or raw.strip().startswith("Finals")):
            return "Finals"
        for k in sorted(WTA_TZ, key=len, reverse=True):
            if k in raw:
                return k
    pre = str(pm_title or "").split(":")[0].strip()
    if pre in PM_ALIASES:
        return PM_ALIASES[pre]
    return next((k for k in sorted(WTA_TZ, key=len, reverse=True) if k in pre), None)


def load_events() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(all two-market settled WTA markets with close times, one row per event joined to Polymarket)."""
    ms = pd.DataFrame([json.loads(line) for line in open(RAW / "markets.jsonl")])
    ms = ms[ms.result.isin(["yes", "no"])]
    ms = ms[ms.groupby("event_ticker").ticker.transform("size") == 2].copy()
    ms["player"] = [(_parse_rules(r)[0] or s) for r, s in zip(ms.rules_primary, ms.yes_sub_title)]
    opp = ms.groupby("event_ticker").player.agg(list)
    ms["opponent"] = [next((q for q in opp[e] if q != p), None) for e, p in zip(ms.event_ticker, ms.player)]
    ms["close"] = pd.to_datetime(ms.close_time, format="ISO8601", utc=True).dt.tz_localize(None)
    ms["settle"] = pd.to_datetime(ms.settlement_ts.fillna(ms.close_time), format="ISO8601", utc=True).dt.tz_localize(None)
    ev = ms.sort_values("ticker").groupby("event_ticker", as_index=False).first()
    pmk = pd.read_csv(ROOT / "data/polymarket/markets.csv", dtype={"token0": str, "token1": str})
    j = join(ev.reset_index(drop=True), pmk)
    j["y"] = (j.result == "yes").astype(int)
    j = j[j.y == j.pm_y].copy()  # drop the rare winner disagreements
    j["start"] = j.pm_gs
    dur = (j.close - j.start) / pd.Timedelta(minutes=1)
    j = j[(dur > 30) & (dur < 300)].copy()  # Polymarket start consistent with Kalshi's close
    j["venue"] = [venue_of(r, t) for r, t in zip(j.rules_primary, j.pm_title)]
    j["tz"] = j.venue.map(WTA_TZ)
    return ms, j.reset_index(drop=True)


def fetch_prematch(j: pd.DataFrame, rate=8.0, workers=4):
    """Parallel requests (the API is latency-bound); total rate stays <= `rate` per second."""
    from concurrent.futures import ThreadPoolExecutor
    import threading
    CANDLES.mkdir(parents=True, exist_ok=True)
    cutoff = ts(Client(rate).get("/historical/cutoff")["market_settled_ts"])
    todo = [r for r in j.itertuples() if not (CANDLES / f"{r.ticker}.json").exists()]
    print(f"{len(todo)} markets to fetch", flush=True)
    local = threading.local()

    def one(r):
        if not hasattr(local, "c"):
            local.c = Client(rate / workers)
        settled = r.settlement_ts or r.close_time
        path = (f"/historical/markets/{r.ticker}/candlesticks" if ts(settled) < cutoff
                else f"/series/{SERIES}/markets/{r.ticker}/candlesticks")
        a = int((r.start - pd.Timedelta(hours=3)).timestamp())
        try:
            d = local.c.get(path, start_ts=a, end_ts=int(r.start.timestamp()), period_interval=1) or {}
        except RuntimeError:  # persistent server error: skip (no price -> event dropped), retried on rerun
            return 1
        (CANDLES / f"{r.ticker}.json").write_text(json.dumps(d.get("candlesticks", [])))
        return 0

    failed = 0
    with ThreadPoolExecutor(workers) as ex:
        for i, f in enumerate(ex.map(one, todo)):
            failed += f
            if i % 250 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    print(f"failed requests: {failed}", flush=True)


def _num(o, k):
    if o is None:
        return np.nan
    v = o.get(k)
    if v is None:
        v = o.get(f"{k}_dollars")
    return np.nan if v in (None, "") else float(v)


def prematch_quote(ticker: str, decision: pd.Timestamp, max_age_min=120):
    """Kalshi bid/ask from the last candle ending at or before `decision` (M3's book filter)."""
    f = CANDLES / f"{ticker}.json"
    if not f.exists():
        return np.nan, np.nan
    best = None
    for cnd in json.loads(f.read_text()):
        t = pd.Timestamp(cnd["end_period_ts"], unit="s")
        bid, ask = _num(cnd.get("yes_bid"), "close"), _num(cnd.get("yes_ask"), "close")
        if t <= decision and np.isfinite(bid) and np.isfinite(ask) and (decision - t) <= pd.Timedelta(minutes=max_age_min):
            if best is None or t > best[0]:
                best = (t, bid, ask)
    if best is None:
        return np.nan, np.nan
    return best[1], best[2]


def main():
    ms, j = load_events()
    print(f"WTA events joined with a plausible Polymarket start: {len(j)}; venue known: {j.tz.notna().sum()}")
    print("unplaced venues:", j[j.tz.isna()].pm_title.str.split(":").str[0].value_counts().head(20).to_dict())
    fetch_prematch(j)
    q = [prematch_quote(t, s - pd.Timedelta(minutes=15)) for t, s in zip(j.ticker, j.start)]
    j["bid"], j["ask"] = [a for a, _ in q], [b for _, b in q]
    j["mid"], j["spread"] = (j.bid + j.ask) / 2, j.ask - j.bid
    j.to_pickle(HERE / "cache/wta_events.pkl")
    ms[["event_ticker", "ticker", "player", "opponent", "close"]].to_pickle(HERE / "cache/wta_markets.pkl")
    ok = (j.bid >= 0.01) & (j.ask <= 0.99) & (j.spread > 0) & (j.spread <= 0.10)
    print(f"valid pre-match book: {ok.sum()} of {len(j)}")


if __name__ == "__main__":
    main()
