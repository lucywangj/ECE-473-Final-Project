"""Turn raw Kalshi pulls into tables.

* ``match_record``: one finished match (players, tournament, result, set scores,
  serve statistics, when each set ended) from a market pair + milestone + live data.
* ``load_bundle``: a pulled event bundle as a match record plus price and trade tables.
* ``kalshi_results``: every WTA match Kalshi listed, as results (for ratings after
  Sackmann's files end).

Side A is always the bundle's focus player (Swiatek in the target pull).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import INTERIM, KALSHI_DIR, KALSHI_MATCH_SERIES
from ..names import last_name_key, norm_name
from ..kalshi.api import to_ts

KDIR = KALSHI_DIR
EDIR = KDIR / "events"
LDIR = KDIR / "live"

ROUND_MAP = {"round of 128": "R128", "round of 64": "R64", "round of 32": "R32", "round of 16": "R16",
             "quarterfinal": "QF", "semifinal": "SF", "final": "F", "group a": "RR", "group b": "RR"}


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


@lru_cache(maxsize=1)
def market_index() -> dict[str, list[dict]]:
    """event_ticker -> its (normally two) match markets."""
    out: dict[str, list[dict]] = {}
    with open(KDIR / f"markets_{KALSHI_MATCH_SERIES}.jsonl", encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            out.setdefault(m["event_ticker"], []).append(m)
    return out


def _details(live) -> dict:
    return ((live or {}).get("live_data") or {}).get("details") or {}


def _title_order(milestone: dict, markets: list[dict]) -> list[str]:
    """Players' last names in the order 'X vs Y' (= competitor 1, competitor 2)."""
    title = (milestone or {}).get("title") or ""
    if " vs " not in title:
        m = re.search(r"the (.+?) vs (.+?) professional", (markets[0].get("rules_primary") or ""))
        if not m:
            return []
        return [norm_name(m.group(1)), norm_name(m.group(2))]
    a, b = title.split(" vs ", 1)
    return [norm_name(a), norm_name(b)]


def _matches_name(short: str, full: str) -> bool:
    full_n = norm_name(full)
    return bool(short) and (full_n.endswith(short) or short in full_n.split(" ") or short == full_n)


def valid_set_scores(sets: list[tuple[int, int]]) -> bool:
    """Every set finished legally and someone won two sets (best of three)."""
    won = [0, 0]
    for a, b in sets:
        hi, lo = max(a, b), min(a, b)
        if not ((hi == 6 and lo <= 4) or (hi == 7 and lo in (5, 6))):
            return False
        won[0 if a > b else 1] += 1
        if max(won) == 2:
            break
    return max(won) == 2 and sum(won) == len(sets)


def _stats(st: dict | None) -> dict:
    st = st or {}
    if not st:
        return {}
    won, lost = _f(st.get("service_points_won")), _f(st.get("service_points_lost"))
    return {"svpt": won + lost, "sv_won": won, "ace": _f(st.get("aces")), "df": _f(st.get("double_faults")),
            "first_in": _f(st.get("first_serve_successful")), "first_won": _f(st.get("first_serve_points_won")),
            "second_won": _f(st.get("second_serve_points_won")), "bp_won": _f(st.get("breakpoints_won")),
            "bp_total": _f(st.get("total_breakpoints")), "points_won": _f(st.get("points_won")),
            "games_won": _f(st.get("games_won")), "max_pts_row": _f(st.get("max_points_in_a_row")),
            "max_games_row": _f(st.get("max_games_in_a_row")), "winners": _f(st.get("groundstroke_winners")),
            "ufe": _f(st.get("groundstroke_unforced_errors")), "tiebreaks_won": _f(st.get("tiebreaks_won"))}


def match_record(event: str, markets: list[dict], milestone: dict | None, live: dict | None,
                 focus: str | None = None, set_markets: list[dict] | None = None) -> dict | None:
    """Everything we know about one finished match, oriented so A = the focus market's player."""
    if len(markets) != 2:
        return None
    markets = sorted(markets, key=lambda m: norm_name(m.get("yes_sub_title")))
    mA = next((m for m in markets if m["ticker"] == focus), markets[0])
    mB = markets[1] if mA is markets[0] else markets[0]
    rA, rB = mA.get("result"), mB.get("result")
    result = 1.0 if (rA == "yes" or rB == "no") and rA != "no" else (0.0 if (rA == "no" or rB == "yes") else np.nan)
    ms = milestone or {}
    det = ms.get("details") or {}
    rules = mA.get("rules_primary") or ""
    tour = det.get("tournament_name")
    if not tour:
        m = re.search(r"in the \d{4} (.+?) (Round Of \d+|Quarterfinal|Semifinal|Final|Qualification.*?|Group \w)\b",
                      rules)
        tour = m.group(1) if m else ""
    rnd_raw = (det.get("round") or "").lower()
    rec = {
        "event_ticker": event, "ticker_a": mA["ticker"], "ticker_b": mB["ticker"],
        "name_a": mA.get("yes_sub_title"), "name_b": mB.get("yes_sub_title"),
        "key_a": norm_name(mA.get("yes_sub_title")), "key_b": norm_name(mB.get("yes_sub_title")),
        "result_a": result, "tournament": tour, "round_raw": det.get("round"),
        "round": ROUND_MAP.get(rnd_raw, "Q" if rnd_raw.startswith("qual") else ""),
        "best_of": int(_f(det.get("best_of")) if not np.isnan(_f(det.get("best_of"))) else 3),
        "sched_start": pd.Timestamp(ms["start_date"]) if ms.get("start_date") else pd.NaT,
        "end": pd.Timestamp(ms["end_date"]) if ms.get("end_date") else pd.NaT,
        "market_open": pd.Timestamp(mA.get("open_time")) if mA.get("open_time") else pd.NaT,
        "market_close": pd.Timestamp(mA.get("close_time")) if mA.get("close_time") else pd.NaT,
        "volume_a": _f(mA.get("volume_fp")), "volume_b": _f(mB.get("volume_fp")),
        "milestone_id": ms.get("id"),
    }
    # ---- live data: map competitor 1/2 onto A/B --------------------------------------
    d = _details(live)
    side = {}
    c1, c2 = d.get("competitor1_id"), d.get("competitor2_id")
    if d and c1 and c2 and c1 != c2:
        order = _title_order(ms, markets)
        if len(order) == 2:
            if _matches_name(order[0], rec["name_a"]) and _matches_name(order[1], rec["name_b"]):
                side = {c1: "a", c2: "b"}
            elif _matches_name(order[0], rec["name_b"]) and _matches_name(order[1], rec["name_a"]):
                side = {c1: "b", c2: "a"}
        win = d.get("winner")
        if win in (c1, c2) and not np.isnan(result):
            by_result = {win: "a" if result == 1 else "b"}
            by_result[c2 if win == c1 else c1] = "b" if result == 1 else "a"
            if side and side != by_result:
                rec["side_conflict"] = True
            side = by_result
        if side:
            comp = {side[c1]: "competitor1", side[c2]: "competitor2"}
            sa = d.get(f"{comp['a']}_round_scores") or []
            sb = d.get(f"{comp['b']}_round_scores") or []
            sets = [(int(x.get("score", 0)), int(y.get("score", 0))) for x, y in zip(sa, sb)]
            rec["set_scores"] = sets
            rec["completed"] = valid_set_scores(sets) and d.get("match_status") in (None, "ended", "closed")
            rec["match_status"] = d.get("match_status")
            rec["seed_a"] = _f(d.get(f"{comp['a']}_seed"))
            rec["seed_b"] = _f(d.get(f"{comp['b']}_seed"))
            for s, c in (("a", comp["a"]), ("b", comp["b"])):
                for k, v in _stats(d.get(f"{c}_statistics")).items():
                    rec[f"{s}_{k}"] = v
    # ---- set markets: when each set ended and who won it --------------------------------
    if set_markets:
        by_set: dict[int, list[dict]] = {}
        for m in set_markets:
            mm = re.search(r"-(\d)$", m["event_ticker"])
            if mm:
                by_set.setdefault(int(mm.group(1)), []).append(m)
        for k, ms_k in sorted(by_set.items()):
            closes = [pd.Timestamp(m["close_time"]) for m in ms_k if m.get("close_time")]
            yes = [m for m in ms_k if m.get("result") == "yes"]
            if not closes or not yes:
                continue
            winner_key = norm_name(yes[0].get("yes_sub_title"))
            rec[f"set{k}_close"] = min(closes)
            rec[f"set{k}_winner"] = 0 if winner_key == rec["key_a"] else (1 if winner_key == rec["key_b"] else -1)
    return rec


# ---- bundles ------------------------------------------------------------------------------
def candle_frame(candles: list[dict]) -> pd.DataFrame:
    def g(d, k):  # historical candles say "close", live ones "close_dollars"
        d = d or {}
        return _f(d.get(k, d.get(f"{k}_dollars")))
    rows = []
    for c in candles:
        rows.append((int(c["end_period_ts"]), g(c.get("yes_bid"), "close"), g(c.get("yes_ask"), "close"),
                     g(c.get("price"), "close"), _f(c.get("volume", c.get("volume_fp")))))
    df = pd.DataFrame(rows, columns=["ts", "bid", "ask", "last", "volume"]).drop_duplicates("ts").sort_values("ts")
    # A missing or 0 bid (missing or 1 ask) means that side of the book is empty: a contract
    # quoted 99c bid with no ask is worth about 99.5c. Only a book empty on both sides has no mid.
    df["bid"] = df["bid"].fillna(0.0).clip(lower=0.0)
    df["ask"] = df["ask"].fillna(1.0).clip(upper=1.0)
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df.loc[(df["bid"] <= 0) & (df["ask"] >= 1), "mid"] = np.nan
    df["spread"] = df["ask"] - df["bid"]
    return df.reset_index(drop=True)


def trade_frame(trades: list[list]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(columns=["ts", "price", "count", "taker_side"])
    df = pd.DataFrame(trades, columns=["created", "price", "count", "taker_side"])
    # seconds since the epoch, whatever resolution pandas picks for the parsed times (pandas 3
    # parses ISO strings to microseconds, so an int64 cast is not nanoseconds any more)
    t = pd.to_datetime(df["created"], utc=True, format="ISO8601")
    df["ts"] = (t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    df["price"] = df["price"].map(_f)
    df["count"] = df["count"].map(_f)
    return df.drop(columns="created").sort_values("ts", kind="stable").reset_index(drop=True)


def load_bundle(path: Path) -> dict:
    b = json.loads(Path(path).read_text(encoding="utf-8"))
    rec = match_record(b["event_ticker"], b["markets"], b.get("milestone"), b.get("live_data"),
                       focus=b.get("focus"), set_markets=b.get("set_markets"))
    candles = {t: candle_frame(c) for t, c in (b.get("candles") or {}).items()}
    trades = trade_frame((b.get("trades") or {}).get(b.get("focus"), []))
    return {"match": rec, "candles": candles, "trades": trades, "focus": b.get("focus")}


def bundle_paths() -> list[Path]:
    return sorted(EDIR.glob("*.json"))


# ---- results for ratings ------------------------------------------------------------------------
def kalshi_results(rebuild: bool = False) -> pd.DataFrame:
    """Every finished WTA match Kalshi listed (from the live-data pull), one row per match."""
    out = INTERIM / "kalshi_results.parquet"
    if out.exists() and not rebuild:
        return pd.read_parquet(out)
    idx = market_index()
    recs = []
    for f in sorted(LDIR.glob("*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        ev = j["event_ticker"]
        rec = match_record(ev, idx.get(ev, []), j.get("milestone"), j.get("live_data"))
        if rec is None or "set_scores" not in rec:
            continue
        rec["set_scores"] = json.dumps(rec["set_scores"])
        recs.append(rec)
    df = pd.DataFrame(recs)
    df.to_parquet(out, index=False)
    return df
