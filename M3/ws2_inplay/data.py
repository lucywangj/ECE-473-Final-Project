"""Load charted point sequences + out-of-sample in-play predictions and join them to Kalshi.

Point sources (both have walk-forward M2 predictions, so nothing is refit here):
  * Paris Masters 2026 (TennisRace score sequences), M2/results/paris
  * MCP tour-level hard-court matches 2025-01..2026-03, M2/results/historical
    (only those on/after Kalshi's coverage start can match)

Prediction convention: predictions_*.csv.gz row `pt = k` is the forecast after k points
(before point k+1); points.csv.gz row `pt = k` is point k (1-based).
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M1"))
sys.path.insert(0, str(ROOT / "M3"))
from paris_forecast.tml import name_key  # noqa: E402
from kalshi_bench.kalshi import load_markets, _short  # noqa: E402

MODELS = ["domain", "logistic", "point_share", "elo"]


def load_points_and_preds():
    sets = []
    for tag, mdir, pfile in [
        ("paris2026", ROOT / "M2/results/paris", ROOT / "data/paris_2026/processed/points.csv.gz"),
        ("mcp", ROOT / "M2/results/historical", ROOT / "data/processed/points.csv.gz"),
    ]:
        mt = pd.read_csv(mdir / "matches.csv")
        mt["source"] = tag
        pts = pd.read_csv(pfile)
        pts = pts[pts.match_id.isin(mt.match_id)]
        pr = None
        for m in MODELS:
            x = pd.read_csv(mdir / f"predictions_{m}.csv.gz").rename(columns={"p1_win": f"p_{m}"})
            pr = x if pr is None else pr.merge(x, on=["match_id", "pt"])
        sets.append((mt, pts, pr))
    mt = pd.concat([s[0] for s in sets], ignore_index=True)
    pts = pd.concat([s[1] for s in sets], ignore_index=True)
    pr = pd.concat([s[2] for s in sets], ignore_index=True)
    mt["date"] = pd.to_datetime(mt.date)
    return mt, pts, pr


def match_kalshi(mt: pd.DataFrame) -> pd.DataFrame:
    """One Kalshi event per charted match (same two players, settlement within -1..+3 days of
    the charted date). Returns mt rows with event/ticker/settle and yes_is_p1."""
    km = load_markets()
    km["sd"] = km.settle.dt.normalize()
    idx = {}
    for i, (a, b) in enumerate(zip(km.k1, km.k2)):
        for key in (frozenset((a, b)), frozenset((_short(a), _short(b)))):
            idx.setdefault(key, []).append(i)
    rows = []
    for r in mt.itertuples(index=False):
        a, b = name_key(r.p1), name_key(r.p2)
        cands = idx.get(frozenset((a, b))) or idx.get(frozenset((_short(a), _short(b)))) or []
        best, gap = None, None
        for i in cands:
            g = (km.sd.iat[i] - r.date).days
            if -1 <= g <= 3 and (best is None or abs(g) < gap):
                best, gap = i, abs(g)
        if best is None:
            continue
        k = km.iloc[best]
        yes_is_p1 = name_key(k.player) in (a, _short(a)) or _short(name_key(k.player)) == _short(a)
        rows.append({"match_id": r.match_id, "event_ticker": k.event_ticker, "ticker": k.ticker,
                     "settle": k.settle, "competition": k.competition, "yes_is_p1": bool(yes_is_p1),
                     "y_kalshi_p1": int(k.y_kalshi if yes_is_p1 else 1 - k.y_kalshi),
                     "day_gap": gap})
    j = pd.DataFrame(rows)
    out = mt.merge(j, on="match_id")
    out = out.drop_duplicates("event_ticker", keep=False)  # ambiguous joins dropped
    return out


def minute_tape(c: pd.DataFrame, yes_is_p1: bool, t0, t1) -> pd.DataFrame:
    """Per-minute p1-oriented book from candles on [t0, t1] (minute END times), ffilled."""
    c = c[["t", "yes_bid_close", "yes_ask_close", "price_close", "volume"]].copy()
    c = c.drop_duplicates("t", keep="last").set_index("t").sort_index()
    grid = pd.date_range(pd.Timestamp(t0).ceil("min"), pd.Timestamp(t1).floor("min"), freq="min")
    full = c.reindex(c.index.union(grid))
    full[["yes_bid_close", "yes_ask_close"]] = full[["yes_bid_close", "yes_ask_close"]].ffill()
    full["volume"] = full["volume"].fillna(0)
    full = full.loc[grid]
    bid, ask = full.yes_bid_close.values, full.yes_ask_close.values
    if not yes_is_p1:
        bid, ask = 1 - ask, 1 - bid
    out = pd.DataFrame({"t": grid, "bid": bid, "ask": ask, "volume": full.volume.values})
    out["spread"] = out.ask - out.bid
    out["mid"] = (out.bid + out.ask) / 2
    ok = (out.bid >= 0.0) & (out.ask <= 1.0) & (out.spread <= 0.15) & (out.spread >= 0)
    out.loc[~ok, "mid"] = np.nan
    return out


RAW_CANDLES = ROOT / "data/kalshi/raw/candles"


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def raw_candles(ticker: str) -> pd.DataFrame | None:
    """Re-parse a raw candle JSON. Needed because Kalshi's newer responses (from ~2026-09-29)
    use *_dollars / *_fp fields, which M2/scripts/collect_kalshi.py does not read, so those
    candles are all-NaN in candles.csv.gz / candles_by_ticker.pkl."""
    import json
    p = RAW_CANDLES / f"{ticker}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    rows = []
    for c in d["candlesticks"]:
        pr, b, a = c.get("price") or {}, c.get("yes_bid") or {}, c.get("yes_ask") or {}
        g = lambda dct, k: _f(dct.get(k)) if dct.get(k) is not None else _f(dct.get(k + "_dollars"))  # noqa: E731
        vol = c.get("volume")
        rows.append({"end_period_ts": c["end_period_ts"], "price_high": g(pr, "high"),
                     "price_low": g(pr, "low"), "price_close": g(pr, "close"),
                     "yes_bid_close": g(b, "close"), "yes_ask_close": g(a, "close"),
                     "volume": _f(vol) if vol is not None else _f(c.get("volume_fp"))})
    out = pd.DataFrame(rows)
    out["t"] = pd.to_datetime(out.end_period_ts, unit="s")
    return out


def get_candles(ticker: str, cache: dict) -> pd.DataFrame:
    c = cache.get(ticker)
    if c is None or c.yes_bid_close.notna().sum() == 0:
        r = raw_candles(ticker)
        if r is not None:
            return r
    return c
