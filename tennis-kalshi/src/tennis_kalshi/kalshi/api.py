"""A small client for Kalshi's public market-data API.

No API key is needed for anything here. Kalshi splits its data at a cutoff
(``GET /historical/cutoff``): markets settled before it are served from
``/historical/*``; newer ones from the regular endpoints. ``KalshiPublic``
hides that split behind ``markets_for_series``, ``candles`` and ``trades``.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Iterator

import requests

from ..config import HTTP_USER_AGENT, KALSHI_BASE

log = logging.getLogger(__name__)


def to_ts(x) -> int:
    """ISO string or datetime -> unix seconds."""
    if isinstance(x, (int, float)):
        return int(x)
    if isinstance(x, str):
        x = datetime.fromisoformat(x.replace("Z", "+00:00"))
    if x.tzinfo is None:
        x = x.replace(tzinfo=timezone.utc)
    return int(x.timestamp())


class KalshiPublic:
    def __init__(self, base: str = KALSHI_BASE, max_rps: float = 8.0, timeout: float = 30.0, retries: int = 7):
        self.base = base.rstrip("/")
        self.session = requests.Session()
        self.session.headers["User-Agent"] = HTTP_USER_AGENT
        self.min_gap = 1.0 / max_rps
        self.timeout = timeout
        self.retries = retries
        self._last = 0.0
        self._cutoff_ts: int | None = None

    # ---- transport -----------------------------------------------------------
    def get(self, path: str, **params):
        params = {k: v for k, v in params.items() if v is not None}
        for attempt in range(self.retries):
            wait = self.min_gap - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.session.get(self.base + path, params=params, timeout=self.timeout)
            except requests.RequestException as e:  # network blip
                log.warning("network error on %s (%s); retry %d", path, e, attempt)
                time.sleep(min(60, 2 ** attempt))
                continue
            if r.status_code == 429 or r.status_code >= 500:
                log.warning("HTTP %d on %s; backing off", r.status_code, path)
                time.sleep(min(60, 2 ** attempt))
                continue
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"giving up on {path} {params}")

    def paged(self, path: str, key: str, limit: int = 1000, **params) -> Iterator[dict]:
        cursor = None
        while True:
            d = self.get(path, limit=limit, cursor=cursor, **params)
            if not d:
                return
            yield from d.get(key) or []
            cursor = d.get("cursor")
            if not cursor:
                return

    # ---- endpoints -------------------------------------------------------------
    def cutoff_ts(self) -> int:
        """Markets settled before this time live under /historical."""
        if self._cutoff_ts is None:
            d = self.get("/historical/cutoff")
            self._cutoff_ts = to_ts(d["market_settled_ts"])
        return self._cutoff_ts

    def is_historical(self, market: dict) -> bool:
        settled = market.get("settlement_ts") or market.get("close_time")
        return bool(settled) and to_ts(settled) < self.cutoff_ts()

    def markets_for_series(self, series_ticker: str) -> list[dict]:
        """Every market in a series, historical and current, de-duplicated by ticker."""
        out: dict[str, dict] = {}
        for m in self.paged("/historical/markets", "markets", series_ticker=series_ticker):
            out[m["ticker"]] = m
        for status in ("settled", "closed", "open"):
            for m in self.paged("/markets", "markets", series_ticker=series_ticker, status=status):
                out.setdefault(m["ticker"], m)
        return list(out.values())

    def markets_for_event(self, event_ticker: str) -> list[dict]:
        hist = list(self.paged("/historical/markets", "markets", event_ticker=event_ticker))
        if hist:
            return hist
        return list(self.paged("/markets", "markets", event_ticker=event_ticker))

    def candles(self, market: dict, series_ticker: str, start_ts: int, end_ts: int, period: int = 1,
                chunk_minutes: int = 4000) -> list[dict]:
        """1-minute (or hourly/daily) candles, fetched in chunks to stay under page limits."""
        ticker = market["ticker"]
        hist = self.is_historical(market)
        path = (f"/historical/markets/{ticker}/candlesticks" if hist
                else f"/series/{series_ticker}/markets/{ticker}/candlesticks")
        out, step = [], chunk_minutes * 60 * period
        t0 = start_ts
        while t0 < end_ts:
            t1 = min(end_ts, t0 + step)
            d = self.get(path, start_ts=t0, end_ts=t1, period_interval=period)
            if d:
                out.extend(d.get("candlesticks") or [])
            t0 = t1
        seen, uniq = set(), []
        for c in out:  # chunk edges can repeat a candle
            if c["end_period_ts"] not in seen:
                seen.add(c["end_period_ts"])
                uniq.append(c)
        return uniq

    def trades(self, market: dict) -> list[dict]:
        ticker = market["ticker"]
        if self.is_historical(market):
            return list(self.paged("/historical/trades", "trades", ticker=ticker))
        return list(self.paged("/markets/trades", "trades", ticker=ticker))

    def milestones(self, **params) -> Iterator[dict]:
        return self.paged("/milestones", "milestones", limit=500, **params)

    def live_data(self, milestone_id: str):
        return self.get(f"/live_data/milestone/{milestone_id}")

    def orderbook(self, ticker: str, depth: int | None = None):
        return self.get(f"/markets/{ticker}/orderbook", depth=depth)
