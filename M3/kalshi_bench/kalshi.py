"""Join settled Kalshi ATP match markets to TML matches and read the pre-match book.

For each Kalshi event we keep one market ("YES = player X wins"), find the TML match
between the same two players in a tournament whose dates cover the settlement, and
read Kalshi's best bid / ask at a pre-match decision time

    T = settlement_ts - match_minutes (from TML) - buffer

Because settlement happens after the last point, T is at least `buffer` minutes before
the first ball whenever TML's duration is right, so the quote is a pre-match quote.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M1"))
from paris_forecast.tml import name_key  # noqa: E402

KDIR = ROOT / "data/kalshi/processed"


def _short(k: str) -> str:
    parts = k.split()
    return f"{parts[0][0]} {parts[-1]}" if parts else k


def load_markets() -> pd.DataFrame:
    m = pd.read_csv(KDIR / "markets.csv")
    m = m[m.result.isin(["yes", "no"]) & (m.n_markets_in_event == 2)].copy()
    m["settle"] = pd.to_datetime(m.settlement_ts, format="ISO8601", utc=True).dt.tz_localize(None)
    m["open"] = pd.to_datetime(m.open_time, format="ISO8601", utc=True).dt.tz_localize(None)
    # one market per event: deterministic choice (alphabetical ticker)
    m = m.sort_values("ticker").groupby("event_ticker", as_index=False).first()
    m["y_kalshi"] = (m.result == "yes").astype(int)
    m["k1"], m["k2"] = m.player.map(name_key), m.opponent.map(name_key)
    return m


def match_to_features(m: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    f = f[f.date >= "2025-05-01"].copy()
    f["k1"], f["k2"] = f.p1.map(name_key), f.p2.map(name_key)
    idx = {}
    for i, (a, b, s1, s2) in enumerate(zip(f.k1, f.k2, f.k1.map(_short), f.k2.map(_short))):
        for key in (frozenset((a, b)), frozenset((s1, s2))):
            idx.setdefault(key, []).append(i)
    out = []
    starts, dates = f.tourney_start.values, f.date.values
    for r in m.itertuples(index=False):
        cands = idx.get(frozenset((r.k1, r.k2))) or idx.get(frozenset((_short(r.k1), _short(r.k2)))) or []
        sd = np.datetime64(r.settle.normalize())
        best, bestgap = None, None
        for i in cands:
            if starts[i] - np.timedelta64(5, "D") <= sd <= starts[i] + np.timedelta64(17, "D"):
                gap = abs((dates[i] - sd) / np.timedelta64(1, "D"))
                if best is None or gap < bestgap:
                    best, bestgap = i, gap
        if best is not None:
            out.append((r.event_ticker, best))
    j = pd.DataFrame(out, columns=["event_ticker", "fi"])
    fr = f.iloc[j.fi.values].reset_index(drop=True)
    fr["event_ticker"] = j.event_ticker.values
    mm = m.merge(fr, on="event_ticker", suffixes=("", "_f"))
    # orient: is the Kalshi YES player TML's p1?
    mm["yes_is_p1"] = (mm.k1 == mm.k1_f) | (mm.k1.map(_short) == mm.k1_f.map(_short))
    mm["y_tml"] = np.where(mm.yes_is_p1, mm.y, 1 - mm.y)
    mm["y"] = mm.y_kalshi
    return mm


def load_candles(tickers) -> dict[str, pd.DataFrame]:
    cols = ["ticker", "end_period_ts", "price_low", "price_high", "price_close",
            "yes_bid_close", "yes_ask_close", "volume"]
    c = pd.read_csv(KDIR / "candles.csv.gz", usecols=cols)
    c = c[c.ticker.isin(set(tickers))]
    c["t"] = pd.to_datetime(c.end_period_ts, unit="s")
    c = c.sort_values(["ticker", "t"])
    return {k: g.reset_index(drop=True) for k, g in c.groupby("ticker", sort=False)}


def prematch_quotes(mm: pd.DataFrame, candles, buffer_min=15) -> pd.DataFrame:
    mm = mm.copy()
    mm["T"] = mm.settle - pd.to_timedelta(mm.minutes.fillna(150) + buffer_min, unit="m")
    rec = []
    for r in mm.itertuples(index=False):
        g = candles.get(r.ticker)
        if g is None:
            rec.append((np.nan,) * 7)
            continue
        q = g[(g.t <= r.T) & g.yes_bid_close.notna()]
        q = q[(q.yes_ask_close > 0) & (q.yes_ask_close < 1) | (q.yes_bid_close > 0)]
        if q.empty:
            rec.append((np.nan,) * 7)
            continue
        last = q.iloc[-1]
        bid, ask = last.yes_bid_close, last.yes_ask_close
        pre = g[(g.t <= r.T) & (g.t > r.T - pd.Timedelta(hours=24))]
        # in-play volatility check: abs mid change over first 30 min after estimated start
        start = r.T + pd.Timedelta(minutes=buffer_min)
        ip = g[(g.t > start) & (g.t <= start + pd.Timedelta(minutes=30))]
        ip_mid = ((ip.yes_bid_close + ip.yes_ask_close) / 2).dropna()
        pre30 = g[(g.t > r.T - pd.Timedelta(minutes=30)) & (g.t <= r.T)]
        pre_mid = ((pre30.yes_bid_close + pre30.yes_ask_close) / 2).dropna()
        rec.append((bid, ask, (r.T - last.t).total_seconds() / 60, pre.volume.sum(),
                    ip_mid.diff().abs().sum() if len(ip_mid) > 1 else np.nan,
                    pre_mid.diff().abs().sum() if len(pre_mid) > 1 else np.nan,
                    g.volume.sum()))
    q = pd.DataFrame(rec, columns=["bid", "ask", "quote_age_min", "vol_24h_pre", "path_inplay30",
                                   "path_pre30", "vol_total"])
    mm = pd.concat([mm.reset_index(drop=True), q], axis=1)
    mm["mid"] = (mm.bid + mm.ask) / 2
    mm["spread"] = mm.ask - mm.bid
    return mm
