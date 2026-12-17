"""Assemble the time-locked WS14 dataset and the agents' train-only workspaces.

Outputs (data/kalshi_ws6/built/):
  features.csv   one row per (station, kind, date): decision time T and forecast features that
                 were public by T, plus the CLI outcome y
  buckets.csv    one row per Kalshi bucket market: event, series, date, bounds [lo, hi]
                 (inclusive integer °F), bid/ask at T, result
Train view (target date <= TRAIN_END) is copied to each agent workspace; the test view
(TEST_START..TEST_END) is written WITHOUT outcomes to data/kalshi_ws6/built/test_inputs/.

    python M3/ws14_agent/build_dataset.py
"""
import datetime as dt
import json
import math
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from common import (DATA, PRICE_START, RAW, STATIONS, TEST_END, TEST_START, TRAIN_END, decision_time, event_date,
                    kind, read_jsonl, temp_series)

BUILT = DATA / "built"
# NWP cycle (h) and conservative public-availability latency (h) after initialisation
CYCLE = {"ecmwf_ifs025": 6, "gfs_seamless": 6, "icon_seamless": 6, "gem_seamless": 12, "ncep_nbm_conus": 1}
LATENCY = {"ecmwf_ifs025": 7, "gfs_seamless": 5, "icon_seamless": 4, "gem_seamless": 6, "ncep_nbm_conus": 2}
FIRST_DATE = dt.date(2024, 1, 3)


def std_offset(tz):
    return ZoneInfo(tz).utcoffset(dt.datetime(2025, 1, 15))


def bounds(m):
    st, fl, cp = m.get("strike_type"), m.get("floor_strike"), m.get("cap_strike")
    if st == "between":
        return float(fl), float(cp)
    if st == "less":
        return -math.inf, float(cp) - 1
    if st == "greater":
        return float(fl) + 1, math.inf
    code = m["ticker"].rsplit("-", 1)[1]
    x = float(code[1:])
    sub = (m.get("yes_sub_title") or "").lower()
    if code[0] == "B":
        return x - 0.5, x + 0.5
    return (-math.inf, x - 1) if "below" in sub or "<" in sub else (x + 1, math.inf)


def quote_at(candles, t):
    """Last hourly candle ending at or before t (and within 3 h): yes bid/ask close."""
    best = None
    for c in candles:
        e = c["end_period_ts"]
        if e <= t and e > t - 3 * 3600 and (best is None or e > best["end_period_ts"]):
            best = c
    if best is None:
        return np.nan, np.nan, np.nan
    g = lambda o, k: o.get(k) if o.get(k) is not None else o.get(f"{k}_dollars")
    bid, ask = g(best.get("yes_bid") or {}, "close"), g(best.get("yes_ask") or {}, "close")
    f = lambda v: np.nan if v in (None, "") else (float(v) / 100 if isinstance(v, int) else float(v))
    return f(bid), f(ask), (t - best["end_period_ts"]) / 60


def build_buckets(series_map):
    rows = []
    for s, st in series_map.items():
        cdir = DATA / "candles" / s
        for m in read_jsonl(RAW / s / "markets.jsonl"):
            d = event_date(m["event_ticker"])
            if d < FIRST_DATE or d.isoformat() > TEST_END:
                continue
            lo, hi = bounds(m)
            T = decision_time(s, d, st)
            bid = ask = age = np.nan
            p = cdir / f"{m['ticker']}.json"
            if p.exists() and d.isoformat() >= PRICE_START:
                try:
                    bid, ask, age = quote_at(json.loads(p.read_text()), int(T.timestamp()))
                except json.JSONDecodeError:  # truncated by an interrupted download
                    p.unlink()
            rows.append({"series": s, "station": st, "kind": kind(s), "event_ticker": m["event_ticker"],
                         "ticker": m["ticker"], "date": d.isoformat(), "T_utc": T.isoformat(),
                         "lo": lo, "hi": hi, "bid": bid, "ask": ask, "quote_age_min": age,
                         "volume": float(m.get("volume_fp") or m.get("volume") or 0),
                         "result": m.get("result"), "expiration_value": m.get("expiration_value")})
    return pd.DataFrame(rows)


def build_features():
    out = []
    dates = pd.date_range(FIRST_DATE, TEST_END).date
    for st, (_, _, _, tz) in STATIONS.items():
        nwp = pd.read_csv(DATA / "nwp" / f"{st}.csv.gz")
        nwp.index = pd.to_datetime(nwp.time_utc, utc=True)
        cli = pd.read_csv(DATA / "cli" / f"{st}.csv").drop_duplicates("date", keep="last").set_index("date")
        off = std_offset(tz)
        # (date, hour) grid of the CLI day: midnight-to-midnight local standard time
        start = pd.DatetimeIndex([pd.Timestamp(dt.datetime.combine(d, dt.time(0)) - off, tz="UTC") for d in dates])
        hrs = (start.values[:, None] + np.arange(24)[None, :] * np.timedelta64(1, "h")).ravel()
        hrs = pd.DatetimeIndex(hrs, tz="UTC")
        for k in ("high", "low"):
            T = pd.DatetimeIndex([decision_time("KXHIGH" if k == "high" else "KXLOW", d, st) for d in dates])
            Trep = np.repeat(T.values, 24)
            f = pd.DataFrame({"station": st, "kind": k, "date": [d.isoformat() for d in dates],
                              "T_utc": [t.isoformat() for t in T], "doy": [d.timetuple().tm_yday for d in dates]})
            for m in CYCLE:
                val = np.full(len(hrs), np.nan)
                used1 = np.zeros(len(hrs), bool)
                for n in (2, 1):  # pd1 overrides pd2 where pd1 was already public at T
                    v = nwp[f"temperature_2m_previous_day{n}_{m}"].reindex(hrs).values
                    init = (hrs - pd.Timedelta(days=n)).floor(f"{CYCLE[m]}h")
                    ok = ((init + pd.Timedelta(hours=LATENCY[m])).values <= Trep) & ~np.isnan(v)
                    val = np.where(ok, v, val)
                    if n == 1:
                        used1 = ok
                val = val.reshape(-1, 24)
                full = ~np.isnan(val).any(axis=1)
                agg = np.nanmax(val, axis=1) if k == "high" else np.nanmin(val, axis=1)
                f[f"fc_{m}"] = np.where(full, agg, np.nan)
                f[f"pd1_share_{m}"] = np.where(full, used1.reshape(-1, 24).mean(axis=1), np.nan)
            # latest CLI report public at T: yesterday's for highs (T = 06 local), 2 days back for lows
            lag = 1 if k == "high" else 2
            prev = [(d - dt.timedelta(days=lag)).isoformat() for d in dates]
            f["last_cli_date"] = prev
            f["last_cli_high"] = pd.to_numeric(cli.high.reindex(prev), errors="coerce").values
            f["last_cli_low"] = pd.to_numeric(cli.low.reindex(prev), errors="coerce").values
            f["y"] = pd.to_numeric(cli[k].reindex(f.date), errors="coerce").values
            out.append(f)
        print("features", st, flush=True)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    BUILT.mkdir(parents=True, exist_ok=True)
    smap = temp_series()
    b = build_buckets(smap)
    b.to_csv(BUILT / "buckets.csv", index=False)
    print("buckets", b.shape, flush=True)
    f = build_features()
    f.to_csv(BUILT / "features.csv", index=False)
    print("features", f.shape, flush=True)
