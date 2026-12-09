"""Download venue weather from Open-Meteo (free, no key), one request per tournament instance.

* Kalshi events: Historical Forecast API (stitched short-range forecasts), hourly + daily, local time.
* TML outdoor matches since 2016 (heat-response estimation): Archive API (ERA5), daily, local time.

Polite: one request every 1.1 s, generic User-Agent, every response cached under data/weather/raw/
(re-running skips cached requests). On an HTTP 429 the script waits 60 s once, then stops and reports;
re-run later to resume.

    python M3/ws7_conditions/fetch_weather.py [kalshi|tml|all]
"""
from __future__ import annotations

import hashlib
import json
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "M3/ws1_news"))
sys.path.insert(0, str(ROOT / "M3"))
from venues import canada, is_team  # noqa: E402

RAW = ROOT / "data/weather/raw"
UA = {"User-Agent": "Mozilla/5.0 (research script)"}
# python.org builds ship without CA certificates: use the macOS bundle, as M3/ws4_bluesky/bsky.py does
CTX = ssl.create_default_context(cafile="/etc/ssl/cert.pem") if Path("/etc/ssl/cert.pem").exists() else None
DAILY = "temperature_2m_max,apparent_temperature_max,relative_humidity_2m_mean"
HOURLY = "temperature_2m,apparent_temperature,relative_humidity_2m"
URL = {"forecast": "https://historical-forecast-api.open-meteo.com/v1/forecast",
       "archive": "https://archive-api.open-meteo.com/v1/archive"}


class RateLimited(Exception):
    pass


def cache_path(api, lat, lon, d0, d1):
    h = hashlib.sha1(f"{api}|{lat:.4f}|{lon:.4f}|{d0}|{d1}".encode()).hexdigest()[:16]
    return RAW / f"{api}_{h}.json"


def fetch(api, lat, lon, d0, d1):
    p = cache_path(api, lat, lon, d0, d1)
    if p.exists():
        return json.loads(p.read_text()), False
    q = {"latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}", "start_date": d0, "end_date": d1,
         "daily": DAILY, "timezone": "auto"}
    if api == "forecast":
        q["hourly"] = HOURLY
    url = URL[api] + "?" + urllib.parse.urlencode(q)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60, context=CTX) as r:
                data = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt == 0:
                time.sleep(60)
                continue
            if e.code == 429:
                raise RateLimited(url) from e
            data = {"error": e.code, "reason": e.read().decode()[:300]}
            break
        except (TimeoutError, urllib.error.URLError) as e:  # transient network errors: retry after a pause
            if attempt == 3:
                raise
            time.sleep(15)
    p.write_text(json.dumps(data))
    time.sleep(1.1)
    return data, True


def venue_lookup():
    v = pd.read_csv(ROOT / "data/weather/venues.csv").set_index("tourney")
    def get(tourney, start):
        if tourney == "Canada Masters":
            return canada(pd.Timestamp(start).year)
        if tourney not in v.index or pd.isna(v.lat[tourney]):
            return None
        return float(v.lat[tourney]), float(v.lon[tourney]), v.tz[tourney]
    return get


def instances_kalshi():
    import link_news as L
    e = L.load_events()
    e = e[e.indoor == 0]
    g = e.groupby(["tourney", "tourney_start"]).T.agg(["min", "max"]).reset_index()
    g["d0"] = (g["min"] - pd.Timedelta(days=2)).dt.date.astype(str)
    g["d1"] = (g["max"] + pd.Timedelta(days=1)).dt.date.astype(str)
    return g


def instances_tml():
    f = pd.read_pickle(ROOT / "M3/cache/features_tuned.pkl")
    f = f[(f.date >= "2016-01-01") & (f.indoor == 0) & (f.level != "D") & ~f.tourney.map(is_team)]
    g = f.groupby(["tourney", "tourney_start"]).date.agg(["min", "max"]).reset_index()
    g["d0"] = (g["min"] - pd.Timedelta(days=1)).dt.date.astype(str)
    g["d1"] = (g["max"] + pd.Timedelta(days=1)).dt.date.astype(str)
    return g


def run(kind):
    get = venue_lookup()
    inst, api = (instances_kalshi(), "forecast") if kind == "kalshi" else (instances_tml(), "archive")
    new = missing = errors = 0
    for r in inst.itertuples(index=False):
        loc = get(r.tourney, r.tourney_start)
        if loc is None:
            missing += 1
            continue
        data, fresh = fetch(api, loc[0], loc[1], r.d0, r.d1)
        new += fresh
        errors += "error" in data
        if fresh and new % 100 == 0:
            print(f"{kind}: {new} new requests", flush=True)
    print(f"{kind}: {len(inst)} instances, {new} new requests, {missing} without venue, {errors} API errors")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    try:
        for k in (["kalshi", "tml"] if what == "all" else [what]):
            run(k)
    except RateLimited as e:
        print(f"STOPPED: rate-limited twice by Open-Meteo ({e}). Cached responses kept; re-run later to resume.")
        sys.exit(2)
