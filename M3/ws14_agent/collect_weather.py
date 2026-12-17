"""Settlement-grade labels and archived (as-issued) forecasts for each CLI station.

* labels: NWS daily climate reports (CLI) via the Iowa Environmental Mesonet, 2023 onward
  -> data/kalshi_ws6/cli/<STATION>.csv  (date, high, low)
* forecasts: Open-Meteo Previous Runs API, hourly 2 m temperature from 5 NWP models as
  issued ~1 and ~2 days before each hour (previous_day1 / previous_day2), 2024 onward
  -> data/kalshi_ws6/nwp/<STATION>.csv.gz

    python M3/ws14_agent/collect_weather.py
"""
import io
import json
import time
import urllib.request

import pandas as pd

from common import DATA, STATIONS, TEST_END

MODELS = ["ecmwf_ifs025", "gfs_seamless", "icon_seamless", "gem_seamless", "ncep_nbm_conus"]
UA = {"User-Agent": "ece473-coursework"}


def get(url, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return json.load(r)
        except Exception as e:  # rate limits / transient errors
            print("retry", i, url[:90], e, flush=True)
            time.sleep(30 * (i + 1))
    raise RuntimeError(url)


def cli(station):
    out = DATA / "cli" / f"{station}.csv"
    if out.exists():
        return
    icao = STATIONS[station][0]
    rows = []
    for y in range(2023, 2027):
        for r in get(f"https://mesonet.agron.iastate.edu/json/cli.py?station={icao}&year={y}")["results"]:
            rows.append({"date": r["valid"], "high": r.get("high"), "low": r.get("low"), "product": r.get("product")})
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("cli", station, len(rows), flush=True)


def nwp(station):
    out = DATA / "nwp" / f"{station}.csv.gz"
    if out.exists():
        return
    _, lat, lon, _ = STATIONS[station]
    hourly = ",".join(f"temperature_2m_previous_day{k}" for k in (1, 2))
    parts = []
    for a, b in [("2024-01-01", "2024-12-31"), ("2025-01-01", "2025-12-31"), ("2026-01-01", TEST_END)]:
        d = get("https://previous-runs-api.open-meteo.com/v1/forecast?"
                f"latitude={lat}&longitude={lon}&hourly={hourly}&models={','.join(MODELS)}"
                f"&start_date={a}&end_date={b}&temperature_unit=fahrenheit&timezone=GMT")
        parts.append(pd.DataFrame(d["hourly"]))
        time.sleep(20)
    df = pd.concat(parts).rename(columns={"time": "time_utc"})
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, compression="gzip")
    print("nwp", station, df.shape, df.isna().mean().round(2).to_dict(), flush=True)


if __name__ == "__main__":
    for s in STATIONS:
        cli(s)
    for s in STATIONS:
        nwp(s)
    print("done", flush=True)
