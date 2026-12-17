"""Daily day-session weather (11:00-20:00 local) at each Slam venue for every 2003-2026 edition in the
odds data (Open-Meteo archive, observed / reanalysis). -> data/weather/slams_daily.csv

    python M3/ws18_slam_weather/fetch_weather.py
"""
from pathlib import Path
import time

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "data/weather"
CACHE = HERE / "cache/weather"
VENUES = {  # tournament name in the odds data -> (lat, lon, tz)
    "Australian Open": (-37.8215, 144.9784, "Australia/Melbourne"),
    "French Open": (48.8469, 2.2530, "Europe/Paris"),
    "Wimbledon": (51.4337, -0.2140, "Europe/London"),
    "US Open": (40.7500, -73.8458, "America/New_York"),
}
VARS = ["temperature_2m", "apparent_temperature", "relative_humidity_2m", "wind_speed_10m",
        "wind_gusts_10m", "precipitation"]


def editions():
    d = pd.read_csv(ROOT / "data/odds/raw/kaggle_atp_tennis.csv", usecols=["Tournament", "Series", "Date"])
    d = d[(d.Series == "Grand Slam") & (d.Date >= "2003")]
    d["year"] = d.Date.str[:4].astype(int)
    return d.groupby(["Tournament", "year"]).Date.agg(["min", "max"]).reset_index()


def fetch(venue, start, end):
    f = CACHE / f"{venue.replace(' ', '_')}_{start}.csv"
    if f.exists():
        return pd.read_csv(f)
    lat, lon, tz = VENUES[venue]
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=60, params=dict(
        latitude=lat, longitude=lon, start_date=start, end_date=end, hourly=",".join(VARS), timezone=tz))
    r.raise_for_status()
    h = pd.DataFrame(r.json()["hourly"])
    CACHE.mkdir(parents=True, exist_ok=True)
    h.to_csv(f, index=False)
    time.sleep(0.5)
    return h


def main():
    rows = []
    for e in editions().itertuples():
        h = fetch(e.Tournament, e.min, e.max)
        h["time"] = pd.to_datetime(h.time)  # local time
        h = h[h.time.dt.hour.between(11, 20)]
        g = h.groupby(h.time.dt.date).agg(
            app_max=("apparent_temperature", "max"), temp_max=("temperature_2m", "max"),
            wind_mean=("wind_speed_10m", "mean"), gust_max=("wind_gusts_10m", "max"),
            rh_mean=("relative_humidity_2m", "mean"), rain_sum=("precipitation", "sum"))
        g.index.name = "date"
        rows.append(g.reset_index().assign(venue=e.Tournament))
    w = pd.concat(rows, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    w.to_csv(OUT / "slams_daily.csv", index=False)
    print(w.shape, "missing:", int(w.isna().sum().sum()))
    print(w.groupby("venue")[["app_max", "wind_mean", "gust_max", "rh_mean", "rain_sum"]]
          .describe(percentiles=[]).round(1).T.to_string())


if __name__ == "__main__":
    main()
