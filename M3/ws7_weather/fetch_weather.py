"""Hourly Melbourne Park weather for the 2026 Australian Open (Open-Meteo, UTC timestamps):
* observed:  archive API (what actually happened, reanalysis + station-assimilated models)
* forecast:  previous-runs API, the forecast issued ~24 h earlier (known before the match)
-> data/weather/melbourne_2026.csv"""
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/weather"
LAT, LON = -37.8215, 144.9784  # Melbourne Park
START, END = "2026-01-08", "2026-02-02"
VARS = ["temperature_2m", "apparent_temperature", "relative_humidity_2m", "wind_speed_10m",
        "wind_gusts_10m", "wind_direction_10m", "shortwave_radiation", "cloud_cover", "precipitation"]


def get(url, hourly):
    r = requests.get(url, params=dict(latitude=LAT, longitude=LON, start_date=START, end_date=END,
                                      hourly=",".join(hourly), timezone="GMT"), timeout=60)
    r.raise_for_status()
    h = pd.DataFrame(r.json()["hourly"])
    h["time"] = pd.to_datetime(h.time, utc=True)
    return h.set_index("time")


obs = get("https://archive-api.open-meteo.com/v1/archive", VARS)
fc = get("https://previous-runs-api.open-meteo.com/v1/forecast", [f"{v}_previous_day1" for v in VARS])
fc.columns = [c.replace("_previous_day1", "") + "_fc" for c in fc.columns]
OUT.mkdir(parents=True, exist_ok=True)
w = obs.join(fc)
w.to_csv(OUT / "melbourne_2026.csv")
print(w.shape, "missing:", w.isna().sum()[w.isna().sum() > 0].to_dict())
loc = w.tz_convert("Australia/Melbourne")
day = loc.between_time("11:00", "23:00").groupby(loc.between_time("11:00", "23:00").index.date)
print(day.agg(tmax=("temperature_2m", "max"), app_max=("apparent_temperature", "max"),
              wind=("wind_speed_10m", "mean"), gust=("wind_gusts_10m", "max"),
              rain=("precipitation", "sum"), tmax_fc=("temperature_2m_fc", "max")).round(1).to_string())
