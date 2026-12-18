"""Venue table: TML tournament name -> latitude, longitude, time zone.

Every tournament that appears in a Kalshi event is hand-coded (checked coordinates and IANA time zone).
Other TML tournaments (mostly Challengers, used only to estimate players' heat response) go through the
Open-Meteo geocoding API (most populous match for the cleaned name), cached in data/weather/geocode.json.
Team events (Davis Cup, ATP Cup, United Cup) are excluded: their venue changes and is often indoor.

    python M3/ws7_conditions/venues.py   ->  data/weather/venues.csv, M3/ws7_conditions/results/venues.csv
"""
from __future__ import annotations

import json
import re
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WEATHER = ROOT / "data/weather"
UA = {"User-Agent": "Mozilla/5.0 (research script)"}
# python.org builds ship without CA certificates: use the macOS bundle, as M3/ws4_bluesky/bsky.py does
CTX = ssl.create_default_context(cafile="/etc/ssl/cert.pem") if Path("/etc/ssl/cert.pem").exists() else None

# name -> (lat, lon, tz). Canada Masters alternates between Toronto and Montreal (see canada()).
HAND = {
    "US Open": (40.7498, -73.8458, "America/New_York"),
    "Wimbledon": (51.4340, -0.2140, "Europe/London"),
    "Cincinnati Masters": (39.3480, -84.2750, "America/New_York"),
    "Roland Garros": (48.8470, 2.2530, "Europe/Paris"),
    "Shanghai": (31.0400, 121.3600, "Asia/Shanghai"),
    "Shanghai Masters": (31.0400, 121.3600, "Asia/Shanghai"),
    "Australian Open": (-37.8217, 144.9784, "Australia/Melbourne"),
    "Paris Masters": (48.8390, 2.3790, "Europe/Paris"),
    "Indian Wells Masters": (33.7238, -116.3053, "America/Los_Angeles"),
    "Rome Masters": (41.9330, 12.4560, "Europe/Rome"),
    "Madrid Masters": (40.3700, -3.6880, "Europe/Madrid"),
    "Miami Masters": (25.9580, -80.2390, "America/New_York"),
    "Winston-Salem": (36.0999, -80.2442, "America/New_York"),
    "Basel": (47.5410, 7.6190, "Europe/Zurich"),
    "Washington": (38.9590, -77.0380, "America/New_York"),
    "Vienna": (48.2030, 16.3360, "Europe/Vienna"),
    "Tokyo": (35.6340, 139.7880, "Asia/Tokyo"),
    "Almaty": (43.2380, 76.9450, "Asia/Almaty"),
    "Beijing": (39.9920, 116.3900, "Asia/Shanghai"),
    "Hangzhou": (30.2740, 120.1550, "Asia/Shanghai"),
    "Stockholm": (59.3290, 18.0690, "Europe/Stockholm"),
    "Brussels": (50.8500, 4.3500, "Europe/Brussels"),
    "Los Cabos": (22.8900, -109.9100, "America/Mazatlan"),
    "Monte Carlo": (43.7510, 7.4410, "Europe/Monaco"),
    "Monte Carlo Masters": (43.7510, 7.4410, "Europe/Monaco"),
    "Umag": (45.4310, 13.5240, "Europe/Zagreb"),
    "Gstaad": (46.4750, 7.2860, "Europe/Zurich"),
    "Kitzbuhel": (47.4460, 12.3920, "Europe/Vienna"),
    "Chengdu": (30.5700, 104.0660, "Asia/Shanghai"),
    "Mallorca": (39.5140, 2.4740, "Europe/Madrid"),
    "Eastbourne": (50.7680, 0.2840, "Europe/London"),
    "Bastad": (56.4290, 12.8520, "Europe/Stockholm"),
    "Halle": (52.0600, 8.3600, "Europe/Berlin"),
    "Barcelona": (41.3920, 2.1100, "Europe/Madrid"),
    "Queen's Club": (51.4870, -0.2120, "Europe/London"),
    "Brisbane": (-27.4700, 153.0200, "Australia/Brisbane"),
    "Dallas": (32.7800, -96.8000, "America/Chicago"),
    "Doha": (25.2900, 51.5300, "Asia/Qatar"),
    "Dubai": (25.2500, 55.3600, "Asia/Dubai"),
    "Acapulco": (16.8600, -99.8800, "America/Mexico_City"),
    "Rotterdam": (51.9200, 4.4800, "Europe/Amsterdam"),
    "Hamburg": (53.5700, 9.9900, "Europe/Berlin"),
    "Munich": (48.1700, 11.5900, "Europe/Berlin"),
    "Delray Beach": (26.4600, -80.0700, "America/New_York"),
    "Estoril": (38.7000, -9.4000, "Europe/Lisbon"),
    "Geneva": (46.2000, 6.1500, "Europe/Zurich"),
    "Lyon": (45.7600, 4.8400, "Europe/Paris"),
    "Houston": (29.7600, -95.3700, "America/Chicago"),
    "Santiago": (-33.4500, -70.6700, "America/Santiago"),
    "Bucharest": (44.4300, 26.1000, "Europe/Bucharest"),
    "Auckland": (-36.8500, 174.7600, "Pacific/Auckland"),
    "Stuttgart": (48.7800, 9.1800, "Europe/Berlin"),
    "Hong Kong": (22.2800, 114.1800, "Asia/Hong_Kong"),
    "'s-Hertogenbosch": (51.6900, 5.3000, "Europe/Amsterdam"),
    "Montpellier": (43.6100, 3.8800, "Europe/Paris"),
    "Athens": (37.9800, 23.7300, "Europe/Athens"),
    "ATP Finals": (45.0700, 7.6900, "Europe/Rome"),
    "Rio de Janeiro": (-22.9700, -43.2100, "America/Sao_Paulo"),
    "Rio de Jainero": (-22.9700, -43.2100, "America/Sao_Paulo"),
    "Adelaide": (-34.9300, 138.6000, "Australia/Adelaide"),
    "Metz": (49.1200, 6.1800, "Europe/Paris"),
    "Marrakech": (31.6300, -8.0100, "Africa/Casablanca"),
    "Marrakesh": (31.6300, -8.0100, "Africa/Casablanca"),
    "Buenos Aires": (-34.5800, -58.4200, "America/Argentina/Buenos_Aires"),
    "Buenoa Aires": (-34.5800, -58.4200, "America/Argentina/Buenos_Aires"),
    "Next Gen ATP Finals": (21.5400, 39.1700, "Asia/Riyadh"),
    "Bratislava": (48.1500, 17.1100, "Europe/Bratislava"),
    "Jingshan": (31.0200, 113.1000, "Asia/Shanghai"),
}
# fixes for names the geocoder got wrong or did not find (training-only venues)
HAND.update({
    "Como": (45.8080, 9.0850, "Europe/Rome"), "Orleans": (47.9030, 1.9090, "Europe/Paris"),
    "Nur Sultan": (51.1690, 71.4490, "Asia/Almaty"), "Nur-Sultan": (51.1690, 71.4490, "Asia/Almaty"),
    "Rio Olympics": (-22.9700, -43.2100, "America/Sao_Paulo"), "Rio de  Janeiro": (-22.9700, -43.2100, "America/Sao_Paulo"),
    "Tokyo Olympics": (35.6340, 139.7880, "Asia/Tokyo"), "Paris Olympics": (48.8470, 2.2530, "Europe/Paris"),
    "Quebec City": (46.8140, -71.2080, "America/Toronto"), "St. Tropez": (43.2700, 6.6400, "Europe/Paris"),
    "Lima - Los Inkas": (-12.0900, -76.9700, "America/Lima"), "Salvador De Bahia": (-12.9700, -38.5000, "America/Bahia"),
    "Salzburg-Anif": (47.7500, 13.0700, "Europe/Vienna"), "Montechiarugolo-Parma": (44.7000, 10.4200, "Europe/Rome"),
    "Heilbronn - Bad Rappenau": (49.1400, 9.2200, "Europe/Berlin"), "Eckental": (49.5900, 11.2200, "Europe/Berlin"),
    "Luedenscheid": (51.2200, 7.6300, "Europe/Berlin"), "Kachreti": (41.6500, 45.8300, "Asia/Tbilisi"),
    "Murray River Open": (-37.8217, 144.9784, "Australia/Melbourne"),
    "Great Ocean Road Open": (-37.8217, 144.9784, "Australia/Melbourne"),
    "St. Remy": (43.7900, 4.8300, "Europe/Paris"), "St. Brieuc": (48.5100, -2.7600, "Europe/Paris"),
    "ATP Tour Finals": (51.5030, 0.0030, "Europe/London"), "Tour Finals": (51.5030, 0.0030, "Europe/London"),
    "New York Open": (40.7230, -73.5910, "America/New_York"),
})
TORONTO = (43.7710, -79.5110, "America/Toronto")
MONTREAL = (45.5330, -73.6270, "America/Toronto")


def canada(year: int):
    """Men's Canada Masters: Toronto 2016, 2018, 2021, 2023, 2025; Montreal 2017, 2019, 2022, 2024, 2026."""
    return TORONTO if year in (2016, 2018, 2021, 2023, 2025) else MONTREAL


def is_team(name: str) -> bool:
    return bool(re.search(r"\bcup\b", name, re.I))


def clean(name: str) -> str:
    n = re.sub(r"\s*\(.*?\)", "", name)
    n = re.sub(r"[\s-]+\d+$", "", n).strip()
    return re.sub(r"\s+Masters$", "", n)


def geocode(name: str, cache: dict) -> dict | None:
    if name in cache:
        return cache[name]
    url = ("https://geocoding-api.open-meteo.com/v1/search?"
           + urllib.parse.urlencode({"name": name, "count": 5, "language": "en", "format": "json"}))
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30, context=CTX) as r:
        res = json.load(r).get("results") or []
    time.sleep(1.1)
    best = max(res, key=lambda x: x.get("population") or 0) if res else None
    cache[name] = None if best is None else {k: best.get(k) for k in
                                             ("name", "latitude", "longitude", "timezone", "country", "population")}
    return cache[name]


def main():
    f = pd.read_pickle(ROOT / "M3/cache/features_tuned.pkl")
    f = f[f.date >= "2016-01-01"]
    names = sorted(f.tourney.unique())
    gpath = WEATHER / "geocode.json"
    cache = json.loads(gpath.read_text()) if gpath.exists() else {}
    rows = []
    try:
        for i, n in enumerate(names):
            if is_team(n):
                rows.append(dict(tourney=n, source="team (excluded)"))
                continue
            if n in HAND or n == "Canada Masters":
                lat, lon, tz = HAND.get(n, (None, None, "America/Toronto"))
                rows.append(dict(tourney=n, lat=lat, lon=lon, tz=tz, source="hand"))
                continue
            c = clean(n)
            if c in HAND:
                lat, lon, tz = HAND[c]
                rows.append(dict(tourney=n, lat=lat, lon=lon, tz=tz, source="hand (cleaned name)"))
                continue
            g = geocode(c, cache)
            rows.append(dict(tourney=n, lat=g and g["latitude"], lon=g and g["longitude"], tz=g and g["timezone"],
                             source="geocoder" if g else "not found", geocoded_as=g and f"{g['name']}, {g['country']}"))
            if i % 50 == 0:
                gpath.write_text(json.dumps(cache))
    finally:
        gpath.write_text(json.dumps(cache))
    v = pd.DataFrame(rows)
    v.to_csv(WEATHER / "venues.csv", index=False)
    v.to_csv(ROOT / "M3/ws7_conditions/results/venues.csv", index=False)
    print(v.source.value_counts().to_string())


if __name__ == "__main__":
    main()
