"""Coordinates and elevation for every TennisMyLife tournament name (Open-Meteo geocoding, cached,
with hand-checked overrides). -> cache/venues.csv

    python M3/ws11_screen/venues.py          # geocode, then print every venue >= 700 m to check by hand
"""
from pathlib import Path
import glob
import json
import re
import time

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / "cache"

# tournament name -> place to geocode (search string, optional ISO country code)
OVERRIDE = {
    "Australian Open": ("Melbourne", "AU"), "Roland Garros": ("Paris", "FR"), "US Open": ("New York", "US"),
    "Us Open": ("New York", "US"), "Wimbledon": ("Wimbledon", "GB"), "Queen's Club": ("London", "GB"),
    "Indian Wells Masters": ("Indian Wells", "US"), "Canada Masters": ("Toronto", "CA"),
    "Monte Carlo Masters": ("Monaco", "MC"), "Monte Carlo": ("Monaco", "MC"),
    "Tour Finals": ("London", "GB"), "Masters Cup": ("Shanghai", "CN"), "ATP Finals": ("Turin", "IT"),
    "Next Gen Finals": ("Milan", "IT"), "NextGen Finals": ("Milan", "IT"), "Next Gen ATP Finals": ("Milan", "IT"),
    "World Team Championship": ("Dusseldorf", "DE"), "ATP Cup": ("Sydney", "AU"), "United Cup": ("Sydney", "AU"),
    "Laver Cup": ("London", "GB"), "Costa do Sauipe": ("Mata de Sao Joao", "BR"),
    "Great Ocean Road Open": ("Melbourne", "AU"), "Murray River Open": ("Melbourne", "AU"),
    "Long Island": ("New York", "US"), "Athens Olympics": ("Athens", "GR"), "Beijing Olympics": ("Beijing", "CN"),
    "London Olympics": ("Wimbledon", "GB"), "Rio Olympics": ("Rio de Janeiro", "BR"),
    "Tokyo Olympics": ("Tokyo", "JP"), "Paris Olympics": ("Paris", "FR"), "Nur-Sultan": ("Astana", "KZ"),
    "St. Poelten": ("Sankt Poelten", "AT"), "Poertschach": ("Poertschach am Woerthersee", "AT"),
    "Kitzbuhel": ("Kitzbuehel", "AT"), "'s-Hertogenbosch": ("'s-Hertogenbosch", "NL"),
    "''s-Hertogenbosch": ("'s-Hertogenbosch", "NL"), "Cordoba": ("Cordoba", "AR"),
    "Santiago": ("Santiago", "CL"), "Valencia": ("Valencia", "ES"), "Halle": ("Halle Westfalen", "DE"),
    "Washington": ("Washington", "US"), "Newport": ("Newport", "US"), "Memphis": ("Memphis", "US"),
    "Houston": ("Houston", "US"), "Atlanta": ("Atlanta", "US"), "Dallas": ("Dallas", "US"),
    "Los Angeles": ("Los Angeles", "US"), "San Jose": ("San Jose", "US"), "Delray Beach": ("Delray Beach", "US"),
    "Metz": ("Metz", "FR"), "Lyon": ("Lyon", "FR"), "Nice": ("Nice", "FR"), "Leon": ("Leon", "MX"),
    "Santa Cruz": ("Santa Cruz de la Sierra", "BO"), "Granby": ("Granby", "CA"), "Barranquilla": ("Barranquilla", "CO"),
    "Cali": ("Cali", "CO"), "Merida": ("Merida", "MX"), "San Luis Potosi": ("San Luis Potosi", "MX"),
    "Mexico City": ("Mexico City", "MX"), "Guadalajara": ("Guadalajara", "MX"), "Puebla": ("Puebla", "MX"),
    # hand fixes after reviewing every venue >= 700 m (2026-12-09)
    "Los Cabos": ("Cabo San Lucas", "MX"), "Tasmania": ("Hobart", "AU"), "Kawana": ("Kawana Waters", "AU"),
    "Vancouver": ("Vancouver", "CA"), "Como": ("Como", "IT"), "Slovak Open": ("Bratislava", "SK"),
    "Genova": ("Genoa", "IT"), "Santo Domingo": ("Santo Domingo", "DO"), "Crete 1": ("Heraklion", "GR"),
    "Crete 2": ("Heraklion", "GR"), "Maui": ("Lahaina", "US"), "Gran Canaria": ("Las Palmas de Gran Canaria", "ES"),
    "Gran Canaria 1": ("Las Palmas de Gran Canaria", "ES"), "Gran Canaria 2": ("Las Palmas de Gran Canaria", "ES"),
    "Andorra": ("Andorra la Vella", "AD"), "Kitzbuhel": ("Kitzbuehel", "AT"), "Halle": ("Halle", "DE"),
    "Marrakech": ("Marrakesh", "MA"), "Poertschach": ("Klagenfurt", "AT"), "St. Poelten": ("St. Polten", "AT"),
    "ATP Tour Finals": ("Turin", "IT"), "Atp Cup": ("Sydney", "AU"), "St. Petersburg": ("Saint Petersburg", "RU"),
    "Newport": ("Newport|Rhode Island", "US"), "Oeiras": ("Oeiras", "PT"), "Serbia": ("Belgrade", "RS"),
    "Sardinia": ("Cagliari", "IT"),
}
# places the geocoder can't find or confuses: fixed coordinates (lat, lon, elevation m, tz)
MANUAL = {
    "Kitzbuhel": (47.4464, 12.3919, 762, "Europe/Vienna"),
    "St. Poelten": (48.2047, 15.6256, 267, "Europe/Vienna"),
    "Newport": (41.4901, -71.3128, 10, "America/New_York"),
    "Kia Open Cali": (3.4516, -76.5320, 1018, "America/Bogota"),
}
DROP = re.compile(r"\b(masters|olympics|open|challenger|ch|international|championships?|cup|indoor|outdoor|"
                  r"tennis|atp|the)\b|[-\s]*\d+$|\(.*?\)", re.I)


def tml_names():
    names = set()
    for f in glob.glob(str(ROOT / "data/tennismylife/raw/20*.csv")):
        names |= set(pd.read_csv(f, usecols=["tourney_name"]).tourney_name.dropna().unique())
    return sorted(names)


def geocode(query, country=None):
    query, _, admin1 = query.partition("|")  # optional "|<region>" picks among same-name places
    for attempt in range(5):
        try:
            r = requests.get("https://geocoding-api.open-meteo.com/v1/search", timeout=30,
                             params=dict(name=query, count=10, language="en", format="json"))
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))
    res = r.json().get("results", [])
    if country:
        res = [x for x in res if x.get("country_code") == country] or res
    if admin1:
        res = [x for x in res if x.get("admin1") == admin1] or res
    if not res:
        return None
    best = max(res, key=lambda x: x.get("population") or 0) if not country else res[0]
    return dict(lat=best["latitude"], lon=best["longitude"], elevation=best.get("elevation"),
                place=best["name"], country=best.get("country_code"), tz=best.get("timezone"))


def main():
    CACHE.mkdir(exist_ok=True)
    cf = CACHE / "geocode_raw.json"
    raw = json.loads(cf.read_text()) if cf.exists() else {}
    rows = []
    for n in tml_names():
        q, cc = OVERRIDE.get(n, (DROP.sub(" ", n).strip(" -,") or n, None))
        key = f"{q}|{cc}"
        if key not in raw:
            raw[key] = geocode(q, cc)
            time.sleep(0.15)
            cf.write_text(json.dumps(raw))
        g = raw[key]
        if n in MANUAL:
            lat, lon, el, tz = MANUAL[n]
            g = dict(lat=lat, lon=lon, elevation=el, place=n, country=None, tz=tz)
        rows.append(dict(tourney_name=n, query=q, **(g or {})))
    v = pd.DataFrame(rows)
    v.to_csv(CACHE / "venues.csv", index=False)
    print(f"{len(v)} names, unresolved {v.lat.isna().sum()}")
    print("unresolved:", v[v.lat.isna()].tourney_name.tolist())
    print(v[v.elevation >= 700].sort_values("elevation")[["tourney_name", "place", "country", "elevation"]].to_string())


if __name__ == "__main__":
    main()
