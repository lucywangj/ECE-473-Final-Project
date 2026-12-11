"""A hand-built tournament table: canonical names, surface, level, indoor, altitude, time zone.

Sackmann and Kalshi name events differently ("Montreal"/"Toronto" vs "WTA Toronto",
"Us Open" vs "US Open Women Singles"); ``canonical`` maps both to one key, so
"defending champion" and "court pace from earlier years" work across sources.
Unknown venues fall back to: hard court, outdoor, sea level, time zone unknown.
Extend the tables as needed; they are the place to add ball brand, too.
"""
from __future__ import annotations

import re

ALIASES = {
    "french open": "roland garros", "roland garros": "roland garros",
    "us open": "us open", "australian open": "australian open", "wimbledon": "wimbledon",
    "montreal": "canada", "toronto": "canada", "canadian open": "canada", "canada": "canada",
    "cincinnati": "cincinnati", "indian wells": "indian wells", "miami": "miami",
    "rome": "rome", "madrid": "madrid", "beijing": "beijing", "china open": "beijing", "wuhan": "wuhan",
    "doha": "doha", "qatar": "doha", "dubai": "dubai", "stuttgart": "stuttgart",
    "tour finals": "finals", "wta finals": "finals", "championships": "finals", "riyadh finals": "finals",
    "finals": "finals",
    "s hertogenbosch": "s hertogenbosch", "hertogenbosch": "s hertogenbosch", "queens": "queens",
    "queen s club": "queens", "london": "queens", "bad homburg": "bad homburg", "berlin": "berlin",
    "eastbourne": "eastbourne", "nottingham": "nottingham", "birmingham": "birmingham",
    "united cup": "united cup", "billie jean king cup": "bjk cup", "bjk cup": "bjk cup", "fed cup": "bjk cup",
    "olympics": "olympics", "tokyo olympics": "olympics", "paris olympics": "olympics",
}

CLAY = {"roland garros", "rome", "madrid", "stuttgart", "charleston", "strasbourg", "rabat", "hamburg",
        "bastad", "iasi", "palermo", "prague", "budapest", "lausanne", "parma", "bogota", "istanbul",
        "rouen", "saint malo", "portoroz", "warsaw", "gstaad", "bucharest", "nuremberg", "lugano",
        "marrakech", "monterrey clay", "colina", "barcelona", "oeiras", "cluj napoca clay", "makarska",
        "contrexeville", "trieste", "grado", "florence"}
GRASS = {"wimbledon", "s hertogenbosch", "nottingham", "berlin", "queens", "bad homburg", "eastbourne",
         "birmingham", "mallorca", "ilkley", "surbiton", "veneto"}
INDOOR = {"linz", "stuttgart", "st petersburg", "moscow", "ostrava", "luxembourg", "quebec city", "lyon",
          "cluj napoca", "transylvania", "courmayeur", "antwerp", "limoges", "angers", "midland",
          "columbus", "paris", "tenerife indoor", "finals", "bjk cup finals", "mons", "brussels",
          "kremlin cup", "zhuhai indoor", "tallinn", "chicago indoor"}
ALTITUDE_KM = {"bogota": 2.64, "guadalajara": 1.56, "mexico city": 2.24, "monterrey": 0.54, "madrid": 0.66,
               "gstaad": 1.05, "denver": 1.6, "johannesburg": 1.75, "tashkent": 0.46, "kitzbuhel": 0.76}
WTA_1000 = {"doha", "dubai", "indian wells", "miami", "madrid", "rome", "canada", "cincinnati", "beijing",
            "wuhan", "tokyo", "guadalajara", "charleston", "san diego"}
SLAMS = {"australian open", "roland garros", "wimbledon", "us open"}
# Approximate standard UTC offsets (hours); used only for "time zones crossed since the last event".
UTC_OFFSET = {
    "australian open": 10, "melbourne": 10, "adelaide": 9.5, "brisbane": 10, "sydney": 10, "hobart": 10,
    "auckland": 12, "united cup": 10, "hua hin": 7, "abu dhabi": 4, "doha": 3, "dubai": 4,
    "linz": 1, "cluj napoca": 2, "transylvania": 2, "mumbai": 5.5, "austin": -6, "merida": -6,
    "monterrey": -6, "indian wells": -8, "miami": -5, "charleston": -5, "bogota": -5, "stuttgart": 1,
    "rouen": 1, "madrid": 1, "rome": 1, "strasbourg": 1, "rabat": 0, "roland garros": 1,
    "s hertogenbosch": 1, "nottingham": 0, "berlin": 1, "queens": 0, "bad homburg": 1, "eastbourne": 0,
    "birmingham": 0, "wimbledon": 0, "hamburg": 1, "bastad": 1, "iasi": 2, "palermo": 1, "prague": 1,
    "budapest": 1, "lausanne": 1, "washington": -5, "canada": -5, "montreal": -5, "toronto": -5,
    "cincinnati": -5, "cleveland": -5, "us open": -5, "guadalajara": -6, "seoul": 9, "beijing": 8,
    "wuhan": 8, "ningbo": 8, "tokyo": 9, "osaka": 9, "hong kong": 8, "jiujiang": 8, "guangzhou": 8,
    "finals": 3, "riyadh": 3, "ostrava": 1, "tallinn": 2, "luxembourg": 1, "moscow": 3,
    "st petersburg": 3, "zhengzhou": 8, "nanchang": 8, "chennai": 5.5, "san diego": -8, "san jose": -8,
    "stanford": -8, "tashkent": 5, "portoroz": 1, "warsaw": 1, "gstaad": 1, "parma": 1, "istanbul": 3,
    "lyon": 1, "san antonio": -6, "singapore": 8, "shenzhen": 8, "zhuhai": 8, "tianjin": 8,
    "bjk cup": 1, "olympics": 1, "kaohsiung": 8, "hobart international": 10, "hertogenbosch": 1,
}


def canonical(name: str | None) -> str:
    s = (name or "").lower()
    s = re.sub(r"[^a-z ]", " ", s)
    s = re.sub(r"\b(wta|women|womens|singles|open|championships?|ladies|tennis|international|presented by .*)\b",
               " ", s) if not any(k in s for k in ("us open", "australian open", "french open")) else s
    s = re.sub(r"\b(women|womens|singles|wta|atp|men|mens|masters|tour)\b", " ", s)  # ATP port: atp, masters
    s = re.sub(r"\s+", " ", s).strip()
    for k, v in ALIASES.items():
        if k == s or s.startswith(k + " ") or s.endswith(" " + k) or f" {k} " in f" {s} ":
            return v
    return s


def surface_for(canon: str, given: str | None = None) -> str:
    if given in ("Hard", "Clay", "Grass", "Carpet"):
        return "Hard" if given == "Carpet" else given
    if canon in CLAY:
        return "Clay"
    if canon in GRASS:
        return "Grass"
    return "Hard"


def level_for(canon: str, sackmann_level: str | None = None) -> str:
    # ATP port: TennisMyLife's own level code decides when given (the WTA name lists below would call
    # Doha, Dubai, Tokyo... 1000s, and Next Gen Finals the Finals)
    atp = {"G": "G", "M": "1000", "F": "F", "D": "team_other", "O": "team_other", "500": "250_500",
           "250": "250_500", "A": "250_500"}
    if sackmann_level in atp:
        return atp[sackmann_level]
    if sackmann_level in ("G",):
        return "G"
    if canon in SLAMS:
        return "G"
    if canon == "finals" or sackmann_level == "F":
        return "F"
    if canon in WTA_1000 or sackmann_level in ("PM", "M", "T1"):
        return "1000"
    if sackmann_level in ("D", "O", "E", "W", "C") or canon in ("bjk cup", "olympics", "united cup"):
        return "team_other"
    return "250_500"


def indoor_for(canon: str) -> bool:
    return canon in INDOOR


def altitude_for(canon: str) -> float:
    return ALTITUDE_KM.get(canon, 0.0)


def utc_offset_for(canon: str) -> float | None:
    return UTC_OFFSET.get(canon)
