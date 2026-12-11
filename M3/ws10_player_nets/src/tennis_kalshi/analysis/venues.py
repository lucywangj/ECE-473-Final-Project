"""Where and when Swiatek's Kalshi-era matches were played: coordinates, time zone, roof.

Approximate venue coordinates (stadium level) for weather look-ups, and IANA
time zones for local start times. ``indoor`` venues are skipped for weather.
"""
from __future__ import annotations

VENUES = {
    # canon or tournament keyword: (lat, lon, tz, indoor)
    "bad homburg": (50.227, 8.618, "Europe/Berlin", False),
    "wimbledon": (51.434, -0.214, "Europe/London", False),
    "montreal": (45.533, -73.623, "America/Toronto", False),
    "toronto": (43.771, -79.512, "America/Toronto", False),
    "cincinnati": (39.349, -84.276, "America/New_York", False),
    "us open": (40.750, -73.846, "America/New_York", False),
    "seoul": (37.516, 127.073, "Asia/Seoul", False),
    "beijing": (39.990, 116.385, "Asia/Shanghai", False),
    "wuhan": (30.474, 114.394, "Asia/Shanghai", False),
    "ningbo": (29.870, 121.550, "Asia/Shanghai", False),
    "finals": (24.774, 46.738, "Asia/Riyadh", True),
    "australian open": (-37.821, 144.978, "Australia/Melbourne", False),
    "doha": (25.320, 51.530, "Asia/Qatar", False),
    "dubai": (25.250, 55.330, "Asia/Dubai", False),
    "indian wells": (33.724, -116.306, "America/Los_Angeles", False),
    "miami": (25.958, -80.239, "America/New_York", False),
    "stuttgart": (48.786, 9.236, "Europe/Berlin", True),
    "madrid": (40.369, -3.687, "Europe/Madrid", False),
    "rome": (41.928, 12.457, "Europe/Rome", False),
    "roland garros": (48.847, 2.249, "Europe/Paris", False),
}


# ATP port: IANA time zones of ATP venues (only the time zone is used here); looked up before VENUES,
# whose "finals" entry is the WTA Finals in Riyadh (the ATP Finals are in Turin).
ATP_TZ = {
    "australian open": "Australia/Melbourne", "roland garros": "Europe/Paris", "wimbledon": "Europe/London",
    "us open": "America/New_York", "finals": "Europe/Rome", "indian wells": "America/Los_Angeles",
    "miami": "America/New_York", "monte carlo": "Europe/Monaco", "madrid": "Europe/Madrid", "rome": "Europe/Rome",
    "canada": "America/Toronto", "cincinnati": "America/New_York", "shanghai": "Asia/Shanghai",
    "paris": "Europe/Paris", "vienna": "Europe/Vienna", "basel": "Europe/Zurich", "beijing": "Asia/Shanghai",
    "tokyo": "Asia/Tokyo", "washington": "America/New_York", "halle": "Europe/Berlin", "queens": "Europe/London",
    "eastbourne": "Europe/London", "athens": "Europe/Athens", "almaty": "Asia/Almaty", "chengdu": "Asia/Shanghai",
    "hangzhou": "Asia/Shanghai", "brussels": "Europe/Brussels", "antwerp": "Europe/Brussels",
    "stockholm": "Europe/Stockholm", "metz": "Europe/Paris", "belgrade": "Europe/Belgrade", "sofia": "Europe/Sofia",
    "doha": "Asia/Qatar", "dubai": "Asia/Dubai", "rotterdam": "Europe/Amsterdam", "acapulco": "America/Mexico_City",
    "brisbane": "Australia/Brisbane", "adelaide": "Australia/Adelaide", "auckland": "Pacific/Auckland",
    "hong kong": "Asia/Hong_Kong", "united cup": "Australia/Sydney", "montpellier": "Europe/Paris",
    "marseille": "Europe/Paris", "dallas": "America/Chicago", "delray beach": "America/New_York",
    "buenos aires": "America/Argentina/Buenos_Aires", "rio de janeiro": "America/Sao_Paulo",
    "santiago": "America/Santiago", "houston": "America/Chicago", "marrakech": "Africa/Casablanca",
    "bucharest": "Europe/Bucharest", "munich": "Europe/Berlin", "barcelona": "Europe/Madrid",
    "geneva": "Europe/Zurich", "hamburg": "Europe/Berlin", "lyon": "Europe/Paris", "stuttgart": "Europe/Berlin",
    "s hertogenbosch": "Europe/Amsterdam", "mallorca": "Europe/Madrid", "gstaad": "Europe/Zurich",
    "bastad": "Europe/Stockholm", "umag": "Europe/Zagreb", "kitzbuhel": "Europe/Vienna", "estoril": "Europe/Lisbon",
    "los cabos": "America/Mazatlan", "winston salem": "America/New_York", "atlanta": "America/New_York",
    "newport": "America/New_York", "pune": "Asia/Kolkata", "cordoba": "America/Argentina/Cordoba",
    "san diego": "America/Los_Angeles", "seoul": "Asia/Seoul",
}


def venue_for(canon: str, tournament: str) -> tuple | None:
    if canon in ATP_TZ:                                  # ATP port
        return (None, None, ATP_TZ[canon], None)
    t = (tournament or "").lower()
    if canon == "canada":
        return VENUES["toronto"] if "toronto" in t else VENUES["montreal"]
    return VENUES.get(canon)
