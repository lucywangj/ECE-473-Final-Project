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


def venue_for(canon: str, tournament: str) -> tuple | None:
    t = (tournament or "").lower()
    if canon == "canada":
        return VENUES["toronto"] if "toronto" in t else VENUES["montreal"]
    return VENUES.get(canon)
