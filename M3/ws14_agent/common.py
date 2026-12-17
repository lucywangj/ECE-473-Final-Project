"""Shared definitions for WS14 (agent-built forecasters on thin Kalshi temperature markets)."""
import datetime as dt
import json
import re
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/kalshi_ws6"
RAW = DATA / "raw"
HERE = Path(__file__).resolve().parent

# Pre-registered split: the LLM's knowledge cutoff is 2026-06; every test outcome is after it.
TRAIN_END = "2026-06-30"     # last target date the agents can see
TEST_START = "2026-07-01"
TEST_END = "2026-12-06"
PRICE_START = "2026-05-15"   # first target date with Kalshi prices collected

# NWS CLI station -> (ICAO, lat, lon, IANA tz)
STATIONS = {
    "AUS": ("KAUS", 30.183, -97.680, "America/Chicago"),
    "MDW": ("KMDW", 41.786, -87.752, "America/Chicago"),
    "DEN": ("KDEN", 39.847, -104.656, "America/Denver"),
    "LAX": ("KLAX", 33.938, -118.389, "America/Los_Angeles"),
    "MIA": ("KMIA", 25.788, -80.317, "America/New_York"),
    "NYC": ("KNYC", 40.779, -73.969, "America/New_York"),
    "PHL": ("KPHL", 39.873, -75.227, "America/New_York"),
    "ATL": ("KATL", 33.630, -84.442, "America/New_York"),
    "BOS": ("KBOS", 42.361, -71.010, "America/New_York"),
    "DFW": ("KDFW", 32.898, -97.019, "America/Chicago"),
    "DCA": ("KDCA", 38.848, -77.034, "America/New_York"),
    "EWR": ("KEWR", 40.683, -74.169, "America/New_York"),
    "HOU": ("KHOU", 29.638, -95.282, "America/Chicago"),
    "LAS": ("KLAS", 36.072, -115.163, "America/Los_Angeles"),
    "MSP": ("KMSP", 44.883, -93.229, "America/Chicago"),
    "MSY": ("KMSY", 29.993, -90.251, "America/Chicago"),
    "OKC": ("KOKC", 35.389, -97.601, "America/Chicago"),
    "PHX": ("KPHX", 33.428, -112.004, "America/Phoenix"),
    "SAN": ("KSAN", 32.734, -117.183, "America/Los_Angeles"),
    "SAT": ("KSAT", 29.534, -98.470, "America/Chicago"),
    "SDF": ("KSDF", 38.177, -85.730, "America/New_York"),
    "SEA": ("KSEA", 47.445, -122.314, "America/Los_Angeles"),
    "SFO": ("KSFO", 37.620, -122.365, "America/Los_Angeles"),
    "TTN": ("KTTN", 40.277, -74.816, "America/New_York"),
}

EXCLUDE = {"KXHIGHUS", "KXHIGHHOU"}  # national max / discontinued in 2025
SERIES_RE = re.compile(r"^KX(HIGH|LOW)")
STATION_RE = re.compile(r"\(CLI([A-Z]{3})\)")
MONTHS = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def temp_series():
    """{series: station} for every settled daily temperature series with a known CLI station."""
    out = {}
    for d in sorted(RAW.iterdir()):
        p = d / "markets.jsonl"
        if d.name in EXCLUDE or not SERIES_RE.match(d.name) or not p.exists() or p.stat().st_size == 0:
            continue
        for m in reversed(read_jsonl(p)):
            s = STATION_RE.search(m.get("rules_primary") or "")
            if s and s.group(1) in STATIONS:
                out[d.name] = s.group(1)
                break
    return out


def kind(series):
    return "high" if series.startswith("KXHIGH") else "low"


def event_date(event_ticker):
    """'KXHIGHNY-26DEC07' -> date(2026, 12, 7)."""
    code = re.search(r"-(\d\d)([A-Z]{3})(\d\d)(?:-|$)", event_ticker)
    return dt.date(2000 + int(code[1]), MONTHS[code[2]], int(code[3]))


def decision_time(series, d, station):
    """Pre-registered decision time T (UTC) for target date d.

    highs: 06:00 local on d (before daytime heating; forecasts issued >= 24 h ahead cover the day).
    lows:  18:00 local on d-1 (before the overnight minimum).
    """
    tz = ZoneInfo(STATIONS[station][3])
    local = (dt.datetime.combine(d, dt.time(6)) if kind(series) == "high"
             else dt.datetime.combine(d - dt.timedelta(days=1), dt.time(18)))
    return local.replace(tzinfo=tz).astimezone(dt.timezone.utc)
