"""Hand-built venue table for ATP tour events: canonical id, country (IOC), time zone, region.

Challenger and Davis Cup rows are not covered (location() returns None); features that need a
location treat them as unknown.
"""
from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from zoneinfo import ZoneInfo

# canonical id: (IOC country, IANA time zone, region)
VENUES = {
    "s-hertogenbosch": ("NED", "Europe/Amsterdam", "EU"),
    "atp-finals": ("ITA", "Europe/Rome", "EU"),
    "acapulco": ("MEX", "America/Mexico_City", "NA"),
    "adelaide": ("AUS", "Australia/Adelaide", "OC"),
    "almaty": ("KAZ", "Asia/Almaty", "AS"),
    "antwerp": ("BEL", "Europe/Brussels", "EU"),
    "athens": ("GRE", "Europe/Athens", "EU"),
    "atlanta": ("USA", "America/New_York", "NA"),
    "auckland": ("NZL", "Pacific/Auckland", "OC"),
    "australian-open": ("AUS", "Australia/Melbourne", "OC"),
    "barcelona": ("ESP", "Europe/Madrid", "EU"),
    "basel": ("SUI", "Europe/Zurich", "EU"),
    "bastad": ("SWE", "Europe/Stockholm", "EU"),
    "beijing": ("CHN", "Asia/Shanghai", "AS"),
    "belgrade": ("SRB", "Europe/Belgrade", "EU"),
    "brisbane": ("AUS", "Australia/Brisbane", "OC"),
    "brussels": ("BEL", "Europe/Brussels", "EU"),
    "bucharest": ("ROU", "Europe/Bucharest", "EU"),
    "buenos-aires": ("ARG", "America/Argentina/Buenos_Aires", "SA"),
    "canada": ("CAN", "America/Toronto", "NA"),
    "chengdu": ("CHN", "Asia/Shanghai", "AS"),
    "cincinnati": ("USA", "America/New_York", "NA"),
    "cordoba": ("ARG", "America/Argentina/Cordoba", "SA"),
    "dallas": ("USA", "America/Chicago", "NA"),
    "delray-beach": ("USA", "America/New_York", "NA"),
    "doha": ("QAT", "Asia/Qatar", "AS"),
    "dubai": ("UAE", "Asia/Dubai", "AS"),
    "eastbourne": ("GBR", "Europe/London", "EU"),
    "estoril": ("POR", "Europe/Lisbon", "EU"),
    "geneva": ("SUI", "Europe/Zurich", "EU"),
    "gstaad": ("SUI", "Europe/Zurich", "EU"),
    "halle": ("GER", "Europe/Berlin", "EU"),
    "hamburg": ("GER", "Europe/Berlin", "EU"),
    "hangzhou": ("CHN", "Asia/Shanghai", "AS"),
    "hong-kong": ("HKG", "Asia/Hong_Kong", "AS"),
    "houston": ("USA", "America/Chicago", "NA"),
    "indian-wells": ("USA", "America/Los_Angeles", "NA"),
    "kitzbuhel": ("AUT", "Europe/Vienna", "EU"),
    "los-cabos": ("MEX", "America/Mazatlan", "NA"),
    "lyon": ("FRA", "Europe/Paris", "EU"),
    "madrid": ("ESP", "Europe/Madrid", "EU"),
    "mallorca": ("ESP", "Europe/Madrid", "EU"),
    "marrakech": ("MAR", "Africa/Casablanca", "AF"),
    "marseille": ("FRA", "Europe/Paris", "EU"),
    "metz": ("FRA", "Europe/Paris", "EU"),
    "miami": ("USA", "America/New_York", "NA"),
    "monte-carlo": ("MON", "Europe/Monaco", "EU"),
    "montpellier": ("FRA", "Europe/Paris", "EU"),
    "munich": ("GER", "Europe/Berlin", "EU"),
    "newport": ("USA", "America/New_York", "NA"),
    "next-gen-finals": ("KSA", "Asia/Riyadh", "AS"),
    "paris-masters": ("FRA", "Europe/Paris", "EU"),
    "olympics-paris": ("FRA", "Europe/Paris", "EU"),
    "queens": ("GBR", "Europe/London", "EU"),
    "rio": ("BRA", "America/Sao_Paulo", "SA"),
    "roland-garros": ("FRA", "Europe/Paris", "EU"),
    "rome": ("ITA", "Europe/Rome", "EU"),
    "rotterdam": ("NED", "Europe/Amsterdam", "EU"),
    "santiago": ("CHI", "America/Santiago", "SA"),
    "shanghai": ("CHN", "Asia/Shanghai", "AS"),
    "stockholm": ("SWE", "Europe/Stockholm", "EU"),
    "stuttgart": ("GER", "Europe/Berlin", "EU"),
    "tokyo": ("JPN", "Asia/Tokyo", "AS"),
    "us-open": ("USA", "America/New_York", "NA"),
    "umag": ("CRO", "Europe/Zagreb", "EU"),
    "united-cup": ("AUS", "Australia/Sydney", "OC"),
    "vienna": ("AUT", "Europe/Vienna", "EU"),
    "washington": ("USA", "America/New_York", "NA"),
    "wimbledon": ("GBR", "Europe/London", "EU"),
    "winston-salem": ("USA", "America/New_York", "NA"),
}

ALIASES = {
    "'s-hertogenbosch": "s-hertogenbosch", "atp finals": "atp-finals", "atp tour finals": "atp-finals",
    "australian open": "australian-open", "buenos aires": "buenos-aires", "buenoa aires": "buenos-aires",
    "canada masters": "canada", "cincinnati masters": "cincinnati", "delray beach": "delray-beach",
    "hong kong": "hong-kong", "indian wells masters": "indian-wells", "los cabos": "los-cabos",
    "madrid masters": "madrid", "marrakesh": "marrakech", "miami masters": "miami",
    "monte carlo": "monte-carlo", "monte carlo masters": "monte-carlo",
    "next gen atp finals": "next-gen-finals", "next gen finals": "next-gen-finals",
    "paris masters": "paris-masters", "paris olympics": "olympics-paris", "queen's club": "queens",
    "rio de janeiro": "rio", "rio de jainero": "rio", "roland garros": "roland-garros",
    "rome masters": "rome", "shanghai masters": "shanghai", "us open": "us-open",
    "united cup": "united-cup",
}


def canon(name: str) -> str:
    n = str(name).strip().lower()
    if n in ALIASES:
        return ALIASES[n]
    n = n.replace(" ", "-")
    return n


def location(name: str):
    """(country, tz, region) or None for an unknown venue."""
    return VENUES.get(canon(name))


@lru_cache(maxsize=None)
def _zone(tz):
    return ZoneInfo(tz)


def utc_offset_hours(tz: str, when: datetime) -> float:
    """UTC offset (hours) of zone `tz` at naive-UTC time `when`."""
    from datetime import timezone
    return when.replace(tzinfo=timezone.utc).astimezone(_zone(tz)).utcoffset().total_seconds() / 3600


def local_hour(tz: str, when: datetime) -> float:
    from datetime import timezone
    t = when.replace(tzinfo=timezone.utc).astimezone(_zone(tz))
    return t.hour + t.minute / 60


# ---- extra venues for the late-finish confirmation test (time zone only) ----------------------
_CET = "Europe/Rome"
CHALLENGER_TZ = {  # keyed by TennisMyLife Challenger tourney_name
    "Abidjan": "Africa/Abidjan", "Abidjan 2": "Africa/Abidjan", "Aix-en-Provence": _CET, "Alicante": _CET,
    "Astana": "Asia/Almaty", "Asuncion": "America/Asuncion", "Augsburg": _CET, "BREST OPEN GROUPE VERT": _CET,
    "Banca Mediolanum Florence Open": _CET, "Bari": _CET, "Barletta": _CET, "Baton Rouge": "America/Chicago",
    "Bengaluru 2": "Asia/Kolkata", "Bengaluru 3": "Asia/Kolkata", "Birmingham": "Europe/London",
    "Bloomfield Hills": "America/Detroit", "Bogota": "America/Bogota", "Bonn": _CET, "Bordeaux": _CET,
    "Braga Open": "Europe/Lisbon", "Brasilia": "America/Sao_Paulo", "Brasov": "Europe/Bucharest",
    "Bratislava": _CET, "Braunschweig": _CET, "Brazzaville": "Africa/Brazzaville",
    "Brisbane 2": "Australia/Brisbane", "Brownsburg": "America/Indiana/Indianapolis",
    "Bucaramanga": "America/Bogota", "Buenos Aires Challenger": "America/Argentina/Buenos_Aires",
    "Bunschoten": _CET, "Busan": "Asia/Seoul", "Cagliari": _CET, "Campinas": "America/Sao_Paulo",
    "Cancun": "America/Cancun", "Cap Cana": "America/Santo_Domingo", "Cary": "America/New_York", "Cassis": _CET,
    "Catania": _CET, "Cattolica": _CET, "Centurion": "Africa/Johannesburg", "Centurion 2": "Africa/Johannesburg",
    "Cervia": _CET, "Challenger Ciudad de Guayaquil": "America/Guayaquil",
    "Challenger Dove Men+Care Antofagasta": "America/Santiago", "Chennai": "Asia/Kolkata", "Cherbourg": _CET,
    "Columbus Challenger": "America/New_York", "Como": _CET, "Copa Internacional de Tenis": "America/Sao_Paulo",
    "Cordenons": _CET, "Cordoba": "America/Argentina/Cordoba", "Costa do Sauipe Open": "America/Bahia",
    "Crete 1": "Europe/Athens", "Crete 2": "Europe/Athens", "Curitiba": "America/Sao_Paulo",
    "Dublin": "Europe/Dublin", "EUGENE Seoul Open 2025": "Asia/Seoul", "Eupago Porto Open": "Europe/Lisbon",
    "Ferrero Challenger": _CET, "Fort Worth Challenger": "America/Chicago", "Francavilla al Mare": _CET,
    "Genoa (Nuova Valletta)": _CET, "Genoa 2": _CET, "Granby": "America/Toronto", "Grodzisk Mazowiecki": _CET,
    "Guangzhou Huangpu International Tennis Open": "Asia/Shanghai",
    "Guangzhou Nansha International Challenger": "Asia/Shanghai", "Gwangju": "Asia/Seoul", "Hagen": _CET,
    "Hamburg": _CET, "Heilbronn": _CET, "Iasi": "Europe/Bucharest", "Ilkley": "Europe/London",
    "Istanbul": "Europe/Istanbul", "Istanbul Challenger TED Open": "Europe/Istanbul", "Jinan Open": "Asia/Shanghai",
    "Jingshan Open": "Asia/Shanghai", "Jiujiang": "Asia/Shanghai",
    "Jonathan Fried Men's Pro Challenger": "America/New_York", "Kia Open Cali": "America/Bogota",
    "Kigali": "Africa/Kigali", "Kigali 2": "Africa/Kigali", "Kingston 1": "America/Jamaica",
    "Kingston 2": "America/Jamaica", "Kosice": _CET, "Lexington": "America/New_York", "Liberec": _CET,
    "Liege": _CET, "Lille": _CET, "Lincoln": "America/Chicago", "Little Rock": "America/Chicago", "Lugano": _CET,
    "Lyon": _CET, "Madrid": _CET, "Maia Open": "Europe/Lisbon", "Manacor": _CET,
    "MarketBeat Open": "America/Chicago", "Mauthausen": _CET, "Menorca": _CET, "Metepec": "America/Mexico_City",
    "Mexico City": "America/Mexico_City", "Milan": _CET, "Miyazaki": "Asia/Tokyo", "Moldova": "Europe/Chisinau",
    "Monza": _CET, "Morelia": "America/Mexico_City", "Morelos": "America/Mexico_City", "Murcia": _CET,
    "Naples": _CET, "New Delhi": "Asia/Kolkata", "Newport": "America/Los_Angeles", "Ningbo": "Asia/Shanghai",
    "Nottingham": "Europe/London", "Nottingham 3": "Europe/London", "Noumea": "Pacific/Noumea",
    "Oeiras": "Europe/Lisbon", "Oeiras 2": "Europe/Lisbon", "Olbia": _CET, "Olbia Challenger": _CET,
    "Ostrava": _CET, "Palermo": _CET, "Parma": _CET, "Pau": _CET, "Perugia": _CET,
    "Phan Thiet 3": "Asia/Ho_Chi_Minh", "Phan Thiet 4": "Asia/Ho_Chi_Minh", "Phoenix": "America/Phoenix",
    "Piracicaba": "America/Sao_Paulo", "Plovdiv": "Europe/Sofia", "Plovdiv 2": "Europe/Sofia",
    "Plovdiv 3": "Europe/Sofia", "Plovdiv 4": "Europe/Sofia", "Porto (CTP)": "Europe/Lisbon", "Poznan": _CET,
    "Pozoblanco": _CET, "Prague": _CET, "Prostejov": _CET, "Pune": "Asia/Kolkata",
    "Quebec City": "America/Toronto", "Quimper": _CET, "Quito": "America/Guayaquil", "Rennes": _CET,
    "Road to the Rolex Shanghai Masters": "Asia/Shanghai", "Roehampton 1": "Europe/London",
    "Roehampton 2": "Europe/London", "Rome": _CET, "Royan": _CET, "Saint-Brieuc": _CET, "Saint-Tropez Open": _CET,
    "Samsun": "Europe/Istanbul", "San Diego 2": "America/Los_Angeles", "San Luis Potosi": "America/Mexico_City",
    "San Marino": _CET, "San Miguel de Tucuman": "America/Argentina/Tucuman", "Santa Cruz": "America/La_Paz",
    "Santa Cruz de la Sierra 2": "America/La_Paz", "Santiago": "America/Santiago", "Santos": "America/Sao_Paulo",
    "Sao Leopoldo": "America/Sao_Paulo", "Sao Paulo": "America/Sao_Paulo", "Sarasota": "America/New_York",
    "Savannah": "America/New_York", "Segovia": _CET, "Seville": _CET, "Shenzhen (Futian)": "Asia/Shanghai",
    "Shymkent": "Asia/Almaty", "Sion": _CET, "Slovak Open": _CET, "Split": _CET, "Szczecin": _CET,
    "TAIWAN SANTAIZI CHALLENGER": "Asia/Taipei", "Tallahassee": "America/New_York", "Tampere": "Europe/Helsinki",
    "Targu Mures": "Europe/Bucharest", "Tenerife 2": "Atlantic/Canary", "Thionville": _CET,
    "Tiburon Challenger": "America/Los_Angeles", "Tigre": "America/Argentina/Buenos_Aires",
    "Tigre 2": "America/Argentina/Buenos_Aires", "Todi": _CET, "Trieste": _CET, "Troyes": _CET, "Tulln": _CET,
    "Tunis": "Africa/Tunis", "Tyler": "America/Chicago", "Valencia": _CET, "Vancouver": "America/Vancouver",
    "Vicenza": _CET, "Villa Maria": "America/Argentina/Cordoba", "Winnipeg": "America/Winnipeg",
    "Wuning": "Asia/Shanghai", "Wuxi": "Asia/Shanghai", "Yokkaichi": "Asia/Tokyo", "Zadar": _CET, "Zagreb": _CET,
    "Zhangjiagang": "Asia/Shanghai", "Zug": _CET, "l'Open Auvergne-Rhone-Alpes de Roanne": _CET,
}
# names that arrive with broken encodings in TML ("Bel�m"): match on a clean fragment
_CHALL_FRAGMENTS = {"Lisboa Bel": "Europe/Lisbon", "Open de Vend": _CET, "di Biella": _CET}


def challenger_tz(name: str):
    if name in CHALLENGER_TZ:
        return CHALLENGER_TZ[name]
    return next((tz for frag, tz in _CHALL_FRAGMENTS.items() if frag in str(name)), None)
