"""Player-name normalisation, so Kalshi, Sackmann and the charting files join up."""
from __future__ import annotations

import re
import unicodedata

# Spellings that still differ between sources after accent stripping:
# {"name as one source writes it": "name as Sackmann writes it"}. Add to it as joins fail.
ALIASES: dict[str, str] = {
    # Kalshi spelling -> Sackmann spelling (found by joining 2025-26 matches)
    "xinyu wang": "xin yu wang",
    "leylah annie fernandez": "leylah fernandez",
    "catherine mcnally": "caty mcnally",
    "maiar sherif ahmed abdelaziz": "mayar sherif",
    "maria carle": "maria lourdes carle",
    "yexin ma": "ye xin ma",
    "eudice chong": "eudice wong chong",
    "gabriela knutson": "gabriela andrea knutson",
    "raluca georgiana serban": "raluka serban",
    "ariana geerlings martinez": "ariana geerlings",
    "anna rogers": "anna sinclair rogers",
    # ATP port (Kalshi -> TennisMyLife), checked on the 8 players' events
    "martin damm jr": "martin damm",
}


def norm_name(name: str | None) -> str:
    """'Iga Świątek' -> 'iga swiatek'. Hyphens become spaces; punctuation goes."""
    if not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFKD", name)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("ł", "l").replace("Ł", "L").replace("ø", "o").replace("đ", "d")
    s = s.lower().replace("-", " ")
    s = re.sub(r"[^a-z ]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return ALIASES.get(s, s)


def last_name_key(name: str | None) -> str:
    n = norm_name(name)
    return n.split(" ")[-1] if n else ""
