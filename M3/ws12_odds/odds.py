"""Load tennis-data.co.uk bookmaker odds and join them to the Kalshi-matched events.

The yearly files (e.g. 2025.xlsx, 2026.xlsx) are downloaded by hand from
http://www.tennis-data.co.uk/alldata.php into data/odds/raw/ (git-ignored: the site's terms
are personal / non-commercial use). They cover ATP main draws only, so qualifying and
Challenger events have no odds.

Columns used: Date, Tournament, Series, Round, Winner, Loser and the decimal odds
PSW/PSL (Pinnacle), B365W/B365L (Bet365), AvgW/AvgL and MaxW/MaxL (across bookmakers),
and BFEW/BFEL (Betfair exchange) where present.
"""
from __future__ import annotations

from pathlib import Path
import glob
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M1"))
from paris_forecast.tml import name_key  # noqa: E402

RAW = ROOT / "data/odds/raw"
BOOKS = {"pin": ("PSW", "PSL"), "b365": ("B365W", "B365L"), "avg": ("AvgW", "AvgL"),
         "max": ("MaxW", "MaxL"), "bfe": ("BFEW", "BFEL")}


def _td_name(s: str) -> tuple[str, str]:
    """'De Minaur A.' -> ('de minaur', 'a');  'Auger-Aliassime F.' -> ('auger aliassime', 'f')."""
    s = str(s).strip()
    m = re.match(r"^(.*?)\s+((?:[A-Z][a-z]?\.?-?\s?)+)$", s)
    sur, ini = (m.group(1), m.group(2)) if m else (s, "")
    return name_key(sur), name_key(ini)[:1]


def _full_keys(full: str) -> list[tuple[str, str]]:
    """'Nicolas Moreno de Alboran' -> [('moreno de alboran','n'), ('de alboran','n'), ('alboran','n')]."""
    t = name_key(full).split()
    if len(t) < 2:
        return [(" ".join(t), "")]
    return [(" ".join(t[i:]), t[0][0]) for i in range(1, len(t))]


def load_odds(raw_dir=RAW) -> pd.DataFrame:
    files = sorted(glob.glob(str(Path(raw_dir) / "*.xls*")) + glob.glob(str(Path(raw_dir) / "*.csv")))
    if not files:
        raise FileNotFoundError(f"no odds files in {raw_dir}: download them from tennis-data.co.uk")
    frames = []
    for f in files:
        d = pd.read_csv(f) if f.endswith(".csv") else pd.read_excel(f)
        d["src"] = Path(f).name
        frames.append(d)
    o = pd.concat(frames, ignore_index=True)
    o["Date"] = pd.to_datetime(o.Date)
    o = o[o.Winner.notna() & o.Loser.notna()].copy()
    for k, (w, l) in BOOKS.items():
        if w not in o:
            o[w] = o[l] = np.nan
        ow, ol = pd.to_numeric(o[w], errors="coerce"), pd.to_numeric(o[l], errors="coerce")
        ok = (ow > 1) & (ol > 1)
        iw, il = 1 / ow.where(ok), 1 / ol.where(ok)
        o[f"q_{k}_w"] = iw / (iw + il)            # proportional de-vig: P(winner wins)
        o[f"over_{k}"] = iw + il - 1               # bookmaker margin
    o[["w_sur", "w_ini"]] = o.Winner.map(_td_name).apply(pd.Series)
    o[["l_sur", "l_ini"]] = o.Loser.map(_td_name).apply(pd.Series)
    return o.reset_index(drop=True)


def join_odds(mm: pd.DataFrame, o: pd.DataFrame, lo_days=-2, hi_days=2) -> pd.DataFrame:
    """Attach odds to each Kalshi event (oriented to the YES player).

    Match on the pair of surnames (any suffix of the Kalshi full name) with the first
    initial checked when both sides have one, and the odds date within
    [settle date + lo_days, settle date + hi_days]. The odds row's winner must agree with
    the Kalshi outcome; disagreements are counted and dropped.
    """
    idx: dict[frozenset, list[int]] = {}
    for i, (ws, ls) in enumerate(zip(o.w_sur, o.l_sur)):
        idx.setdefault(frozenset((ws, ls)), []).append(i)
    dates = o.Date.values
    rows, n_disagree = [], 0
    for r in mm.itertuples():
        ka, kb = _full_keys(r.player), _full_keys(r.opponent)
        sd = np.datetime64(r.settle.normalize())
        best, bestgap, yes_won_row = None, None, None
        for sa, ia in ka:
            for sb, ib in kb:
                for i in idx.get(frozenset((sa, sb)), []):
                    gap = (dates[i] - sd) / np.timedelta64(1, "D")
                    if not lo_days <= gap <= hi_days:
                        continue
                    for a_is_w in (True, False):  # both, for same-surname pairs (Zverev v Zverev)
                        if (o.w_sur.iat[i] if a_is_w else o.l_sur.iat[i]) != sa:
                            continue
                        ini_a = o.w_ini.iat[i] if a_is_w else o.l_ini.iat[i]
                        ini_b = o.l_ini.iat[i] if a_is_w else o.w_ini.iat[i]
                        if (ini_a and ia and ini_a != ia) or (ini_b and ib and ini_b != ib):
                            continue
                        if best is None or abs(gap) < bestgap:
                            best, bestgap, yes_won_row = i, abs(gap), a_is_w
        if best is None:
            continue
        if int(yes_won_row) != r.y:
            n_disagree += 1
            continue
        rows.append((r.Index, best, yes_won_row))
    j = pd.DataFrame(rows, columns=["mi", "oi", "yes_is_winner"])
    cols = ["Date", "Tournament", "Series", "Round", "Winner", "Loser", "src"] + \
           [c for k in BOOKS for c in (f"q_{k}_w", f"over_{k}")]
    od = o.iloc[j.oi.values][cols].reset_index(drop=True).add_prefix("odds_")
    out = pd.concat([mm.loc[j.mi.values].reset_index(drop=True), od], axis=1)
    out["odds_yes_is_winner"] = j.yes_is_winner.values
    for k in BOOKS:
        q = out[f"odds_q_{k}_w"]
        out[f"p_{k}"] = np.where(out.odds_yes_is_winner, q, 1 - q)
    out.attrs["n_winner_disagree"] = n_disagree
    return out
