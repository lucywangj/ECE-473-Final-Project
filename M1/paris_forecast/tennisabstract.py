"""Convert Tennis Abstract charting pages into raw-MCP-shaped rows.

tennisabstract.com publishes charted matches months before the GitHub CSVs.
Each page embeds the same point log for every year, with three differences
from charting-m-points*.csv:

- sets, games and points are all SERVER-first (the CSV keeps sets/games p1-first);
- there is no point-winner column, so it is inferred from the next pre-point
  state with score_validation.advance (the last point must end the match);
- there are no shot codes. "Unknown." points are the MCP's outcome-only S/R
  rows; other points get a placeholder code that the pipeline treats as charted.

The rows are written in the raw MCP layout so Josh's pipeline cleans them unchanged.
"""
from __future__ import annotations

import html
import re

import pandas as pd

from .data import FINAL_SET_RULE, POINT_MAP
from .mcp_pipeline import BASIC_COUNTS
from .score_validation import advance

INDEX_URL = "https://www.tennisabstract.com/charting/meta.html"
PAGE_URL = "https://www.tennisabstract.com/charting/{}.html"
MATCH_LINK = re.compile(r'href="(\d{8}-M-[^"/]+)\.html"')
PLAYER_LINK = re.compile(r'player\.cgi\?p=[^"]*">([^<]+)</a>')
SURFACE = re.compile(r"\\n(Hard|Clay|Grass) Average")
SERVE_HEADER = ["Pts", "Won", "Aces", "Unret", "FcdE", "<=3W", "Wide", "Body", "T"]
CHARTED_CODE = "web"  # placeholder: the page has descriptions, not MCP shot codes
POINT_LABEL = {v: k for k, v in POINT_MAP.items()}


def match_ids(index_html: str, pattern: str) -> list[str]:
    rx = re.compile(pattern)
    return sorted({m for m in MATCH_LINK.findall(index_html) if rx.search(m)})


def _clean(cell: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", cell)).replace("‑", "-")
    return re.sub(r"\s+", " ", text).strip()


def _table(page: str, var: str) -> list[list[str]]:
    m = re.search(rf"var {var} = '(.*?)';", page, re.S)
    if not m:
        raise ValueError(f"page has no '{var}' table")
    return [[_clean(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)]
            for tr in re.findall(r"<tr>(.*?)</tr>", m.group(1), re.S)]


def _pair(text: str) -> tuple[str, str]:
    a, b = text.split("-")
    return a, b


def _players(mid: str, page: str) -> tuple[str, str]:
    h2 = re.search(r"<h2>(.*?)</h2>", page, re.S)
    names = PLAYER_LINK.findall(h2.group(1)) if h2 else []
    if len(names) != 2:
        raise ValueError(f"{mid}: cannot read the two player names")
    p1, p2 = (_clean(n) for n in names)
    if not mid.endswith(f"-{p1}-{p2}".replace(" ", "_")):
        raise ValueError(f"{mid}: page players {p1!r}, {p2!r} do not match the match id")
    return p1, p2


def _states(mid, rows, p1, p2, best_of, rule):
    """Player-oriented pre-point states, in score_validation's tuple layout."""
    out = []
    for r in rows:
        if r[0] not in (p1, p2):
            raise ValueError(f"{mid}: unknown server {r[0]!r}")
        server1 = r[0] == p1
        (ss, sr), (gs, gr), (ps, pr) = (_pair(x) for x in r[1:4])
        sets = (int(ss), int(sr)) if server1 else (int(sr), int(ss))
        games = (int(gs), int(gr)) if server1 else (int(gr), int(gs))
        final = sum(sets) == best_of - 1
        tb = games == (6, 6) and not (final and rule == "adv")
        sp, rp = (int(ps), int(pr)) if tb else (POINT_MAP[ps], POINT_MAP[pr])
        pts = (sp, rp) if server1 else (rp, sp)
        out.append((*sets, *games, *pts, server1, tb))
    return out


def _point_winners(states, best_of, rule):
    """p1_won per point, or None when no single outcome reaches the next state."""
    winners = []
    for i, state in enumerate(states):
        nxt = states[i + 1] if i + 1 < len(states) else None
        options = []
        for p1_won in (True, False):
            new, winner = advance(state, p1_won, best_of, rule)
            if (winner is not None) if nxt is None else (winner is None and new == nxt):
                options.append(p1_won)
        winners.append(options[0] if len(options) == 1 else None)
    return winners


def _serve_basics(mid, page, p1, p2):
    rows = _table(page, "serve")
    header = [h.split("---")[0] for h in rows[0][1:]]
    if header != SERVE_HEADER:
        raise ValueError(f"{mid}: unexpected serve table header {header}")
    section = []
    for r in rows[1:]:  # stop at the next section (e.g. DIRECTION) of the same table
        if r and r[0] and not r[0].endswith((" Total", " 1st", " 2nd")):
            break
        section.append(r)
    totals = [r for r in section if r and r[0].endswith(" Total")]
    if len(totals) != 2:
        raise ValueError(f"{mid}: expected two serve Total rows, found {len(totals)}")
    return [{"match_id": mid, "player": player, "row": "Total",
             **{c: int(v.split()[0]) for c, v in zip(BASIC_COUNTS, r[1:])}}
            for player, r in zip((p1, p2), totals)]


def parse_page(mid: str, page: str, *, best_of: int = 3, final_tb: str = "1",
               surface: str = "Hard"):
    """Return (match row, point rows, ServeBasics Total rows) in raw MCP layout."""
    p1, p2 = _players(mid, page)
    found = SURFACE.search(page)
    date, _, tournament, rnd = mid.split("-")[:4]
    match = {"match_id": mid, "Player 1": p1, "Player 2": p2, "Date": date,
             "Tournament": tournament, "Round": rnd,
             "Surface": found.group(1) if found else surface,
             "Best of": str(best_of), "Final TB?": final_tb}
    rows = [r for r in _table(page, "pointlog")[1:] if r and r[0]]  # drop header/spacers
    rule = FINAL_SET_RULE[final_tb]
    states = _states(mid, rows, p1, p2, best_of, rule)
    points = []
    for i, (r, st, p1_won) in enumerate(zip(rows, states, _point_winners(states, best_of, rule)), 1):
        s1, s2, g1, g2, *_, server1, _tb = st
        server_won = None if p1_won is None else p1_won == server1
        desc = r[4].lower() if len(r) > 4 else ""
        if p1_won is None:
            code = CHARTED_CODE
        elif desc == "unknown.":
            code = "S" if server_won else "R"
        elif "penalty" in desc:
            code = "Q" if server_won else "P"
        else:
            code = CHARTED_CODE
        points.append({"match_id": mid, "Pt": i, "Set1": s1, "Set2": s2, "Gm1": g1, "Gm2": g2,
                       "Pts": r[3], "Svr": 1 if server1 else 2,
                       # Blank winner = unresolvable transition; the pipeline audits and drops it.
                       "PtWinner": "" if p1_won is None else (1 if p1_won else 2), "1st": code})
    return match, points, _serve_basics(mid, page, p1, p2)


def to_raw_frames(parsed) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stack parse_page outputs into charting-m-matches/points/stats-ServeBasics frames."""
    matches = pd.DataFrame([m for m, _, _ in parsed])
    points = pd.DataFrame([p for _, pts, _ in parsed for p in pts])
    serve = pd.DataFrame([s for _, _, sb in parsed for s in sb])
    return matches, points, serve
