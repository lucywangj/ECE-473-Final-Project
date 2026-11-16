"""TennisMyLife (TML) match database as a supplementary serve-rating source.

https://stats.tennismylife.org/tennis-match-database publishes per-match totals in
Sackmann's tennis_atp layout (w_svpt, w_1stWon, w_2ndWon, l_...). We turn each match
into two rows of the canonical serve table (server, returner, n, won) so the domain
model's ServeReturnRatings can train on months the Match Charting Project has not
charted yet, and on lower-level players MCP rarely charts.

Policies
--------
* Dates: TML ``tourney_date`` is usually the tournament START. A row's ``date`` is set
  to an upper bound on when the match finished (start + tournament length), so
  ``date < cutoff`` never admits a match played on or after a forecast cutoff.
* Names: TML spellings are mapped onto MCP spellings (case, hyphens, apostrophes,
  accents, plus a short alias table) so one player has one rating.
* Overlap: when the MCP history already holds a match, MCP's point-validated row wins
  and the TML copy is dropped at fit time (``drop_mcp_overlap``).
* Licence: personal/educational/non-commercial use only; raw CSVs must not be
  redistributed, so data/tennismylife/ is git-ignored and rebuilt by
  M1/scripts/prepare_tml.py.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import unicodedata
import urllib.request

import numpy as np
import pandas as pd

BASE_URL = "https://stats.tennismylife.org/data/"
SOURCE_PAGE = "https://stats.tennismylife.org/tennis-match-database"
SCHEMA_VERSION = 2
LEVEL_FILES = {"tour": "{y}.csv", "challenger": "{y}_challenger.csv",
               "qualifying": "atp_quali/{y}_atp_quali.csv"}
SERVE_COLUMNS = ["match_id", "date", "surface", "indoor", "tour_level", "server", "returner",
                 "n", "won", "source", "level", "tourney_start"]
RESULT_COLUMNS = ["match_id", "date", "surface", "round", "player1", "player2", "match_winner",
                  "tour_level", "level", "tourney_start"]

# TML spelling -> MCP spelling, for names the normalised key cannot reconcile.
ALIASES = {
    "Albert Ramos-Vinolas": "Albert Ramos", "Yunchaokete Bu": "Bu Yunchaokete",
    "Soonwoo Kwon": "Soon Woo Kwon", "Victor Estrella Burgos": "Victor Estrella",
    "Roberto Cid Subervi": "Roberto Cid", "Tomas Barrios Vera": "Marcelo Tomas Barrios Vera",
    "Abdullah Shelbayh": "Abedallah Shelbayh", "Duckhee Lee": "Duck Hee Lee",
    "Franko Skugor": "Franco Skugor", "Johan Tatlot": "Johan Sebastien Tatlot",
    "Alexandr Cozbinov": "Alexander Cozbinov", "Seongchan Hong": "Seong Chan Hong",
}


def name_key(name: str) -> str:
    x = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    x = re.sub(r"['’`]", "", x)
    x = re.sub(r"[-._]", " ", x)
    return re.sub(r"\s+", " ", x).strip()


def download(raw_dir, years, levels=tuple(LEVEL_FILES)):
    """Fetch the yearly CSVs (local, git-ignored copy; do not redistribute)."""
    raw = Path(raw_dir)
    for y in years:
        for level in levels:
            rel = LEVEL_FILES[level].format(y=y)
            target = raw / Path(rel).name
            target.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(BASE_URL + rel, headers={"User-Agent": "ece473-coursework"})
            with urllib.request.urlopen(req, timeout=60) as r:
                target.write_bytes(r.read())


def _duration_days(level, draw_size):
    """Conservative tournament length from (main-draw) start date to the final."""
    draw = pd.to_numeric(draw_size, errors="coerce").fillna(0)
    return np.select([level.eq("G") | draw.ge(96), level.isin(["A", "O"])], [15, 11], default=8)


def _read_raw(raw_dir, years, levels):
    frames = []
    for y in years:
        for level in levels:
            path = Path(raw_dir) / Path(LEVEL_FILES[level].format(y=y)).name
            if not path.exists():
                raise FileNotFoundError(f"{path} missing; run M1/scripts/prepare_tml.py --download")
            df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8",
                             encoding_errors="replace")
            frames.append(df.assign(level=level, source_file=path.name))
    return pd.concat(frames, ignore_index=True)


def build_supplement(raw_dir, years, levels=tuple(LEVEL_FILES), canonical_names=()):
    """Return (serve rows, match results, audit counts).

    Serve rows (canonical serve schema) feed the domain model; results
    (winner = player1) feed every Elo-based baseline, so all models see the same
    extra history. Results keep matches without serve stats but drop walkovers.
    """
    t = _read_raw(raw_dir, years, levels)
    audit = {"raw_matches": len(t)}
    for c in ["winner_name", "loser_name", "tourney_name"]:
        t[c] = t[c].str.replace(r"\s+", " ", regex=True).str.strip()
    t = t.drop_duplicates(["source_file", "tourney_id", "match_num", "winner_name", "loser_name"])
    audit["after_duplicate_drop"] = len(t)

    # Name canonicalisation: MCP spelling if known, else the most common TML spelling.
    canon = {name_key(n): n for n in canonical_names}
    tml_names = pd.concat([t.winner_name, t.loser_name])
    common = tml_names.groupby(tml_names.map(name_key)).agg(lambda s: s.value_counts().index[0])

    def to_canonical(n):
        n = ALIASES.get(n, n)
        k = name_key(n)
        return canon.get(k, common.get(k, n))

    mapping = {n: to_canonical(n) for n in tml_names.unique()}
    t["winner"], t["loser"] = t.winner_name.map(mapping), t.loser_name.map(mapping)

    t["tourney_date"] = pd.to_datetime(t.tourney_date, format="%Y%m%d", errors="coerce")
    t["tourney_start"] = t.groupby(["source_file", "tourney_id"]).tourney_date.transform("min")
    t["date"] = t.tourney_start + pd.to_timedelta(_duration_days(t.tourney_level, t.draw_size), unit="D")
    t["surface"] = t.surface.str.title()
    t["tour_level"] = t.level.eq("tour")
    t["match_id"] = ("TML-" + t.level + "-" + t.tourney_id + "-" + t.match_num.astype(str) + "-"
                     + t.winner.str.replace(" ", "_") + "-" + t.loser.str.replace(" ", "_"))
    played = ~t.score.str.contains(r"W/O|DEF|^$", case=False, regex=True)
    ok = t.tourney_start.notna() & t.winner.ne("") & t.loser.ne("") & t.winner.ne(t.loser)
    ok &= t.surface.isin(["Hard", "Clay", "Grass"])
    results = t[ok & played].rename(columns={"winner": "player1", "loser": "player2"}).assign(match_winner=1)
    results = results[RESULT_COLUMNS].sort_values(["date", "match_id"]).reset_index(drop=True)
    audit["result_matches"] = len(results)
    counts = ["w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon", "w_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon", "l_df"]
    for c in counts:
        t[c] = pd.to_numeric(t[c], errors="coerce")
    checks = {
        "missing_date_or_players": t.tourney_start.isna() | t.winner.eq("") | t.loser.eq("") | t.winner.eq(t.loser),
        "unsupported_surface": ~t.surface.isin(["Hard", "Clay", "Grass"]),
        "missing_serve_stats": t[counts[:4] + counts[5:9]].isna().any(axis=1) | t.w_svpt.le(0) | t.l_svpt.le(0),
    }
    for side in "wl":
        svpt, first_in, first_won, second_won = (t[f"{side}_{c}"] for c in ["svpt", "1stIn", "1stWon", "2ndWon"])
        checks[f"inconsistent_serve_counts_{side}"] = ~(
            first_in.le(svpt) & first_won.le(first_in) & second_won.le(svpt - first_in) & first_won.ge(0) & second_won.ge(0))
    bad = pd.Series(False, index=t.index)
    for reason, mask in checks.items():
        audit[reason] = int((mask & ~bad).sum())
        bad |= mask
    t = t[~bad].copy()
    audit["kept_matches"] = len(t)

    t["indoor"] = t.indoor.eq("I") & t.surface.eq("Hard")
    rows = []
    for side, server, returner in [("w", "winner", "loser"), ("l", "loser", "winner")]:
        r = t[["match_id", "date", "surface", "indoor", "tour_level", "level", "tourney_start"]].copy()
        r["server"], r["returner"] = t[server], t[returner]
        r["n"] = t[f"{side}_svpt"].astype(int)
        r["won"] = (t[f"{side}_1stWon"] + t[f"{side}_2ndWon"]).astype(int)
        rows.append(r)
    serve = pd.concat(rows, ignore_index=True).assign(source="tennismylife")
    serve = serve[SERVE_COLUMNS].sort_values(["date", "match_id", "server"]).reset_index(drop=True)
    audit["serve_rows"] = len(serve)
    audit["renamed_to_mcp_spelling"] = int(sum(k != v for k, v in mapping.items() if v in set(canonical_names)))
    return serve, results, audit


def drop_mcp_overlap(supplement, mcp, window_days=(-3, 16)):
    """Remove TML matches that the MCP history already covers (MCP takes precedence).

    A TML match overlaps when the same unordered player pair has an MCP row dated
    within ``window_days`` of the TML tournament start. Works on serve tables
    (server/returner) and match tables (player1/player2).
    """
    if supplement.empty or mcp.empty:
        return supplement
    pair = lambda a, b: np.where(a < b, a + "|" + b, b + "|" + a)
    cols = lambda df: ("server", "returner") if "server" in df else ("player1", "player2")
    a, b = cols(mcp)
    mcp = pd.DataFrame({"pair": pair(mcp[a].values.astype(str), mcp[b].values.astype(str)),
                        "mcp_date": mcp.date.values}).drop_duplicates()
    a, b = cols(supplement)
    sup = supplement.assign(pair=pair(supplement[a].values.astype(str), supplement[b].values.astype(str)))
    hit = sup[["match_id", "pair", "tourney_start"]].drop_duplicates().merge(mcp, on="pair")
    delta = (hit.mcp_date - hit.tourney_start).dt.days
    covered = set(hit.loc[delta.between(*window_days), "match_id"])
    return supplement[~supplement.match_id.isin(covered)]


def save_supplement(serve, results, audit, raw_dir, out_dir, years, levels):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    serve.to_csv(out / "serve.csv", index=False)
    results.to_csv(out / "results.csv", index=False)
    files = []
    for p in sorted(Path(raw_dir).glob("*.csv")):
        files.append({"file": p.name, "bytes": p.stat().st_size,
                      "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    report = {"schema_version": SCHEMA_VERSION, "source": SOURCE_PAGE, "years": list(years),
              "levels": list(levels), "audit": audit, "raw_files": files,
              "date_range": {"start": str(serve.date.min().date()), "end": str(serve.date.max().date())},
              "rows_by_level": serve.groupby("level").size().to_dict(),
              "policy": {"date": "tournament start + conservative tournament length (upper bound on match date)",
                         "names": "mapped to MCP spellings where a normalised key or alias matches",
                         "overlap": "MCP rows take precedence; TML duplicates dropped at fit time",
                         "licence": "TennisMyLife terms: personal/educational/non-commercial use; raw CSVs not redistributed"}}
    (out / "quality_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def _load(path, name, levels, flags):
    path = Path(path)
    report = json.loads((path / "quality_report.json").read_text(encoding="utf-8"))
    if report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported TML schema version; rerun M1/scripts/prepare_tml.py")
    s = pd.read_csv(path / name, parse_dates=["date", "tourney_start"])
    for c in flags:
        s[c] = s[c].astype(str).str.lower().map({"true": True, "false": False}).astype(bool)
    if levels is not None:
        s = s[s.level.isin(levels)]
    return s.reset_index(drop=True)


def load_supplement(path, levels=None):
    """Serve rows for the domain model."""
    return _load(path, "serve.csv", levels, ["indoor", "tour_level"])


def load_results(path, levels=None):
    """Match results (player1 won) for the Elo-based baselines."""
    return _load(path, "results.csv", levels, ["tour_level"])
