"""Josh's authoritative MCP cleaning pipeline. See DATA_PIPELINE_README.md."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

import numpy as np
import pandas as pd

from .data import INDOOR_EVENTS, NON_TOUR_PATTERNS, POINT_MAP, FINAL_SET_RULE, serve_table
from .score_validation import STATE_COLUMNS, replay

SCHEMA_VERSION = 1
SOURCE_URL = "https://github.com/JeffSackmann/tennis_MatchChartingProject"
MATCH_COLUMNS = ["match_id", "date", "tournament", "round", "surface", "indoor", "best_of",
                 "final_set_rule", "final_tb", "p1", "p2", "tour_level", "indoor_source"]
POINT_COLUMNS = ["match_id", "pt"] + STATE_COLUMNS + ["p1_won", "state_ok", "point_kind", "source_file", "source_row"]
SERVE_COLUMNS = ["match_id", "date", "surface", "indoor", "tour_level", "server", "returner", "n", "won"]
OVERVIEW_COUNTS = ["serve_pts", "aces", "dfs", "first_in", "first_won", "second_in", "second_won",
                   "bk_pts", "bp_saved", "return_pts", "return_pts_won", "winners", "winners_fh",
                   "winners_bh", "unforced", "unforced_fh", "unforced_bh"]
BASIC_COUNTS = ["pts", "pts_won", "aces", "unret", "forced_err", "pts_won_lte_3_shots", "wide", "body", "t"]


@dataclass
class CleanDataset:
    matches: pd.DataFrame
    points: pd.DataFrame
    serve: pd.DataFrame
    match_totals: pd.DataFrame
    audit: pd.DataFrame
    report: dict


class Audit:
    def __init__(self):
        self.rows = []
        self.inputs = {}

    def add(self, stage, reason, match_id="", rows=1, detail=""):
        self.rows.append({"stage": stage, "reason": reason, "match_id": str(match_id),
                          "rows": int(rows), "detail": str(detail)})

    def reject(self, stage, reason, frame):
        for mid, group in frame.groupby("match_id", dropna=False, sort=False):
            self.add(stage, reason, mid, len(group))

    def frame(self):
        return pd.DataFrame(self.rows, columns=["stage", "reason", "match_id", "rows", "detail"])


def _text(x):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(x)).replace("_", " ")).strip()


def _read(path, audit, required, optional=()):
    """Fail on schema drift or malformed CSV; never silently skip source lines."""
    path = Path(path)
    columns = set(required) | set(optional)
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(path, dtype=str, encoding=encoding, keep_default_na=False,
                             usecols=lambda c: c in columns)
            break
        except UnicodeDecodeError:
            if encoding == "latin-1":
                raise
    missing = set(required) - set(df)
    if missing:
        raise ValueError(f"{path.name}: missing required columns {sorted(missing)}")
    for c in df:
        df[c] = df[c].str.strip()
    audit.inputs[path.name] = {"rows": len(df), "encoding": encoding}
    df["source_file"] = path.name
    df["source_row"] = np.arange(2, len(df) + 2)  # CSV record number, header = 1
    return df


def _dedupe(df, keys, audit, stage):
    # Ignore record location and shot annotations not consumed by either model.
    values = [c for c in df if c not in ("source_file", "source_row")]
    same = df.duplicated(values)
    audit.reject(stage, "exact_duplicate", df[same])
    df = df[~same].copy()
    conflict = df.duplicated(keys, keep=False)
    bad_ids = set(df.loc[conflict, "match_id"])
    audit.reject(stage, "conflicting_duplicate", df[conflict])
    return df[~df.match_id.isin(bad_ids)].copy(), bad_ids


def _integer(series):
    n = pd.to_numeric(series, errors="coerce")
    return n, n.notna() & np.isfinite(n) & n.ge(0) & n.mod(1).eq(0)


def clean_matches(mcp_dir, *, audit=None):
    audit = audit or Audit()
    raw = ["match_id", "Player 1", "Player 2", "Date", "Tournament", "Round", "Surface", "Best of", "Final TB?"]
    m = _read(Path(mcp_dir) / "charting-m-matches.csv", audit, raw)
    m = m.rename(columns={"Player 1": "p1", "Player 2": "p2", "Tournament": "tournament",
                          "Surface": "surface", "Best of": "best_of", "Final TB?": "final_tb", "Round": "round"})
    for c in ["p1", "p2", "tournament", "round"]:
        m[c] = m[c].map(_text)
    m["surface"] = m.surface.str.title()
    m["final_tb"] = m.final_tb.str.upper()
    m, _ = _dedupe(m, ["match_id"], audit, "matches")
    m["date"] = pd.to_datetime(m.Date, format="%Y%m%d", errors="coerce")
    m["best_of"], _ = _integer(m.best_of)
    checks = {
        "invalid_match_id_or_gender": ~m.match_id.str.match(r"^\d{8}-M-"),
        "invalid_date": m.date.isna() | ~m.Date.str.fullmatch(r"\d{8}"),
        "date_id_mismatch": m.Date.ne(m.match_id.str[:8]),
        "missing_or_identical_players": m.p1.eq("") | m.p2.eq("") | m.p1.eq(m.p2),
        "doubles_not_supported": m.p1.str.contains(r"[/&]") | m.p2.str.contains(r"[/&]"),
        "unsupported_best_of": ~m.best_of.isin([3, 5]),
        "unsupported_surface": ~m.surface.isin(["Hard", "Clay", "Grass"]),
        "unknown_or_unsupported_final_rule": ~m.final_tb.isin(FINAL_SET_RULE),
        "missing_tournament_or_round": m.tournament.eq("") | m["round"].eq(""),
    }
    bad = pd.Series(False, index=m.index)
    for reason, mask in checks.items():
        audit.reject("matches", reason, m[mask])
        bad |= mask
    m = m[~bad].copy()
    m["best_of"] = m.best_of.astype(int)
    m["final_set_rule"] = m.final_tb.map(FINAL_SET_RULE)
    m["indoor"] = m.surface.eq("Hard") & m.tournament.isin(INDOOR_EVENTS)
    m["indoor_source"] = "tournament_heuristic"
    m["tour_level"] = ~m.tournament.str.contains(NON_TOUR_PATTERNS)
    return m[MATCH_COLUMNS].sort_values(["date", "match_id"]).reset_index(drop=True)


def clean_points(mcp_dir, matches, audit=None):
    audit = audit or Audit()
    paths = sorted(Path(mcp_dir).glob("charting-m-points*.csv"))
    if not paths:
        raise FileNotFoundError(f"No charting-m-points*.csv files in {mcp_dir}")
    use = ["match_id", "Pt", "Set1", "Set2", "Gm1", "Gm2", "Pts", "Svr", "PtWinner", "1st"]
    frames = [_read(p, audit, use, ["TbSet", "TB?"]) for p in paths]
    pts = pd.concat(frames, ignore_index=True).fillna("")
    eligible = pts.match_id.isin(matches.match_id)
    audit.reject("points", "metadata_unavailable_or_rejected", pts[~eligible])
    pts = pts[eligible].copy()
    pts["Pts"] = pts.Pts.str.upper().str.replace(" ", "", regex=False)
    # The workbook's Instructions distinguish unobserved S/R outcomes and P/Q
    # penalties from charted serve points. Official aggregate totals omit these.
    pts["point_kind"] = np.select([pts["1st"].isin(["S", "R"]), pts["1st"].isin(["P", "Q"])],
                                  ["outcome_only", "penalty"], default="charted")
    numeric = ["Pt", "Set1", "Set2", "Gm1", "Gm2", "Svr", "PtWinner"]
    invalid = pd.Series(False, index=pts.index)
    for c in numeric:
        pts[c], ok = _integer(pts[c])
        invalid |= ~ok
    invalid |= ~pts.Svr.isin([1, 2]) | ~pts.PtWinner.isin([1, 2]) | pts.Pt.lt(1)
    invalid |= pts["1st"].eq("")
    special = pts["1st"].isin(["S", "R", "P", "Q"])
    invalid |= special & pts.Svr.eq(pts.PtWinner).ne(pts["1st"].isin(["S", "Q"]))
    bad_ids = set(pts.loc[invalid, "match_id"])
    audit.reject("points", "invalid_integer_server_or_winner", pts[invalid])
    pts = pts[~pts.match_id.isin(bad_ids)].copy()
    pts[numeric] = pts[numeric].astype(int)
    pts = pts.drop(columns="1st")  # full shot-code disagreements are outside this model's contract
    for c in ["TbSet", "TB?"]:
        if c in pts:
            pts[c] = pts[c].str.lower().replace({"1": "true", "0": "false"})
    pts, conflicts = _dedupe(pts, ["match_id", "Pt"], audit, "points")
    bad_ids |= conflicts
    pts = pts.sort_values(["match_id", "Pt"])
    meta = matches.set_index("match_id")
    final = (pts.Set1 + pts.Set2).eq(pts.match_id.map(meta.best_of) - 1)
    adv = final & pts.match_id.map(meta.final_set_rule).eq("adv")
    tb = pts.Gm1.eq(6) & pts.Gm2.eq(6) & ~adv
    valid = pd.Series(True, index=pts.index)
    if "TbSet" in pts:
        valid &= pts.TbSet.eq(np.where(adv, "false", "true"))
    if "TB?" in pts:
        valid &= pts["TB?"].eq("") | pts["TB?"].eq(np.where(tb, "true", "false"))
    sides = pts.Pts.str.extract(r"^([A-Z0-9]+)-([A-Z0-9]+)$")
    sp = sides[0].map(POINT_MAP).where(~tb, pd.to_numeric(sides[0], errors="coerce"))
    rp = sides[1].map(POINT_MAP).where(~tb, pd.to_numeric(sides[1], errors="coerce"))
    valid &= sp.notna() & rp.notna()
    bad_ids |= set(pts.loc[~valid, "match_id"])
    audit.reject("points", "unparseable_score_or_tiebreak_rule", pts[~valid])
    serving = pts.Svr.eq(1)
    out = pd.DataFrame({
        "match_id": pts.match_id, "pt": pts.Pt, "sets1": pts.Set1, "sets2": pts.Set2,
        "games1": pts.Gm1, "games2": pts.Gm2,
        "pts1": sp.where(serving, rp), "pts2": rp.where(serving, sp),
        "p1_serving": serving, "in_tiebreak": tb, "p1_won": pts.PtWinner.eq(1),
        "state_ok": True, "source_file": pts.source_file, "source_row": pts.source_row,
        "point_kind": pts.point_kind,
    })
    out = out[~out.match_id.isin(bad_ids)].copy()
    out[["pt"] + STATE_COLUMNS[:6]] = out[["pt"] + STATE_COLUMNS[:6]].astype(int)
    states = {mid: ("invalid", None) for mid in bad_ids}
    for mid, group in out.groupby("match_id", sort=False):
        m = meta.loc[mid]
        status, winner, reason, pt = replay(group, int(m.best_of), m.final_set_rule)
        states[mid] = (status, winner)
        if reason:
            audit.add("points", reason, mid, len(group), f"first offending source Pt={pt}")
            bad_ids.add(mid)
        elif status == "partial":
            audit.add("points", "incomplete_match_no_outcome", mid, len(group))
    out = out[~out.match_id.isin(bad_ids)].reset_index(drop=True)
    for kind in ["outcome_only", "penalty"]:
        audit.reject("points", f"{kind}_excluded_from_serve_and_evaluation", out[out.point_kind.eq(kind)])
    return out[POINT_COLUMNS], states


def clean_winners(points, matches):
    """Only a contiguous, fully replayed terminal match receives an outcome."""
    meta = matches.set_index("match_id")
    rows = []
    for mid, g in points.sort_values(["match_id", "pt"]).groupby("match_id", sort=False):
        if mid not in meta.index or ("state_ok" in g and not g.state_ok.all()):
            continue
        m = meta.loc[mid]
        status, winner, _, _ = replay(g, int(m.best_of), m.final_set_rule)
        if status == "complete":
            rows.append((mid, int(winner == 1)))
    return pd.DataFrame(rows, columns=["match_id", "p1_wins"])


def _aggregate_source(root, matches, audit, kind):
    overview = kind == "Overview"
    scope, counts = ("set", OVERVIEW_COUNTS) if overview else ("row", BASIC_COUNTS)
    path = root / f"charting-m-stats-{kind}.csv"
    if not path.exists():
        audit.add("aggregates", "missing_optional_source", detail=path.name, rows=0)
        return pd.DataFrame(columns=["match_id", "player"] + counts)
    raw = _read(path, audit, ["match_id", "player", scope] + counts)
    totals = raw[raw[scope].str.casefold().eq("total")].copy()
    audit.add("aggregates", f"{kind}_subtotals_not_used", rows=len(raw) - len(totals))
    eligible = totals.match_id.isin(matches.match_id)
    audit.reject("aggregates", f"{kind}_metadata_unavailable_or_rejected", totals[~eligible])
    totals = totals[eligible].copy()
    totals["player"] = totals.player.map(_text)
    totals, _ = _dedupe(totals, ["match_id", "player"], audit, f"aggregates_{kind}")
    joined = totals.merge(matches[["match_id", "p1", "p2"]], on="match_id", validate="many_to_one")
    valid = joined.player.eq(joined.p1) | joined.player.eq(joined.p2)
    for c in counts:
        joined[c], ok = _integer(joined[c])
        valid &= ok
    if overview:
        valid &= (joined.first_in + joined.second_in).eq(joined.serve_pts)
        valid &= joined.first_won.le(joined.first_in)
        valid &= (joined.second_won + joined.dfs).le(joined.second_in)
        valid &= joined.aces.le(joined.first_won + joined.second_won)
        valid &= joined.return_pts_won.le(joined.return_pts)
        valid &= joined.bp_saved.le(joined.bk_pts) & joined.bk_pts.le(joined.serve_pts)
    else:
        valid &= joined.pts_won.le(joined.pts) & joined.aces.le(joined.pts_won)
    bad = set(joined.loc[~valid, "match_id"])
    audit.reject("aggregates", f"{kind}_invalid_counts_or_player", joined[~valid])
    joined = joined[~joined.match_id.isin(bad)].copy()
    paired = joined.groupby("match_id").player.transform("size").eq(2)
    audit.reject("aggregates", f"{kind}_missing_player_pair", joined[~paired])
    joined = joined[paired].copy()
    joined[counts] = joined[counts].astype(int)
    return joined[["match_id", "player"] + counts]


def _clean_totals(root, matches, audit):
    ov = _aggregate_source(root, matches, audit, "Overview")
    sb = _aggregate_source(root, matches, audit, "ServeBasics")
    ov["serve_pts_won"] = ov.first_won + ov.second_won
    sb = sb.rename(columns={"pts": "serve_pts", "pts_won": "serve_pts_won"})
    overlap = ov.merge(sb, on=["match_id", "player"], suffixes=("_ov", "_sb"))
    conflict = pd.Series(False, index=overlap.index)
    for c in ["serve_pts", "serve_pts_won", "aces"]:
        conflict |= overlap[f"{c}_ov"].ne(overlap[f"{c}_sb"])
    bad = set(overlap.loc[conflict, "match_id"])
    audit.reject("aggregates", "overview_servebasics_disagree", overlap[conflict])
    ov = ov[~ov.match_id.isin(bad)].copy()
    sb = sb[~sb.match_id.isin(bad)].copy()
    ov["aggregate_source"] = np.where(ov.match_id.isin(sb.match_id), "Overview+ServeBasics", "Overview")
    extra = ["match_id", "player"] + [c for c in BASIC_COUNTS if c not in ["pts", "pts_won", "aces"]]
    ov = ov.merge(sb[extra], on=["match_id", "player"], how="left", validate="one_to_one")
    fallback = sb[~sb.match_id.isin(ov.match_id)].copy()
    fallback["aggregate_source"] = "ServeBasics"
    totals = pd.concat([ov, fallback], ignore_index=True)
    totals = totals.merge(matches[["match_id", "p1", "p2"]], on="match_id", validate="many_to_one")
    totals["opponent"] = np.where(totals.player.eq(totals.p1), totals.p2, totals.p1)
    other = totals[["match_id", "player", "serve_pts", "serve_pts_won"]].rename(
        columns={"player": "opponent", "serve_pts": "opponent_serve_pts", "serve_pts_won": "opponent_serve_won"})
    totals = totals.merge(other, on=["match_id", "opponent"], how="left", validate="one_to_one")
    expected_return_won = totals.opponent_serve_pts - totals.opponent_serve_won
    valid = totals.opponent_serve_pts.notna()
    valid &= totals.return_pts.isna() | totals.return_pts.eq(totals.opponent_serve_pts)
    valid &= totals.return_pts_won.isna() | totals.return_pts_won.eq(expected_return_won)
    bad |= set(totals.loc[~valid, "match_id"])
    audit.reject("aggregates", "serve_return_identity_mismatch", totals[~valid])
    totals = totals[~totals.match_id.isin(bad)].copy()
    totals["return_pts"] = totals.return_pts.fillna(totals.opponent_serve_pts)
    totals["return_pts_won"] = totals.return_pts_won.fillna(expected_return_won)
    totals = totals.drop(columns=["p1", "p2", "opponent_serve_pts", "opponent_serve_won"])
    for c in set(OVERVIEW_COUNTS + BASIC_COUNTS + ["serve_pts_won"]) & set(totals):
        totals[c] = totals[c].astype("Int64")
    return totals.sort_values(["match_id", "player"]).reset_index(drop=True)


def _provenance(root, audit):
    sources = []
    for name, info in sorted(audit.inputs.items()):
        path = root / name
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        sources.append({"file": name, **info, "bytes": path.stat().st_size, "sha256": h.hexdigest()})
    commit = None
    if (root / ".git").exists():
        try:
            commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                             text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    elif (root / "source_revision.json").exists():
        commit = json.loads((root / "source_revision.json").read_text()).get("commit")
    return {"repository": SOURCE_URL, "commit": commit, "files": sources}


def build_dataset(mcp_dir):
    root, audit = Path(mcp_dir), Audit()
    matches = clean_matches(root, audit=audit)
    points, states = clean_points(root, matches, audit)
    totals = _clean_totals(root, matches, audit)
    observed = serve_table(matches, points[points.point_kind.eq("charted")])
    check = observed.merge(totals[["match_id", "player", "serve_pts", "serve_pts_won"]],
                           left_on=["match_id", "server"], right_on=["match_id", "player"],
                           validate="one_to_one")
    mismatch = check.n.ne(check.serve_pts) | check.won.ne(check.serve_pts_won)
    mismatch_ids = set(check.loc[mismatch, "match_id"])
    audit.reject("reconciliation", "point_and_aggregate_totals_disagree", check[mismatch])
    # Do not arbitrarily trust either source if a COMPLETE path disagrees.
    conflicts = {mid for mid in mismatch_ids if states[mid][0] == "complete"}
    for mid in conflicts:
        states[mid] = ("invalid_totals_conflict", None)
    points = points[~points.match_id.isin(conflicts)].reset_index(drop=True)
    totals = totals[~totals.match_id.isin(conflicts)].reset_index(drop=True)
    observed = observed[~observed.match_id.isin(mismatch_ids)].copy()
    observed["source"] = "points"
    # Use ONE source per match; never add official totals to point-derived totals.
    fallback = totals[~totals.match_id.isin(observed.match_id)].copy()
    fallback = fallback.rename(columns={"player": "server", "opponent": "returner",
                                        "serve_pts": "n", "serve_pts_won": "won"})
    fallback = fallback.merge(matches[["match_id", "date", "surface", "indoor", "tour_level"]],
                              on="match_id", validate="many_to_one")
    fallback["source"] = "aggregates"
    serve = pd.concat([observed[SERVE_COLUMNS + ["source"]], fallback[SERVE_COLUMNS + ["source"]]],
                      ignore_index=True).sort_values(["date", "match_id", "server"]).reset_index(drop=True)
    serve[["n", "won"]] = serve[["n", "won"]].astype(int)
    matches["point_status"] = matches.match_id.map(lambda x: states.get(x, ("missing", None))[0])
    matches["p1_wins"] = pd.array([int(states[mid][1] == 1) if states.get(mid, ("",))[0] == "complete"
                                   else pd.NA for mid in matches.match_id], dtype="Int64")
    coarse_ids = set(points.loc[~points.point_kind.eq("charted"), "match_id"])
    matches["has_noncharted_points"] = matches.match_id.isin(coarse_ids)
    matches["evaluation_eligible"] = matches.p1_wins.notna() & ~matches.has_noncharted_points
    matches["has_aggregate_totals"] = matches.match_id.isin(totals.match_id)
    audit.reject("points", "no_point_records", matches[matches.point_status.eq("missing")])
    report = {
        "schema_version": SCHEMA_VERSION,
        "environment": {"python": sys.version.split()[0],
                        **{p: version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn"]}},
        "source": _provenance(root, audit),
        "counts": {"matches": len(matches), "points": len(points), "serve_rows": len(serve),
                   "aggregate_rows": len(totals), "evaluation_matches": int(matches.evaluation_eligible.sum()),
                   "evaluation_points": int(points.match_id.isin(matches.loc[matches.evaluation_eligible, "match_id"]).sum()),
                   "serve_matches_from_points": int(serve.loc[serve.source.eq("points"), "match_id"].nunique()),
                   "serve_matches_from_aggregates": int(serve.loc[serve.source.eq("aggregates"), "match_id"].nunique())},
        "point_status": {str(k): int(v) for k, v in matches.point_status.value_counts().items()},
        "date_range": {"start": str(matches.date.min().date()) if len(matches) else None,
                       "end": str(matches.date.max().date()) if len(matches) else None},
        "policy": {"unsupported_final_tb_codes": "excluded; only 0, 1, A supported",
                   "indoor": "Emma's tournament-name heuristic, not observed metadata",
                   "partial_matches": "no outcome labels; valid totals may train serve ratings",
                   "outcome_only_and_penalty_points": "retain for score replay; exclude from serve training and exclude their whole matches from in-play evaluation",
                   "duplicates": "identical modeled rows collapse; conflicting keys quarantine the match",
                   "missing_values": "never imputed as zero or as a winner",
                   "future_information": "match totals/outcomes are historical labels, never live features"},
    }
    result = CleanDataset(matches, points, serve, totals, audit.frame(), report)
    validate_dataset(result)
    return result


def validate_dataset(data):
    m, p, s, t = data.matches, data.points, data.serve, data.match_totals
    for name, df, keys in [("matches", m, ["match_id"]), ("points", p, ["match_id", "pt"]),
                           ("serve", s, ["match_id", "server"]), ("match_totals", t, ["match_id", "player"])]:
        if df.duplicated(keys).any():
            raise ValueError(f"Duplicate keys in {name}")
        if not df.match_id.isin(m.match_id).all():
            raise ValueError(f"Orphan match ids in {name}")
    if not (s.n.ge(0) & s.won.ge(0) & s.won.le(s.n)).all():
        raise ValueError("Invalid serve counts")
    if not p.state_ok.all() or p[STATE_COLUMNS[:6]].isna().any().any():
        raise ValueError("Invalid score states in canonical points")
    if not m.p1_wins.dropna().isin([0, 1]).all():
        raise ValueError("Invalid match outcomes")
    if not set(m.loc[m.p1_wins.notna(), "match_id"]).issubset(set(p.match_id)):
        raise ValueError("Outcome without validated point history")


def save_dataset(data, out_dir, *, overwrite=False):
    """Write CSVs + manifest; Lucy's adapter owns evaluation schema conversion."""
    from evaluation.schema import from_paris_tables
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"matches": data.matches, "points": data.points, "serve": data.serve,
              "match_totals": data.match_totals, "audit": data.audit,
              "evaluation_points": from_paris_tables(data.matches, data.points)}
    names = {k: f"{k}.csv.gz" if k in ("points", "evaluation_points") else f"{k}.csv" for k in tables}
    if not overwrite and any((out / n).exists() for n in [*names.values(), "quality_report.json"]):
        raise FileExistsError(f"Output exists in {out}; use --overwrite to rebuild it")
    manifest = out / "quality_report.json"
    manifest.unlink(missing_ok=True)  # invalidate old manifest before changing files
    for key, frame in tables.items():
        target = out / names[key]
        temp = target.with_name(target.name + ".tmp")
        compression = {"method": "gzip", "mtime": 0} if target.suffix == ".gz" else None
        frame.to_csv(temp, index=False, compression=compression)
        temp.replace(target)
    report = dict(data.report)
    report["outputs"] = {k: {"file": names[k], "rows": len(v)} for k, v in tables.items()}
    report["audit_summary"] = data.audit.groupby(["stage", "reason"], sort=True).agg(
        records=("match_id", "size"), affected_rows=("rows", "sum")).reset_index().to_dict("records")
    attribution = (
        "# Derived dataset attribution\n\n"
        "Source: Tennis Abstract Match Charting Project, Jeff Sackmann and contributors.\n"
        f"{SOURCE_URL}\n\nSource commit: {report['source'].get('commit') or 'see source file hashes'}.\n\n"
        "The source data and this derived dataset are licensed under Creative Commons\n"
        "Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0):\n"
        "https://creativecommons.org/licenses/by-nc-sa/4.0/\n\n"
        "Changes: normalized metadata, deduplicated modeled records, validated score\n"
        "progression, classified special point codes, reconciled charted serve counts\n"
        "with aggregate totals, and exported project-specific tables. The source does\n"
        "not endorse these changes. See quality_report.json, audit.csv and\n"
        "M1/DATA_PIPELINE_README.md for processing details.\n"
    )
    (out / "ATTRIBUTION.md").write_text(attribution, encoding="utf-8")
    manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def load_all(mcp_dir, *extra_dirs):
    """Accept either the raw clone or the processed directory, returning 3 tables.

    Extra directories (e.g. data/web2026 from fetch_tennisabstract.py) are appended;
    a match id already loaded from an earlier directory is kept from that one.
    """
    if extra_dirs:
        seen, parts = set(), ([], [], [])
        for d in (mcp_dir, *extra_dirs):
            m, p, s = load_all(d)
            ids = set(m.match_id) - seen
            seen |= ids
            for part, df in zip(parts, (m, p, s)):
                part.append(df[df.match_id.isin(ids)])
        m, p, s = (pd.concat(part, ignore_index=True) for part in parts)
        return (m.sort_values(["date", "match_id"]).reset_index(drop=True),
                p.sort_values(["match_id", "pt"]).reset_index(drop=True),
                s.sort_values(["date", "match_id", "server"]).reset_index(drop=True))
    root = Path(mcp_dir)
    manifest = root / "quality_report.json"
    if manifest.exists():
        report = json.loads(manifest.read_text(encoding="utf-8"))
        if report.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported processed schema version; rebuild the data")
        m = pd.read_csv(root / "matches.csv", parse_dates=["date"],
                        dtype={"p1_wins": "Int64", "final_tb": str})
        p = pd.read_csv(root / "points.csv.gz")
        s = pd.read_csv(root / "serve.csv", parse_dates=["date"])
        for df, cols in [(m, ["indoor", "tour_level", "evaluation_eligible", "has_aggregate_totals", "has_noncharted_points"]),
                         (p, ["p1_serving", "in_tiebreak", "p1_won", "state_ok"]),
                         (s, ["indoor", "tour_level"])]:
            for c in cols:
                values = df[c].astype(str).str.lower().map({"true": True, "false": False})
                if values.isna().any():
                    raise ValueError(f"Invalid boolean column {c}; rebuild processed data")
                df[c] = values.astype(bool)
        return m, p, s
    data = build_dataset(root)
    return data.matches, data.points, data.serve
