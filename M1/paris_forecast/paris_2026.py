"""Paris 2026 public score-sequence ingestion; never infer a path from final scores.

TennisRace's cumulative point-difference series changes by exactly +/-1 after
each point. Those increments identify the recorded winners. Game boundaries,
servers, tiebreak records, official set scores and official point totals provide
independent checks. HTML is parsed as data only; no JavaScript is executed.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
import unicodedata
from urllib.request import Request, urlopen

import pandas as pd

from .data import serve_table
from .mcp_pipeline import POINT_COLUMNS, SCHEMA_VERSION
from .score_validation import STATE_COLUMNS, advance, replay

DRAW_URL = "https://www.rolexparismasters.com/en/draws/"
EVENT_URL = "https://www.tennisrace.ai/tournament/paris-atp-2026"
ROUND_MAP = {"Round of 56": "R64", "Round of 32": "R32", "Round of 16": "R16",
             "Quarterfinal": "QF", "Semifinal": "SF", "Final": "F"}
# Explicit, reviewed provider spelling difference, not fuzzy matching.
IDENTITY_ALIASES = {"danielmerida": "danielmeridaaguilar"}


def name_key(name):
    text = unicodedata.normalize("NFKD", name).casefold()
    key = "".join(c for c in text if c.isalnum() and not unicodedata.combining(c))
    return IDENTITY_ALIASES.get(key, key)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(url, destination):
    """One public GET, finite timeout, no credential or access-wall workarounds."""
    destination = Path(destination)
    req = Request(url, headers={"User-Agent": "ECE473-Academic-Data-Pipeline/1.0"})
    with urlopen(req, timeout=45) as response:
        body = response.read()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(body)
    return body.decode("utf-8")


def parse_official_draw(page):
    match = re.search(r'<script[^>]*id="__NUXT_DATA__"[^>]*>(.*?)</script>', page, re.S)
    if not match:
        raise ValueError("Official page has no Nuxt data; review provider schema")
    table = json.loads(match.group(1))

    def expand(index, depth=0):
        if depth > 40:
            raise ValueError("Unexpected cyclic/deep Nuxt data")
        if index < 0:
            return None
        value = table[index]
        if isinstance(value, dict):
            return {k: expand(v, depth + 1) for k, v in value.items()}
        if isinstance(value, list):
            if value and value[0] in ("ShallowReactive", "Reactive", "Ref"):
                return expand(value[1], depth + 1)
            return [expand(v, depth + 1) for v in value]
        return value

    candidates = [i for i, x in enumerate(table) if isinstance(x, dict) and x.get("roundsen", -1) >= 0]
    if len(candidates) != 1:
        raise ValueError("Official draw root is missing or ambiguous")
    rounds = expand(table[candidates[0]]["roundsen"])
    out = []
    for rnd in rounds:
        if rnd["type"] != "MS" or rnd["tournamentYear"] != 2026:
            raise ValueError("Official draw is not the 2026 men's singles event")
        for m in rnd["Matches"]:
            teams = sorted(m["TeamMatches"], key=lambda t: t["type"] != "TOP")
            if len(teams) != 2 or any(not t["Team"]["player"] for t in teams):
                continue  # byes are not matches
            players = []
            for team in teams:
                player = team["Team"]["player"]
                players.append({
                    "name": player["firstName"] + " " + player["lastName"],
                    "atp_id": player["playerId"], "winner": team["isWinner"],
                    "end_by": team["endBy"],
                    "sets": [{"set": x["setNumber"], "games": x["score"],
                              "tiebreak": x["tieBreak"]} for x in team["SetResults"]],
                    "statistics": team["MatchStat"],
                })
            out.append({"match_id": "2026-paris-" + m["matchId"],
                        "official_match_id": m["matchId"], "round": ROUND_MAP[rnd["name"]],
                        "scheduled_start": m["startingTime"], "players": players})
    if len(out) != 55 or len({m["match_id"] for m in out}) != 55:
        raise ValueError(f"Expected 55 main-draw slots, got {len(out)}; review draw coverage")
    return out


def match_links(page):
    return sorted(set(html.unescape(s) for s in
                      re.findall(r'href="(/match/\d+-[^"?]+-paris-atp-2026)"', page)))


def link_pair(link):
    match = re.fullmatch(r"/match/\d+-(.+)-vs-(.+)-paris-atp-2026", link)
    if not match:
        raise ValueError("Unexpected match URL")
    return frozenset(name_key(s) for s in match.groups())


def parse_point_page(page):
    metadata = [json.loads(s) for s in re.findall(
        r'<script[^>]*type="application/ld\+json"[^>]*>(.*?)</script>', page, re.S)]
    events = [x for x in metadata if isinstance(x, dict) and x.get("@type") == "SportsEvent"]
    if len(events) != 1:
        raise ValueError("Missing/ambiguous SportsEvent metadata")
    payload = []
    for raw in re.findall(r"self\.__next_f\.push\((.*?)\)</script>", page, re.S):
        value = json.loads(raw)
        if len(value) > 1 and isinstance(value[1], str):
            payload.append(value[1])
    matches = []

    def visit(value):
        if isinstance(value, dict):
            data = value.get("data")
            if isinstance(data, dict) and {"line", "games", "total"}.issubset(data):
                matches.append(value)
            for v in value.values():
                visit(v)
        elif isinstance(value, list):
            for v in value:
                visit(v)

    for line in "".join(payload).splitlines():
        body = line.partition(":")[2]
        try:
            value = json.loads(body)
        except json.JSONDecodeError:
            continue  # Next module references, not JSON score data
        visit(value)
    if len(matches) != 1:
        raise ValueError("Missing/ambiguous complete point-difference series")
    return {"event": events[0], "momentum": matches[0]["data"],
            "sets": matches[0]["sets"]}


def collect(raw_dir, cache_dir):
    """Download and retain only numeric/source metadata snapshots in the repo."""
    raw_dir, cache_dir = Path(raw_dir), Path(cache_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    draw_path, index_path = cache_dir / "official.html", cache_dir / "index.html"
    draw_html = download(DRAW_URL, draw_path)
    index_html = download(EVENT_URL, index_path)
    draw = parse_official_draw(draw_html)
    stamp = datetime.now(timezone.utc).isoformat()
    provenance = {"retrieved_at_utc": stamp, "official_url": DRAW_URL,
                  "official_html_sha256": sha256(draw_path), "index_url": EVENT_URL,
                  "index_html_sha256": sha256(index_path)}
    (raw_dir / "official_draw.json").write_text(json.dumps(
        {"source": provenance, "matches": draw}, indent=2) + "\n", encoding="utf-8")
    links = match_links(index_html)
    manifest = []
    for i, official in enumerate(draw, 1):
        pair = frozenset(name_key(p["name"]) for p in official["players"])
        candidates = [s for s in links if link_pair(s) == pair]
        row = {"match_id": official["match_id"], "round": official["round"],
               "status": "missing", "detail": "", "source_url": ""}
        if any(p["end_by"] == "withdrawal" for p in official["players"]):
            row.update(status="walkover", detail="No played point sequence")
        elif len(candidates) != 1:
            row["detail"] = f"Expected one provider link; found {len(candidates)}"
        else:
            url = "https://www.tennisrace.ai" + candidates[0]
            row["source_url"] = url
            try:
                cached = cache_dir / (official["match_id"] + ".html")
                page = download(url, cached)
                snapshot = parse_point_page(page)
                snapshot["source"] = {"url": url, "collection_started_at_utc": stamp,
                                      "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                                      "html_sha256": sha256(cached)}
                path = raw_dir / (official["match_id"] + ".json")
                path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
                row.update(status="downloaded", snapshot_sha256=sha256(path),
                           snapshot=path.name)
            except Exception as exc:
                row.update(status="fetch_or_schema_error", detail=str(exc))
        manifest.append(row)
        print(f"{i}/55 {row['match_id']}: {row['status']}", flush=True)
    (raw_dir / "collection_manifest.json").write_text(json.dumps(
        {"source": provenance, "matches": manifest}, indent=2) + "\n", encoding="utf-8")
    return manifest


def integer(value, field):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return value


def decode_match(official, snapshot, canonical_names):
    """Reject any missing, inconsistent or nonterminal path. Orient by first server."""
    competitors = snapshot["event"]["competitor"]
    if len(competitors) != 2:
        raise ValueError("Not a singles match")
    names = [p["name"] for p in competitors]
    key_to_official = {name_key(p["name"]): p for p in official["players"]}
    if {name_key(n) for n in names} != set(key_to_official):
        raise ValueError("Provider/official player identity mismatch")
    official_by_source = [key_to_official[name_key(n)] for n in names]
    date = pd.Timestamp(official["scheduled_start"]).tz_convert("Europe/Paris").normalize().tz_localize(None)
    if pd.Timestamp(snapshot["event"]["startDate"]).normalize() != date:
        raise ValueError("Provider/official match date mismatch")
    if not pd.Timestamp("2026-11-02") <= date <= pd.Timestamp("2026-11-08"):
        raise ValueError("Match outside the 2026 main draw")
    data = snapshot["momentum"]
    n = integer(data["total"], "total")
    line, games = data["line"], data["games"]
    if n < 1 or len(line) != n + 1 or not games:
        raise ValueError("Incomplete point series")
    if [x["at"] for x in line] != list(range(n + 1)) or line[0]["lead"] != 0:
        raise ValueError("Point series has a gap, duplicate or missing start")
    deltas = [integer(b["lead"], "lead") - integer(a["lead"], "lead")
              for a, b in zip(line, line[1:])]
    if any(d not in (-1, 1) for d in deltas):
        raise ValueError("A point increment is not +1/-1; cannot identify its winner")
    first = integer(games[0]["server"], "first server")
    if first not in (1, 2):
        raise ValueError("Unknown first server")
    swap = first == 2
    ordered = [1, 0] if swap else [0, 1]
    canon = [canonical_names.get(name_key(names[i]), official_by_source[i]["name"]) for i in ordered]
    if canon[0] == canon[1]:
        raise ValueError("Player alias collision")
    state, terminal, cursor, rows, set_scores = (0, 0, 0, 0, 0, 0, True, False), None, 0, [], []
    for game in games:
        start, end = integer(game["from"], "from"), integer(game["to"], "to")
        if start != cursor or not start < end <= n:
            raise ValueError("Missing/overlapping game boundaries")
        source_server, source_winner = game["server"], game["winner"]
        if source_server not in (1, 2) or source_winner not in (1, 2):
            raise ValueError("Invalid game server/winner")
        server1 = (source_server == 1) != swap
        winner1 = (source_winner == 1) != swap
        if (state[0] + state[1] + 1 != game["set"] or
                state[2] + state[3] + 1 != game["game"] or
                state[6] != server1 or state[7] != bool(game.get("tiebreak", False))):
            raise ValueError("Game number/server/tiebreak inconsistent with replay")
        pre_game = state
        for idx in range(start, end):
            if terminal is not None:
                raise ValueError("Points after match end")
            source_point = line[idx + 1]
            if (source_point["set"], source_point["game"]) != (game["set"], game["game"]):
                raise ValueError("Point assigned to the wrong game")
            p1_won = (deltas[idx] == 1) != swap
            before = state
            rows.append({"match_id": official["match_id"], "pt": idx + 1,
                         **dict(zip(STATE_COLUMNS, before)), "p1_won": p1_won,
                         "state_ok": True, "point_kind": "recorded",
                         "source_file": official["match_id"] + ".json", "source_row": idx + 1})
            state, terminal = advance(before, p1_won, 3, "tb7")
            game_finished = state[:4] != before[:4]
            if game_finished != (idx == end - 1):
                raise ValueError(f"Game ending contradicts recorded point winners at source point {idx + 1}, set {game['set']}, game {game['game']}")
            if idx == end - 1 and p1_won != winner1:
                raise ValueError("Game winner contradicts replay")
        final_game = [pre_game[2] + int(winner1), pre_game[3] + int(not winner1)]
        expected_source = final_game[::-1] if swap else final_game
        if expected_source != [game["p1"], game["p2"]]:
            raise ValueError("Recorded game score contradicts replay")
        if state[:2] != pre_game[:2]:
            set_scores.append(expected_source)
        cursor = end
    if cursor != n or terminal is None:
        raise ValueError("Point path does not reach a completed match")
    official_sets = [[a["games"], b["games"]] for a, b in zip(
        sorted(official_by_source[0]["sets"], key=lambda x: x["set"]),
        sorted(official_by_source[1]["sets"], key=lambda x: x["set"]))]
    source_sets = [[s["p1"], s["p2"]] for s in snapshot["sets"]]
    if set_scores != official_sets or set_scores != source_sets:
        raise ValueError("Replay set scores disagree with official/provider final scores")
    for set_no, s in enumerate(snapshot["sets"], 1):
        tb = s.get("tiebreak")
        if tb is not None:
            tb_rows = [r for r in rows if r["in_tiebreak"] and r["sets1"] + r["sets2"] + 1 == set_no]
            pairs = [[(1 if r["p1_serving"] else 2), (1 if r["p1_won"] else 2)] for r in tb_rows]
            if swap:
                pairs = [[3 - a, 3 - b] for a, b in pairs]
            if pairs != tb:
                raise ValueError("Explicit tiebreak serve/winner sequence disagrees")
    official_winner = ordered[terminal - 1]
    if not official_by_source[official_winner]["winner"]:
        raise ValueError("Official winner contradicts replay")
    points = pd.DataFrame(rows, columns=POINT_COLUMNS)
    # Reconcile all available official point-level totals, not just final scores.
    for pos, source_idx in enumerate(ordered):
        stats = official_by_source[source_idx]["statistics"] or {}
        serving = points.p1_serving if pos == 0 else ~points.p1_serving
        won = points.p1_won if pos == 0 else ~points.p1_won
        actual = {"servicePointsWonTotal": int(serving.sum()),
                  "servicePointsWon": int((serving & won).sum()),
                  "pointsWonTotal": n, "pointsWon": int(won.sum())}
        for field, value in actual.items():
            if stats.get(field) is not None and stats[field] != value:
                raise ValueError(f"Official {field} mismatch for {canon[pos]}: {stats[field]} vs {value}")
    status, replay_winner, reason, _ = replay(points, 3, "tb7")
    if status != "complete" or replay_winner != terminal:
        raise ValueError("Canonical replay failed: " + reason)
    metadata = {"match_id": official["match_id"], "date": date, "tournament": "Paris Masters",
                "round": official["round"], "surface": "Hard", "indoor": True, "best_of": 3,
                "final_set_rule": "tb7", "final_tb": "1", "p1": canon[0], "p2": canon[1],
                "tour_level": True, "indoor_source": "official_2026_event",
                "point_status": "complete", "p1_wins": int(terminal == 1),
                "has_noncharted_points": False, "evaluation_eligible": True,
                "has_aggregate_totals": True, "source": "tennisrace_score_sequence",
                "source_url": snapshot["source"]["url"], "orientation": "first_server",
                "source_player1": names[0], "source_player2": names[1],
                "source_orientation_swapped": swap, "scheduled_start": official["scheduled_start"],
                "point_timestamps_available": False}
    return metadata, points


def build(raw_dir, out_dir, historical_matches):
    from evaluation.schema import from_paris_tables
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    official = json.loads((raw_dir / "official_draw.json").read_text(encoding="utf-8"))
    collection = json.loads((raw_dir / "collection_manifest.json").read_text(encoding="utf-8"))
    collected = {m["match_id"]: m for m in collection["matches"]}
    canonical = {}
    for name in sorted(set(historical_matches.p1) | set(historical_matches.p2)):
        key = name_key(name)
        if key in canonical and canonical[key] != name:
            raise ValueError(f"Ambiguous historical identity: {canonical[key]} / {name}")
        canonical[key] = name
    matches, paths, audit, aliases = [], [], [], []
    for m in official["matches"]:
        for player in m["players"]:
            aliases.append({"atp_id": player["atp_id"], "official_name": player["name"],
                            "canonical_name": canonical.get(name_key(player["name"]), player["name"]),
                            "in_historical_data": name_key(player["name"]) in canonical})
        c = collected[m["match_id"]]
        row = {"match_id": m["match_id"], "round": m["round"],
               "player_top": m["players"][0]["name"], "player_bottom": m["players"][1]["name"],
               "source_url": c["source_url"], "eligible": False, "n_points": 0}
        endings = [p["end_by"] for p in m["players"]]
        if "withdrawal" in endings:
            row.update(status="excluded_walkover", reason="No played points")
        elif "retirement" in endings:
            row.update(status="excluded_retirement", reason="Settlement needs a separate retirement policy")
        elif c["status"] != "downloaded":
            row.update(status="unavailable", reason=c["detail"])
        else:
            try:
                path = raw_dir / c["snapshot"]
                if sha256(path) != c["snapshot_sha256"]:
                    raise ValueError("Raw snapshot hash does not match collection manifest")
                meta, points = decode_match(m, json.loads(path.read_text(encoding="utf-8")), canonical)
                matches.append(meta)
                paths.append(points)
                row.update(status="validated", reason="", eligible=True, n_points=len(points))
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                row.update(status="quarantined", reason=str(exc))
        audit.append(row)
    if not matches:
        raise ValueError("No valid Paris paths; inspect downloaded snapshots")
    m = pd.DataFrame(matches).sort_values(["date", "match_id"]).reset_index(drop=True)
    p = pd.concat(paths, ignore_index=True).sort_values(["match_id", "pt"])
    s = serve_table(m, p).assign(source="recorded_point_path")
    coverage = pd.DataFrame(audit)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "quality_report.json").unlink(missing_ok=True)
    tables = {"matches.csv": m, "points.csv.gz": p, "serve.csv": s,
              "evaluation_points.csv.gz": from_paris_tables(m, p), "coverage.csv": coverage,
              "player_aliases.csv": pd.DataFrame(aliases).drop_duplicates("atp_id")}
    for name, df in tables.items():
        df.to_csv(out_dir / name, index=False,
                  compression={"method": "gzip", "mtime": 0} if name.endswith(".gz") else None)
    report = {"schema_version": SCHEMA_VERSION, "event": "2026 Rolex Paris Masters men's singles",
              "source": official["source"], "expected_main_draw_slots": 55,
              "validated_matches": len(m), "validated_points": len(p),
              "statuses": coverage.status.value_counts().to_dict(),
              "point_time_basis": "ordinal only; no observed point timestamps",
              "orientation": "player1 is the first server, never the known match winner",
              "validation": ["contiguous +/-1 point increments", "all game boundaries and servers",
                             "tiebreak service order", "official final sets and winner",
                             "official available serve/point totals", "canonical score replay"],
              "raw_hashes": {x.name: sha256(x) for x in sorted(raw_dir.glob("*.json"))},
              "output_hashes": {name: sha256(out_dir / name) for name in tables}}
    (out_dir / "quality_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
