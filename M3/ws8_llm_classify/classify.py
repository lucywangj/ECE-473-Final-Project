"""LLM classification of news items and Bluesky posts with the OpenAI API (gpt-5.4-mini).

Every response is cached on disk (data/llm_cache/<task>/<model>_<effort>/<id>.json, git-ignored), so an
interrupted run resumes without paying twice. The key is read from OPENAI_API_KEY in the environment or the
repo's .env and is never printed or logged.

Leakage: gpt-5.4-mini's knowledge cutoff is 2025-08-31, so only items about matches after that date are used.

    python M3/ws8_llm_classify/validate.py       # agreement with the reference labels (small, < $0.25)
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/llm_cache"
MODEL = "gpt-5.4-mini"
MODEL_CUTOFF = "2025-08-31"
PRICE = {"gpt-5.4-mini": (0.75, 4.50)}  # USD per 1M input / output tokens, standard tier (checked 2026-12-08)

NEWS_SYSTEM = """You extract structured signals about ONE named tennis player from short news excerpts.
Use ONLY the provided text, never outside knowledge. Attribute a statement to this player only:
an opponent's or another player's injury does NOT count for this player.
Fields:
- injury (0-3): 0 = nothing; 1 = past or recovering injury, or a minor niggle; 2 = a current issue such as a
  medical timeout, pain or taping; 3 = recently withdrew or retired with injury.
- withdrawal (0/1): this player withdrew or is doubtful to play.
- fatigue (0/1): explicit fatigue, heavy recent workload, long previous match, or late finish for this player.
- form (-1/0/1): +1 needs explicit positive language (surging, a streak, a big upset, confidence);
  -1 explicit negative language (slump, struggling, poor form). A plain "won" or "lost" scores 0.
- coaching (0/1): coaching change or coaching news. travel (0/1): travel or jet-lag issues.
- conditions (0/1): weather, heat, altitude, court or ball conditions affecting this player.
- evidence_idx: index of the article that supports the strongest signal (0 if none)."""

NEWS_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "injury": {"type": "integer", "enum": [0, 1, 2, 3]},
        "withdrawal": {"type": "integer", "enum": [0, 1]},
        "fatigue": {"type": "integer", "enum": [0, 1]},
        "form": {"type": "integer", "enum": [-1, 0, 1]},
        "coaching": {"type": "integer", "enum": [0, 1]},
        "travel": {"type": "integer", "enum": [0, 1]},
        "conditions": {"type": "integer", "enum": [0, 1]},
        "evidence_idx": {"type": "integer"},
    },
    "required": ["injury", "withdrawal", "fatigue", "form", "coaching", "travel", "conditions", "evidence_idx"],
}

BSKY_SYSTEM = """You classify a social-media post (any language) for what it says about the fitness of ONE named
tennis player. Use only the post text. Choose exactly one label for the named player:
- current_problem: the named player currently has an injury, illness, cramping, pain, taping/strapping, a medical
  timeout, or an open fitness doubt - including if they won while playing through it.
- withdrawal: the named player withdrew, retired from a match, or is out of an event.
- recovered_or_fit: the named player is back from an injury, a scare was overcome or eased, or they are
  described as fit / showing no sign of a past injury.
- other_player: the injury, withdrawal or fitness content is about someone else (e.g. the opponent retired, a
  rival is injured), not the named player.
- none: no fitness information about the named player (false keyword hit, generic commentary, or only an old
  injury mentioned as history)."""

BSKY_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"label": {"type": "string",
                             "enum": ["current_problem", "withdrawal", "recovered_or_fit", "other_player", "none"]}},
    "required": ["label"],
}


def _key() -> str:
    k = os.environ.get("OPENAI_API_KEY")
    if not k and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text().splitlines():
            m = re.match(r"\s*(?:export\s+)?OPENAI_API_KEY\s*=\s*(.+?)\s*$", line)
            if m:
                k = m.group(1).strip().strip("'\"")
    if not k:
        sys.exit("OPENAI_API_KEY not found in the environment or .env")
    return k


_client = None


def client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(api_key=_key())
    return _client


def classify_one(task, item_id, system, user, schema, effort="none", model=MODEL, retries=5):
    path = CACHE / task / f"{model}_{effort}" / f"{item_id}.json"
    if path.exists():
        return json.loads(path.read_text())
    for attempt in range(retries):
        try:
            r = client().responses.create(
                model=model, reasoning={"effort": effort},
                input=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                text={"format": {"type": "json_schema", "name": task, "schema": schema, "strict": True}})
            out = {"id": item_id, "result": json.loads(r.output_text),
                   "input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out))
            return out
        except Exception as e:  # rate limits / transient errors: back off and retry
            msg = str(e)
            if "invalid" in msg.lower() and "api key" in msg.lower():
                sys.exit("OpenAI rejected the API key")
            if attempt == retries - 1:
                return {"id": item_id, "error": msg[:300]}
            time.sleep(2 ** attempt + 1)


def classify_many(task, items, system, schema, effort="none", workers=8):
    """items: list of (id, user_text). Returns list of cached/fresh results, in order."""
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda it: classify_one(task, it[0], system, it[1], schema, effort), items))
    tin = sum(r.get("input_tokens", 0) for r in res)
    tout = sum(r.get("output_tokens", 0) for r in res)
    pin, pout = PRICE[MODEL]
    err = sum("error" in r for r in res)
    print(f"{task} [{effort}]: {len(res)} items, {err} errors, {tin:,} in / {tout:,} out tokens "
          f"(incl. cached), ~${tin / 1e6 * pin + tout / 1e6 * pout:.3f} at list price")
    return res


# ---------------------------------------------------------------- v2: more fields, 8 items per request

V2_SYSTEM = """You label short tennis texts (news excerpts or social-media posts, any language). Each item names ONE
player; label only what the text says about THAT player, using only the text (no outside knowledge).
Another player's injury, mood or news does not count for the named player. If the player is only listed
(draw sheet, order of play, ranking table) with nothing said about them, every field is 0 / "none".
Fields (per item):
- fitness: current_problem (currently injured, ill, cramping, in pain, taped/strapped, medical timeout, or an
  open fitness doubt, even if they won while playing through it) | withdrawal (the NAMED player withdrew from,
  retired from, or is out of a singles match or event) | recovered_or_fit (back from injury, a scare overcome or eased, described as fit) | other_player
  (fitness content is about someone else - e.g. the named player advanced because the OPPONENT retired or
  withdrew: that is other_player, never withdrawal) | none. Old injuries mentioned only as history (no
  current issue) are recovered_or_fit if the player is now back playing, else none.
- form: +1 explicit positive language (surging, streak, fairytale run, big upset, perfect record);
  -1 explicit negative (slump, struggling, losing run); 0 otherwise. A plain win or loss is 0.
- fatigue: 1 explicit fatigue/exhaustion, very heavy recent workload or a very long previous match; else 0.
- is_new: 1 if the text reports something recent about this player (a result or development of the last few
  days, a new statement, new fitness/practice/schedule news); 0 if they are only listed or only history.
- practice: -1 skipped/limited/disrupted practice or preparation (late arrival, travel delay); +1 explicitly
  practised normally or well after a doubt; 0 otherwise.
- motivation: +1 extra stakes for this player (home event, defending a title or points, race for year-end
  Finals or a ranking milestone, farewell season/event); -1 signs of low priority (saving themselves for a
  bigger event, considering skipping, distracted); 0 otherwise.
- mental: -1 frustration, anger, distress, public controversy or conflict involving the player, low
  confidence; +1 explicit confidence or calm; 0 otherwise.
- schedule: 1 an unfavourable schedule for this player (late finish, rain delay, back-to-back days,
  very short turnaround); else 0.
- offcourt: 1 a personal or off-court event for this player (family, illness outside tennis, legal, visa,
  personal life); else 0.
- hype: 1 media or pundits tip or praise this player's prospects; else 0.
- conditions: 1 heat, weather, court speed or balls affecting or bothering this player; else 0.
- coaching: 1 coaching change or coaching news about this player; else 0."""

V2_FIELDS = {
    "fitness": {"type": "string", "enum": ["current_problem", "withdrawal", "recovered_or_fit", "other_player", "none"]},
    "form": {"type": "integer", "enum": [-1, 0, 1]},
    "fatigue": {"type": "integer", "enum": [0, 1]},
    "is_new": {"type": "integer", "enum": [0, 1]},
    "practice": {"type": "integer", "enum": [-1, 0, 1]},
    "motivation": {"type": "integer", "enum": [-1, 0, 1]},
    "mental": {"type": "integer", "enum": [-1, 0, 1]},
    "schedule": {"type": "integer", "enum": [0, 1]},
    "offcourt": {"type": "integer", "enum": [0, 1]},
    "hype": {"type": "integer", "enum": [0, 1]},
    "conditions": {"type": "integer", "enum": [0, 1]},
    "coaching": {"type": "integer", "enum": [0, 1]},
}
V2_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["items"],
    "properties": {"items": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["id", *V2_FIELDS],
        "properties": {"id": {"type": "string"}, **V2_FIELDS}}}},
}


def classify_packed(task, items, pack=8, effort="none", workers=6):
    """items: list of (id, player, text). Sends `pack` items per request; caches per request.
    Returns ({id: labels}, usage dict)."""
    groups = [items[i:i + pack] for i in range(0, len(items), pack)]

    def run(g):
        gid = "g_" + "_".join(i[0] for i in g)[:180]
        user = "\n\n".join(f"### id={i} | PLAYER: {p}\n{t}" for i, p, t in g)
        return g, classify_one(task, gid, V2_SYSTEM, user, V2_SCHEMA, effort)

    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(run, groups))
    # items the model dropped from a packed answer: ask again one at a time
    got = {x["id"] for _, r in out if "result" in r for x in r["result"]["items"]}
    missing = [i for g, _ in out for i in g if i[0] not in got]
    if missing:
        with ThreadPoolExecutor(workers) as ex:
            out += list(ex.map(run, [[m] for m in missing]))
    labels, tin, tout, err = {}, 0, 0, 0
    for g, r in out:
        if "result" not in r:
            err += 1
            continue
        tin += r["input_tokens"]
        tout += r["output_tokens"]
        want = {i[0] for i in g}
        for x in r["result"]["items"]:
            if x["id"] in want:
                labels[x["id"]] = {k: v for k, v in x.items() if k != "id"}
    pin, pout = PRICE[MODEL]
    usage = {"items": len(items), "labelled": len(labels), "request_errors": err, "input_tokens": tin,
             "output_tokens": tout, "usd": tin / 1e6 * pin + tout / 1e6 * pout}
    print(f"{task} [{effort}, pack {pack}]: {usage}")
    return labels, usage
