"""Full classification run (step 2) through the OpenAI Batch API (half price, results within 24 h).

Units (all after the model's 2025-08-31 knowledge cutoff):
  news     every (article, player) pair with a strict pre-T link (published <= T-60 min, modified <= T)
  bluesky  every (post, player) pair among the injury-keyword posts (ws4's regex)
Labels are per unit, so any horizon (T-24h, T) can be rebuilt later by filtering on publish time.

    python M3/ws8_llm_classify/batch_run.py prepare     # build requests + cost estimate (no spend)
    python M3/ws8_llm_classify/batch_run.py submit      # refuses if the estimate exceeds COST_CAP
    python M3/ws8_llm_classify/batch_run.py wait        # poll until done, then collect into the cache
    python M3/ws8_llm_classify/batch_run.py collect     # assemble labels (+ standard-API retries) -> units_labelled.pkl
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "M3/ws1_news"))
from classify import CACHE, MODEL, MODEL_CUTOFF, V2_SCHEMA, V2_SYSTEM, classify_packed, client  # noqa: E402
from link_news import norm, sentences  # noqa: E402

TASK, EFFORT, PACK = "full_v2", "none", 8
BATCH_PRICE = (0.375, 2.25)       # gpt-5.4-mini Batch API, USD per 1M input / output (checked 2026-12-08)
COST_CAP = 2.80                   # user cap is $3 for step 2; leave room for retries
OUT_TOKENS_PER_ITEM = 62          # measured in the re-check
SYSTEM_TOKENS = 900               # measured: re-check input minus item text, per request
DIR = CACHE / "batch" / TASK
INJ = re.compile(
    r"injur|lesi[oó]n|lesionad|infortun|blessure|bless[eé]|verletz|withdr[ae]w|pull(?:s|ed)? out|"
    r"forfait|forfeit|walkover|w/o\b|ritir|abandon|physio|medical time|\bmto\b|in pain|\bpain\b|"
    r"\bill\b|illness|sick|blister|wrist|ankle|knee|hamstring|abdominal|\bback (?:problem|issue|spasm)|"
    r"shoulder|strapp|taped|fitness (?:doubt|concern)|doubtful|cramp", re.I)


def uid(*parts):
    return "U" + hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:10]


def build_units() -> pd.DataFrame:
    sn = pd.read_pickle(ROOT / "data/news/snippets.pkl")
    sn = sn[sn.strict_ok & (sn.published >= pd.Timestamp(MODEL_CUTOFF, tz=sn.published.dt.tz))]

    def news_text(r):
        toks = norm(r.name).split()
        pat = re.compile(r"\b(" + re.escape(norm(r.name)) + "|" + re.escape(" ".join(toks[1:])) + r")\b")
        txt = " ".join(s for s in sentences(r.snippet) if pat.search(norm(s)))[:400] or r.title
        return f"SOURCE: news\n{r.title} | {txt}"

    u = sn.drop_duplicates(["link", "name"]).copy()
    news = pd.DataFrame({"uid": [uid(l, n) for l, n in zip(u.link, u.name)], "source": "news", "name": u.name,
                         "key": u.link, "published": u.published.dt.tz_localize(None) if u.published.dt.tz else u.published,
                         "text": [news_text(r) for r in u.itertuples()]})
    p = pd.read_pickle(ROOT / "data/bluesky/posts_strict.pkl")
    p = p[(p.created >= MODEL_CUTOFF) & p.text.str.contains(INJ)].drop_duplicates(["uri", "name"])
    bs = pd.DataFrame({"uid": [uid(a, n) for a, n in zip(p.uri, p.name)], "source": "bluesky", "name": p.name,
                       "key": p.uri, "published": p.ts, "text": "SOURCE: bluesky\n" + p.text})
    units = pd.concat([news, bs], ignore_index=True)
    assert units.uid.is_unique
    return units


def groups(units):
    out = []
    for src, g in units.groupby("source", sort=True):
        rows = list(g[["uid", "name", "text"]].itertuples(index=False, name=None))
        out += [rows[i:i + PACK] for i in range(0, len(rows), PACK)]
    return out


def gid(g):
    return "g_" + hashlib.sha1("_".join(i[0] for i in g).encode()).hexdigest()[:16]


def prepare():
    DIR.mkdir(parents=True, exist_ok=True)
    units = build_units()
    units.to_pickle(DIR / "units.pkl")
    gs = groups(units)
    est_in = est_out = 0
    with open(DIR / "requests.jsonl", "w") as f:
        for g in gs:
            user = "\n\n".join(f"### id={i} | PLAYER: {p}\n{t}" for i, p, t in g)
            body = {"model": MODEL, "reasoning": {"effort": EFFORT},
                    "input": [{"role": "system", "content": V2_SYSTEM}, {"role": "user", "content": user}],
                    "text": {"format": {"type": "json_schema", "name": TASK, "schema": V2_SCHEMA, "strict": True}}}
            f.write(json.dumps({"custom_id": gid(g), "method": "POST", "url": "/v1/responses", "body": body}) + "\n")
            est_in += SYSTEM_TOKENS + len(user) / 3.5
            est_out += OUT_TOKENS_PER_ITEM * len(g)
    usd = est_in / 1e6 * BATCH_PRICE[0] + est_out / 1e6 * BATCH_PRICE[1]
    est = {"units": len(units), "by_source": units.source.value_counts().to_dict(), "requests": len(gs),
           "est_input_tokens": int(est_in), "est_output_tokens": int(est_out), "est_usd_batch": round(usd, 3),
           "cap_usd": COST_CAP}
    (DIR / "estimate.json").write_text(json.dumps(est, indent=2))
    print(json.dumps(est, indent=2))
    return est


def submit():
    est = json.loads((DIR / "estimate.json").read_text())
    if est["est_usd_batch"] > COST_CAP:
        sys.exit(f"estimate ${est['est_usd_batch']} exceeds cap ${COST_CAP}: not submitting")
    if (DIR / "batch.json").exists():
        sys.exit("a batch was already submitted (batch.json exists): not submitting twice")
    c = client()
    fobj = c.files.create(file=open(DIR / "requests.jsonl", "rb"), purpose="batch")
    b = c.batches.create(input_file_id=fobj.id, endpoint="/v1/responses", completion_window="24h")
    (DIR / "batch.json").write_text(json.dumps({"batch_id": b.id, "input_file_id": fobj.id, "submitted": time.time()}))
    print(f"submitted batch {b.id} ({est['requests']} requests, est ${est['est_usd_batch']})")


def _text(body):
    for o in body.get("output", []):
        if o.get("type") == "message":
            for c in o.get("content", []):
                if c.get("type") == "output_text":
                    return c["text"]
    raise ValueError("no output_text")


def wait(poll=60):
    c = client()
    bid = json.loads((DIR / "batch.json").read_text())["batch_id"]
    while True:
        b = c.batches.retrieve(bid)
        rc = b.request_counts
        print(f"{time.strftime('%H:%M:%S')} status={b.status} done={rc.completed} failed={rc.failed} total={rc.total}",
              flush=True)
        if b.status in ("completed", "failed", "expired", "cancelled"):
            break
        time.sleep(poll)
    tin = tout = ok = bad = 0
    out_dir = CACHE / TASK / f"{MODEL}_{EFFORT}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fid in [b.output_file_id, b.error_file_id]:
        if not fid:
            continue
        for line in c.files.content(fid).text.splitlines():
            r = json.loads(line)
            resp = (r.get("response") or {})
            body = resp.get("body") or {}
            if resp.get("status_code") != 200:
                bad += 1
                continue
            u = body.get("usage", {})
            tin += u.get("input_tokens", 0)
            tout += u.get("output_tokens", 0)
            try:
                res = json.loads(_text(body))
            except Exception:
                bad += 1
                continue
            (out_dir / f"{r['custom_id']}.json").write_text(json.dumps(
                {"id": r["custom_id"], "result": res, "input_tokens": u.get("input_tokens", 0),
                 "output_tokens": u.get("output_tokens", 0), "batch": True}))
            ok += 1
    usd = tin / 1e6 * BATCH_PRICE[0] + tout / 1e6 * BATCH_PRICE[1]
    summ = {"status": b.status, "ok": ok, "failed": bad, "input_tokens": tin, "output_tokens": tout,
            "usd_batch": round(usd, 3)}
    (DIR / "batch_result.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


def collect():
    """Assemble labels. Groups that already came back from the batch are read from the cache (free); items
    missing from them are retried through the standard API, which the cap check below covers."""
    units = pd.read_pickle(DIR / "units.pkl")
    spent = json.loads((DIR / "batch_result.json").read_text())["usd_batch"]
    gs = groups(units)
    out_dir = CACHE / TASK / f"{MODEL}_{EFFORT}"
    labels, missing = {}, []
    for g in gs:
        f = out_dir / f"{gid(g)}.json"
        got = {}
        if f.exists():
            got = {x["id"]: {k: v for k, v in x.items() if k != "id"} for x in json.loads(f.read_text())["result"]["items"]}
        for i in g:
            (labels.__setitem__(i[0], got[i[0]]) if i[0] in got else missing.append(i))
    retry_usd = len(missing) * 0.0005  # standard price, one item per request, generous
    print(f"batch labelled {len(labels)} of {len(units)}; {len(missing)} missing (retry est ${retry_usd:.3f}, "
          f"batch spent ${spent})")
    if spent + retry_usd > 3.0:
        sys.exit("retries would take step 2 past $3: stopping to ask the user")
    if missing:
        more, usage = classify_packed(TASK + "_retry", missing, pack=1)
        labels.update(more)
    lab = pd.DataFrame.from_dict(labels, orient="index")
    lab.index.name = "uid"
    out = units.set_index("uid").join(lab, how="left")
    out.to_pickle(DIR / "units_labelled.pkl")
    print(f"wrote {DIR / 'units_labelled.pkl'}: {out.fitness.notna().sum()} of {len(out)} labelled")


if __name__ == "__main__":
    {"prepare": prepare, "submit": submit, "wait": wait, "collect": collect}[sys.argv[1]]()
