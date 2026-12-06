"""Build the blinded input for the LLM-extraction pilot.

Sample design: events settled 2026-07-01 onward (after the extractor's knowledge cutoff),
valid pre-match book, at least one side with pre-T news; the 200 most liquid by volume in
the 24 h before T. For each side: the 2 most recent pre-T articles (strict: published <= T-60min
and modified <= T), and from each only the sentences that name the player (max 400 chars).

The extractor sees ONLY: an opaque item id, the player's name, article index + publish time,
and the text. No opponent, no market price, no outcome. The key (item id -> event, side,
URL, timestamp) is written separately.

Outputs: data/news/llm_pilot/batch_XX.txt  (blinded input, 60 items per batch)
         data/news/llm_pilot/key.csv        (item, art_idx -> event_ticker, side, link, published)
Run from the repo root:  .venv/bin/python M3/ws1_news/make_llm_pilot.py
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M3/ws1_news"))
from link_news import load_events, norm, sentences  # noqa: E402

PILOT = ROOT / "data/news/llm_pilot"
N_EVENTS, PER_BATCH, MAX_ART, MAX_CH = 200, 60, 2, 400


def main():
    PILOT.mkdir(parents=True, exist_ok=True)
    ev = load_events()
    sn = pd.read_pickle(ROOT / "data/news/snippets.pkl")
    sn = sn[sn.strict_ok]
    clean = ev[ev.clean & ev.event_ticker.isin(sn.event_ticker)]
    pick = clean.sort_values("vol_24h_pre", ascending=False).head(N_EVENTS)
    sn = sn[sn.event_ticker.isin(pick.event_ticker)].sort_values("published", ascending=False)
    items, key = [], []
    for (e, side), g in sn.groupby(["event_ticker", "side"], sort=False):
        name = g.name.iloc[0]
        toks = norm(name).split()
        pat = re.compile(r"\b(" + re.escape(norm(name)) + "|" + re.escape(" ".join(toks[1:])) + r")\b")
        item = "I" + hashlib.sha1(f"{e}|{side}".encode()).hexdigest()[:8]
        arts = []
        for k, a in enumerate(g.drop_duplicates("link").head(MAX_ART).itertuples(index=False)):
            txt = " ".join(s for s in sentences(a.snippet) if pat.search(norm(s)))[:MAX_CH]
            if not txt:
                txt = a.title
            arts.append(f"  [{k}] published {a.published:%Y-%m-%d %H:%M} UTC | {a.title}\n      {txt}")
            key.append(dict(item=item, art_idx=k, event_ticker=e, side=side, player=name,
                            link=a.link, published=a.published))
        items.append((item, name, "\n".join(arts)))
    items.sort()  # opaque order (hash), unrelated to time or outcome
    done = set()
    for f in PILOT.glob("extract_*.csv"):
        done |= set(pd.read_csv(f).item)
    todo = [it for it in items if it[0] not in done]
    print(len(items) - len(todo), "items already extracted (kept)")
    for f in PILOT.glob("batch_*.txt"):
        f.unlink()
    items = todo
    for b in range(0, len(items), PER_BATCH):
        with open(PILOT / f"batch_{b // PER_BATCH:02d}.txt", "w") as f:
            for item, name, body in items[b:b + PER_BATCH]:
                f.write(f"### {item} | PLAYER: {name}\n{body}\n\n")
    pd.DataFrame(key).to_csv(PILOT / "key.csv", index=False)
    print(len(pick), "events,", len(items), "player-items,", (len(items) - 1) // PER_BATCH + 1, "batches")


if __name__ == "__main__":
    main()
