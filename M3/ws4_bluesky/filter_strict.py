"""Stricter relevance filter on the cached posts -> data/bluesky/posts_strict.pkl.

Keep a post only if it (a) is at least 40 characters, and (b) has tennis context: it names the
opponent (surname), the tournament (a distinctive word of its name), or a tennis word/hashtag.
"""
from pathlib import Path
import re
import sys
import unicodedata

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
norm = lambda s: unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
TENNIS = re.compile(r"tennis|\batp\b|#atp|grand slam|masters|open\b|wimbledon|roland|garros|"
                    r"\bset\b|tie-?break|\bbreak point|\bace\b|\bserve\b|\bqf\b|\bsf\b|\br16\b|\br32\b|"
                    r"quarter|semi|final|qualif|court|tenis|tennis", re.I)
STOP = {"open", "masters", "atp", "the", "de", "of", "and", "cup", "championships", "international"}

posts = pd.read_pickle(ROOT / "data/bluesky/posts.pkl")
ev = pd.read_pickle(ROOT / "M3/cache/preds.pkl").set_index("event_ticker")
opp = {}
for e, r in ev.iterrows():
    opp[(e, "yes")] = norm(r.opponent).split()[-1]
    opp[(e, "no")] = norm(r.player).split()[-1]
tw = {e: [w for w in re.findall(r"[a-z]{4,}", norm(t)) if w not in STOP] for e, t in ev.tourney.fillna("").items()}
txt = posts.text.map(norm)
has_opp = [o in t for o, t in zip((opp.get((e, s), "~") for e, s in zip(posts.event_ticker, posts.side)), txt)]
has_tour = [any(w in t for w in tw.get(e, [])) for e, t in zip(posts.event_ticker, txt)]
has_ten = posts.text.str.contains(TENNIS)
keep = (posts.text.str.len() >= 40) & (pd.Series(has_opp, index=posts.index) | pd.Series(has_tour, index=posts.index) | has_ten)
out = posts[keep]
out.to_pickle(ROOT / "data/bluesky/posts_strict.pkl")
print(f"kept {len(out)} of {len(posts)} posts ({keep.mean():.0%}); events with posts {out.event_ticker.nunique()}")
