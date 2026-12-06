"""Deterministic keyword/regex extractor (the scalable, fully reproducible fallback).

Works only on the pre-T snippets from link_news.py (sentences that mention the player plus
the following sentence). It knows nothing about outcomes. Per event x side it records:

  n_art        number of pre-T articles mentioning the player (attention)
  injury       0-3: 0 none; 1 a body-part / pain / physio / illness word; 2 "injury"/"injured"/
               "illness"/"medical timeout"; 3 "withdrew"/"retired hurt"/"surgery"/"tear"
  withdrawal   1 if a recent withdrawal / retirement / walkover word appears
  fatigue      1 if fatigue / long-match / schedule / jet-lag words appear
  pos_form     count of confidence / form words;  neg_form: count of struggle / slump words
  coaching     1 if a coaching change is mentioned
  conditions   1 if heat / wind / rain / altitude are mentioned (not directional)

Output: M3/ws1_news/results/signals_regex.csv (one row per event; *_yes, *_no, and d_* = yes - no).
Run from the repo root:  .venv/bin/python M3/ws1_news/extract_regex.py
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "M3/ws1_news/results"

R = {
    "inj3": r"\b(withdr\w+|retired hurt|forced to retire|surgery|torn|tear in|ruptur\w+|fracture\w*)\b",
    "inj2": r"\b(injur\w*|illness|medical time ?out|sidelined)\b",
    "inj1": r"\b(hamstring|ankle|wrist|knee|shoulder|elbow|abdominal|groin|calf|thigh|blisters?|strain\w*|"
            r"sprain\w*|back (?:pain|problem|issue)s?|ill|sick\w*|virus|fever|flu|physio\w*|trainer|niggle\w*|"
            r"pain|cramp\w*|treatment|taped|strapping)\b",
    "withdrawal": r"\b(withdr\w+|pulled out|walkover|retired (?:from|during|in|hurt)|retirement|forced to retire)\b",
    "fatigue": r"\b(tired\w*|fatigue\w*|exhaust\w*|jet ?lag\w*|marathon|late[- ]night|late finish|"
               r"(?:three|four|3|4) hours|long match|back[- ]to[- ]back|tough schedule|scheduling|drained)\b",
    "pos_form": r"\b(confiden\w*|in form|great form|fine form|best tennis|feeling (?:good|great)|winning streak|"
                r"unbeaten|momentum|dominant|dominated|cruised|comfortable|impressive|career[- ]best|maiden title)\b",
    "neg_form": r"\b(struggl\w*|losing streak|slump|frustrat\w*|poor form|lost (?:his|their) (?:last|previous)|"
                r"early exit|winless|out of form|disappoint\w*)\b",
    "coaching": r"\b(new coach|split (?:with|from) (?:his )?coach|parted ways|coaching change|hired|appointed)\b",
    "conditions": r"\b(heat|humid\w*|wind\w*|rain\w*|altitude|scorching|temperatures?)\b",
}
RC = {k: re.compile(v, re.I) for k, v in R.items()}
SIG = ["n_art", "injury", "withdrawal", "fatigue", "pos_form", "neg_form", "coaching", "conditions"]


def extract(snippet: str) -> dict:
    s = snippet or ""
    inj = 3 if RC["inj3"].search(s) else 2 if RC["inj2"].search(s) else 1 if RC["inj1"].search(s) else 0
    return dict(injury=inj,
                withdrawal=int(bool(RC["withdrawal"].search(s))),
                fatigue=int(bool(RC["fatigue"].search(s))),
                pos_form=len(RC["pos_form"].findall(s)),
                neg_form=len(RC["neg_form"].findall(s)),
                coaching=int(bool(RC["coaching"].search(s))),
                conditions=int(bool(RC["conditions"].search(s))))


def main():
    sn = pd.read_pickle(ROOT / "data/news/snippets.pkl")
    sn = sn[sn.strict_ok].copy()
    x = pd.DataFrame([extract(s) for s in sn.snippet], index=sn.index)
    sn = pd.concat([sn, x], axis=1)
    agg = sn.groupby(["event_ticker", "side"]).agg(
        n_art=("art_id", "nunique"), injury=("injury", "max"), withdrawal=("withdrawal", "max"),
        fatigue=("fatigue", "max"), pos_form=("pos_form", "sum"), neg_form=("neg_form", "sum"),
        coaching=("coaching", "max"), conditions=("conditions", "max"),
        first_pub=("published", "min"), last_pub=("published", "max")).reset_index()
    agg["n_art"] = np.log1p(agg.n_art)
    agg["pos_form"], agg["neg_form"] = np.log1p(agg.pos_form), np.log1p(agg.neg_form)
    w = agg.pivot(index="event_ticker", columns="side")
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index()
    for s in SIG:
        for side in ("yes", "no"):
            c = f"{s}_{side}"
            if c not in w:
                w[c] = 0.0
            w[c] = w[c].astype(float).fillna(0.0)
        w[f"d_{s}"] = w[f"{s}_yes"] - w[f"{s}_no"]
    w.to_csv(OUT / "signals_regex.csv", index=False)
    print(len(w), "events with any pre-T news")
    print((w[[f"{s}_yes" for s in SIG]] > 0).mean().round(3))


if __name__ == "__main__":
    main()
