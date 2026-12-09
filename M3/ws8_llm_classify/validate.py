"""Validate gpt-5.4-mini against reference labels before any full run.

* News: the 360 ws1 pilot items (rebuilt exactly as M3/ws1_news/make_llm_pilot.py builds them), against the
  pilot's Claude extractions (same rubric).
* Bluesky: 120 injury-keyword posts from after the model's cutoff, hand-labelled
  (bsky_validation_sample.csv, label_hand).
Each at reasoning effort "none" and "low". Writes results/validation_*.csv and prints agreement.

    python M3/ws8_llm_classify/validate.py
"""
from __future__ import annotations

import glob
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "M3/ws1_news"))
from classify import BSKY_SCHEMA, BSKY_SYSTEM, MODEL_CUTOFF, NEWS_SCHEMA, NEWS_SYSTEM, classify_many  # noqa: E402
from link_news import load_events, norm, sentences  # noqa: E402

RES = HERE / "results"
MAX_ART, MAX_CH = 2, 400


def news_items(events: pd.DataFrame, sn: pd.DataFrame):
    """Same construction as make_llm_pilot.py: per (event, side), the 2 latest strict pre-T articles,
    sentences naming the player, max 400 chars. Returns {item_id: text}."""
    sn = sn[sn.event_ticker.isin(events.event_ticker)].sort_values("published", ascending=False)
    out = {}
    for (e, side), g in sn.groupby(["event_ticker", "side"], sort=False):
        name = g.name.iloc[0]
        toks = norm(name).split()
        pat = re.compile(r"\b(" + re.escape(norm(name)) + "|" + re.escape(" ".join(toks[1:])) + r")\b")
        item = "I" + hashlib.sha1(f"{e}|{side}".encode()).hexdigest()[:8]
        arts = []
        for k, a in enumerate(g.drop_duplicates("link").head(MAX_ART).itertuples(index=False)):
            txt = " ".join(s for s in sentences(a.snippet) if pat.search(norm(s)))[:MAX_CH] or a.title
            arts.append(f"  [{k}] published {a.published:%Y-%m-%d %H:%M} UTC | {a.title}\n      {txt}")
        out[item] = f"PLAYER: {name}\n" + "\n".join(arts)
    return out


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    cats = np.union1d(a, b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def main():
    RES.mkdir(exist_ok=True)
    ev = load_events()
    sn = pd.read_pickle(ROOT / "data/news/snippets.pkl")
    sn = sn[sn.strict_ok]
    ref = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "M3/ws1_news/llm_extractions/*.csv"))])
    ref = ref.drop_duplicates("item").set_index("item")
    clean = ev[ev.clean & ev.event_ticker.isin(sn.event_ticker)]
    pick = clean.sort_values("vol_24h_pre", ascending=False).head(200)
    assert (pd.to_datetime(pick.settle) > pd.Timestamp(MODEL_CUTOFF, tz=pd.to_datetime(pick.settle).dt.tz)).all()
    items = {k: v for k, v in news_items(pick, sn).items() if k in ref.index}
    print(f"news: rebuilt {len(items)} of {len(ref)} pilot items")

    bs = pd.read_csv(HERE / "bsky_validation_sample.csv")
    assert (pd.to_datetime(bs.created) > pd.Timestamp(MODEL_CUTOFF)).all()
    b_items = [(r.pid, f"PLAYER: {r.name}\nPOST: {r.text}") for r in bs.itertuples()]

    lines = []
    for effort in (sys.argv[1:] or ["none"]):
        res = classify_many("news_validation", sorted(items.items()), NEWS_SYSTEM, NEWS_SCHEMA, effort)
        got = pd.DataFrame([{"item": r["id"], **r["result"]} for r in res if "result" in r]).set_index("item")
        j = got.join(ref, rsuffix="_ref", how="inner")
        j.to_csv(RES / f"validation_news_{effort}.csv")
        lines.append(f"\nNEWS vs Claude pilot labels, effort={effort} (n={len(j)})")
        for f in ["injury", "withdrawal", "fatigue", "form", "coaching", "travel", "conditions"]:
            lines.append(f"  {f:11s} agree {np.mean(j[f] == j[f + '_ref']):.2f}  kappa {kappa(j[f], j[f + '_ref']):+.2f}"
                         f"  (nonzero: gpt {int((j[f] != 0).sum())}, ref {int((j[f + '_ref'] != 0).sum())})")
        cur, cur_ref = j.injury >= 2, j.injury_ref >= 2
        lines.append(f"  current injury (>=2): agree {np.mean(cur == cur_ref):.2f} kappa {kappa(cur, cur_ref):+.2f}"
                     f" (gpt {int(cur.sum())}, ref {int(cur_ref.sum())})")

        rb = classify_many("bsky_validation", b_items, BSKY_SYSTEM, BSKY_SCHEMA, effort)
        lab = {r["id"]: r["result"]["label"] for r in rb if "result" in r}
        d = bs.assign(label_gpt=bs.pid.map(lab)).dropna(subset=["label_gpt"])
        d.to_csv(RES / f"validation_bsky_{effort}.csv", index=False)
        bad = d.label_hand.isin(["current_problem", "withdrawal"])
        bad_g = d.label_gpt.isin(["current_problem", "withdrawal"])
        lines.append(f"\nBLUESKY vs hand labels, effort={effort} (n={len(d)})")
        lines.append(f"  5-class: accuracy {np.mean(d.label_gpt == d.label_hand):.2f}  kappa {kappa(d.label_gpt, d.label_hand):+.2f}")
        lines.append(f"  bad news for player (current_problem|withdrawal): agree {np.mean(bad == bad_g):.2f}"
                     f"  kappa {kappa(bad, bad_g):+.2f}  (gpt {int(bad_g.sum())}, hand {int(bad.sum())})")
        lines.append("  confusion (rows hand, cols gpt):\n" +
                     pd.crosstab(d.label_hand, d.label_gpt).to_string().replace("\n", "\n    "))
    txt = "\n".join(lines)
    print(txt)
    (RES / "validation_summary.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
