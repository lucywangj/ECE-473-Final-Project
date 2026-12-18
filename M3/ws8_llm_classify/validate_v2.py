"""Check the extended (v2) fields against hand labels on 50 post-cutoff items (25 news, 25 Bluesky),
8 items per request, and measure the real cost per item for re-quoting the full run.

    python M3/ws8_llm_classify/validate_v2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from classify import V2_FIELDS, classify_packed  # noqa: E402
from validate import kappa  # noqa: E402

F = list(V2_FIELDS)
TASK = sys.argv[1] if len(sys.argv) > 1 else "v2_validation"


def main():
    s = pd.read_csv(HERE / "v2_validation_sample.csv")
    items = [(r.uid, r.name, f"SOURCE: {r.source}\n{r.text}") for r in s.itertuples()]
    labels, usage = classify_packed(TASK, items)
    g = pd.DataFrame.from_dict(labels, orient="index")[F].add_suffix("_gpt")
    d = s.set_index("uid").join(g, how="inner")
    d.to_csv(HERE / f"results/{TASK}.csv")
    # earlier hand-labelled Bluesky posts (fitness label only): first 80 of the 120
    bb = pd.read_csv(HERE / "bsky_validation_sample.csv").head(80)
    bl, busage = classify_packed(TASK + "_bsky", [(r.pid, r.name, f"SOURCE: bluesky\n{r.text}") for r in bb.itertuples()])
    bb["fitness_gpt"] = bb.pid.map({k: v["fitness"] for k, v in bl.items()})
    bad_h, bad_b = bb.label_hand.isin(["current_problem", "withdrawal"]), bb.fitness_gpt.isin(["current_problem", "withdrawal"])
    bb.to_csv(HERE / f"results/{TASK}_bsky.csv", index=False)
    lines = [f"n = {len(d)} of {len(s)} labelled; usage {json.dumps(usage)}",
             f"per item: {usage['input_tokens'] / len(s):.0f} input, {usage['output_tokens'] / len(s):.0f} output tokens, "
             f"${usage['usd'] / len(s):.5f}", ""]
    nz = lambda x: int(((x.astype(str) != "0") & (x.astype(str) != "none")).sum())  # noqa: E731
    for f in F:
        a, b = d[f].astype(str), d[f + "_gpt"].astype(str)
        lines.append(f"{f:11s} agree {np.mean(a == b):.2f}  kappa {kappa(a, b):+.2f}  (nonzero: hand {nz(a)}, gpt {nz(b)})")
    bad, bad_g = d.fitness.isin(["current_problem", "withdrawal"]), d.fitness_gpt.isin(["current_problem", "withdrawal"])
    lines.append(f"bad news (current_problem|withdrawal): agree {np.mean(bad == bad_g):.2f} kappa {kappa(bad, bad_g):+.2f}")
    lines.append(f"\nearlier Bluesky sample (n={bb.fitness_gpt.notna().sum()} of 80): 5-class kappa "
                 f"{kappa(bb.label_hand, bb.fitness_gpt.astype(str)):+.2f}, bad-news agree {np.mean(bad_h == bad_b):.2f} "
                 f"kappa {kappa(bad_h, bad_b):+.2f}; withdrawal flagged gpt {int((bb.fitness_gpt == 'withdrawal').sum())}, "
                 f"hand {int((bb.label_hand == 'withdrawal').sum())}; usage {json.dumps(busage)}")
    lines.append(f"TOTAL re-check cost ${usage['usd'] + busage['usd']:.3f}")
    txt = "\n".join(lines)
    print(txt)
    (HERE / f"results/{TASK}_summary.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
