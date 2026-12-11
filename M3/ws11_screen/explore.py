"""WS11 exploratory (not pre-registered): is test 8b ("acclimatised at altitude") really an altitude effect,
or a general "already played a match at this event" effect? -> results/explore_log.txt

    python M3/ws11_screen/explore.py      # after analyze.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import importlib.util

_spec = importlib.util.spec_from_file_location("ws11_analyze", Path(__file__).resolve().parent / "analyze.py")
A = importlib.util.module_from_spec(_spec)  # by path: other workstreams also have an analyze.py
_spec.loader.exec_module(A)

HERE = Path(__file__).resolve().parent


def main():
    d = pd.read_pickle(HERE / "cache/sample.pkl")
    d = d[d.date.dt.year >= 2003].reset_index(drop=True)
    d["lp"] = A.logit(d.p.to_numpy())
    seen = pd.concat([d[["edition", "id1", "date"]].set_axis(["edition", "id", "date"], axis=1),
                      d[["edition", "id2", "date"]].set_axis(["edition", "id", "date"], axis=1)])
    seen = seen.groupby(["edition", "id"]).date.min()
    for s in "12":
        first = pd.Series(list(zip(d.edition, d[f"id{s}"]))).map(seen).to_numpy()
        d[f"played{s}"] = ((d.date.to_numpy() > first) | (d[f"entry{s}"] == "Q")).astype(float)
    out = []
    for lab, m in [("altitude venues (= test 8b)", d.alt_venue == 1), ("venues < 1000 m", d.alt_venue == 0)]:
        out.append(dict(sample=lab, **A.test_one(d[m], "oriented", "played")))
    s = d[d.alt_venue == 0]
    c = A.fit(np.column_stack([s.lp, s.played1 - s.played2, s.q1 - s.q2]), s.y.to_numpy())
    a, b = s[(s.played1 == 1) & (s.played2 == 0)], s[(s.played2 == 1) & (s.played1 == 0)]
    p, y = np.r_[a.p, 1 - b.p], np.r_[a.y, 1 - b.y]
    with open(HERE / "results/explore_log.txt", "w", encoding="utf-8") as f:
        for line in [pd.DataFrame(out).round(4).to_string(index=False),
                     f"venues < 1000 m, both terms: c_played = {c[1]:.4f}, c_qualifier = {c[2]:.4f}",
                     f"venues < 1000 m, player who already played vs one who hadn't: n = {len(p)}, "
                     f"mean price {p.mean():.3f}, win rate {y.mean():.3f}"]:
            print(line)
            print(line, file=f)


if __name__ == "__main__":
    main()
