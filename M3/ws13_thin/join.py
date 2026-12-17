"""Join Polymarket singles moneylines to TennisMyLife Challenger matches (with features).

Output: M3/ws13_thin/cache/joined.pkl, one row per Challenger match that has a Polymarket market,
with the TML feature row, Polymarket metadata, and the orientation `yes_is_p1`
(Polymarket outcome 0 is TML p1). The outcome `y` is P(outcome 0 wins), from Polymarket's
settlement and checked against TML.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3/ws12_odds"))
from pm import _keys  # noqa: E402

CACHE = HERE / "cache"
LEVELS = ("C",)


def join(f: pd.DataFrame, pm: pd.DataFrame, lo_days=-2, hi_days=2) -> pd.DataFrame:
    f = f[(f.date >= "2025-05-25") & f.level.isin(LEVELS)].reset_index(drop=True)
    idx: dict = {}
    for i, (a, b) in enumerate(zip(f.p1, f.p2)):
        for ka in _keys(a):
            for kb in _keys(b):
                idx.setdefault(frozenset((ka, kb)), []).append((i, ka))
    gs = pd.to_datetime(pm.game_start, utc=True, format="ISO8601").dt.tz_localize(None)
    dates, starts = f.date.values, f.tourney_start.values
    rows = []
    for j, (a, b, t) in enumerate(zip(pm.player0, pm.player1, gs)):
        if pd.isna(t):
            continue
        day = np.datetime64(t.normalize())
        best = None
        for ka in _keys(a):
            for kb in _keys(b):
                for i, k1 in idx.get(frozenset((ka, kb)), []):
                    # inside the tournament week, nearest estimated match date
                    if not (starts[i] - np.timedelta64(3, "D") <= day <= starts[i] + np.timedelta64(12, "D")):
                        continue
                    gap = abs((dates[i] - day) / np.timedelta64(1, "D"))
                    if gap <= max(abs(lo_days), hi_days) + 5 and (best is None or gap < best[1]):
                        best = (i, gap, k1 == ka)
        if best:
            rows.append((j, best[0], best[2]))
    r = pd.DataFrame(rows, columns=["pj", "fi", "yes_is_p1"])
    # one Polymarket market per TML match (keep the most traded)
    r["vol"] = pm.volume.values[r.pj]
    r = r.sort_values("vol", ascending=False).drop_duplicates("fi")
    out = pd.concat([f.iloc[r.fi.values].reset_index(drop=True),
                     pm.iloc[r.pj.values].reset_index(drop=True).add_prefix("pm_")], axis=1)
    out["yes_is_p1"] = r.yes_is_p1.values
    out["gs"] = pd.to_datetime(out.pm_game_start, utc=True, format="ISO8601").dt.tz_localize(None)
    out["y_tml"] = np.where(out.yes_is_p1, out.y, 1 - out.y)  # outcome-0 player won, per TML
    out["y"] = out.pm_settle0
    return out


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    f = pd.read_pickle(ROOT / "M3/cache/features.pkl")
    pm = pd.read_csv(ROOT / "data/polymarket/markets.csv", dtype={"token0": str, "token1": str})
    j = join(f, pm)
    ok = j.y.isin([0, 1])
    print(f"Challenger matches since 2025-06: {((f.date >= '2025-06-01') & (f.level == 'C')).sum()}; "
          f"joined to Polymarket: {len(j)}; settled: {ok.sum()}; "
          f"winner agreement with TML: {(j.y[ok] == j.y_tml[ok]).mean():.4f}")
    j = j[ok & (j.y == j.y_tml)].reset_index(drop=True)
    print(j.pm_volume.describe().round(0).to_string())
    j.to_pickle(CACHE / "joined.pkl")
