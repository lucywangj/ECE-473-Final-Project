"""Match end time from a Polymarket 1-minute price history.

The end is the minute after the last price strictly inside (lo, hi): once the result is known the
price sits at the extremes. Returns None when the history never leaves the band (it was cut off
before the match finished).
"""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / "data/polymarket/history"
EXT = ROOT / "data/polymarket/history_ext"  # fetch_pm_ext.py: later minutes for cut-off histories


def load_history(token: str) -> pd.Series | None:
    h = []
    for d in (HIST, EXT):
        f = d / f"{token}.json"
        if f.exists():
            h += json.loads(f.read_text())
    if not h:
        return None
    s = pd.Series([x["p"] for x in h], index=pd.to_datetime([x["t"] for x in h], unit="s"))
    return s[~s.index.duplicated(keep="last")].sort_index()


def detect_end(s: pd.Series | None, lo=0.03, hi=0.97, min_tail=3):
    """Naive-UTC end time, or None if the path does not resolve within the history."""
    if s is None or len(s) < 5:
        return None
    inside = ((s > lo) & (s < hi)).to_numpy()
    if not inside.any():
        return None
    last = np.flatnonzero(inside)[-1]
    if len(s) - 1 - last < min_tail:  # still trading inside the band when the history stops
        return None
    return s.index[last] + pd.Timedelta(minutes=1)
