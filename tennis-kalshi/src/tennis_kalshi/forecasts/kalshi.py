"""The Kalshi forecast, and the moments we compare forecasts at.

Kalshi forecast: each match has two markets ("A wins", "B wins"). From the last
completed one-minute candle before time t,

    p_K = (mid_A + 1 - mid_B) / 2,

using one market alone when the other's book is empty or very wide. A missing
ask counts as 1.00 and a missing bid as 0.00 (a 99c bid with no ask is worth
about 99.5c); a book empty on both sides has no price.

Checkpoints
* pre-match: five minutes before the earlier of the scheduled start and the
  first sign of in-play trading (prices moving most minutes);
* set breaks: the first minute boundary 30-90 s after a set's own market closed
  (Kalshi closes a set market when the set ends; from May 2026 only). The set
  break lasts about 120 s, so the quote is taken inside it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WIDE = 0.10          # a market wider than this is not used if the other is tighter
STALE_S = 300        # a quote older than this is flagged


def _at(c: pd.DataFrame, t: float):
    i = np.searchsorted(c["ts"].to_numpy(), t, side="right") - 1
    return None if i < 0 else c.iloc[i]


def kalshi_prob(ca: pd.DataFrame, cb: pd.DataFrame, t: float) -> dict:
    """P(A wins) implied by both markets' quotes as of time t (unix seconds)."""
    out = {"p": np.nan, "spread": np.nan, "age_s": np.nan, "src": "none"}
    ra, rb = _at(ca, t), (_at(cb, t) if cb is not None else None)
    cands = []
    if ra is not None and not np.isnan(ra["mid"]):
        cands.append((ra["mid"], ra["spread"], t - ra["ts"], "A"))
    if rb is not None and not np.isnan(rb["mid"]):
        cands.append((1 - rb["mid"], rb["spread"], t - rb["ts"], "B"))
    if not cands:
        return out
    if len(cands) == 2 and max(cands[0][1], cands[1][1]) <= WIDE:
        p = (cands[0][0] + cands[1][0]) / 2
        out.update(p=p, spread=(cands[0][1] + cands[1][1]) / 2, age_s=max(cands[0][2], cands[1][2]), src="AB")
    else:
        best = min(cands, key=lambda x: x[1])
        out.update(p=best[0], spread=best[1], age_s=best[2], src=best[3])
    out["stale"] = out["age_s"] > STALE_S
    return out


def inplay_start(c: pd.DataFrame, sched_ts: float, lookback_min: int = 180, window: int = 10,
                 moves_needed: int = 5) -> float | None:
    """First minute (after sched - lookback) from which the mid moves in most of the next minutes."""
    if c.empty:
        return None
    lo = sched_ts - lookback_min * 60
    s = c[(c["ts"] >= lo)].set_index("ts")["mid"]
    if s.empty:
        return None
    grid = np.arange(int(s.index.min()), int(s.index.max()) + 60, 60)
    s = s.reindex(grid).ffill()
    moved = (s.diff().abs() >= 0.0099).astype(int).to_numpy()
    fwd = np.convolve(moved, np.ones(window, dtype=int), mode="full")[window - 1:]   # moves in [i, i+window)
    hit = np.nonzero(fwd >= moves_needed)[0]
    return float(grid[hit[0]]) if hit.size else None


def checkpoints(m: dict, ca: pd.DataFrame) -> list[dict]:
    """Pre-match and set-break checkpoints for one match record (see module docstring)."""
    out = []
    sched = m["sched_start"].timestamp() if pd.notna(m.get("sched_start")) else None
    if sched is None:
        return out
    start = inplay_start(ca, sched)
    first_close = m.get("set1_close")
    t_pre = min(sched, start if start is not None else sched) - 300
    if first_close is not None and pd.notna(first_close):
        t_pre = min(t_pre, first_close.timestamp() - 30 * 60)
    out.append({"kind": "pre", "set_no": 0, "t": t_pre, "detected_start": start})
    sets = m.get("set_scores") or []
    for k in (1, 2):
        close = m.get(f"set{k}_close")
        if close is None or pd.isna(close) or len(sets) <= k:     # no market, or it was the last set
            continue
        c = close.timestamp()
        ts = ca["ts"].to_numpy()
        ok = ts[(ts >= c + 30) & (ts <= c + 90)]
        out.append({"kind": "set_break", "set_no": k, "t": float(ok[0]) if ok.size else np.nan, "set_close": c,
                    "set_scores_before": sets[:k]})
    return out
