"""Join Polymarket moneyline markets to the Kalshi-matched ATP events and load price paths."""
from __future__ import annotations

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M1"))
sys.path.insert(0, str(HERE))
from paris_forecast.tml import name_key  # noqa: E402
from odds import _full_keys  # noqa: E402

PM = ROOT / "data/polymarket"
VALID = "bid >= 0.01 and ask <= 0.99 and spread > 0 and spread <= 0.10 and quote_age_min <= 120"  # = M3 set


def _keys(full: str) -> set:
    """Full-name key plus (last surname token, first initial) as a fallback key."""
    k = name_key(full)
    t = k.split()
    # older Polymarket markets give surnames only ("de Minaur"), so also key on the last token
    return {k, f"s|{t[-1]}"} | ({f"{t[-1]}|{t[0][0]}"} if len(t) >= 2 else set())


def join(mm: pd.DataFrame, pm: pd.DataFrame, lo_days=-2, hi_days=1) -> pd.DataFrame:
    """One Polymarket market per Kalshi event: same two players, scheduled start within
    [settle + lo_days, settle + hi_days]. Adds pm_yes_is_0 (Kalshi YES player = outcome 0)."""
    pm = pm.copy()
    pm["gs"] = pd.to_datetime(pm.game_start, utc=True, format="ISO8601").dt.tz_localize(None)
    idx: dict = {}
    for i, (a, b) in enumerate(zip(pm.player0, pm.player1)):
        for ka in _keys(a):
            for kb in _keys(b):
                idx.setdefault(frozenset((ka, kb)), []).append((i, ka))
    out = []
    for r in mm.itertuples():
        ya, yb = _keys(r.player), _keys(r.opponent)
        best = None
        for ka in ya:
            for kb in yb:
                for i, k0 in idx.get(frozenset((ka, kb)), []):
                    gap = (pm.gs.iat[i] - r.settle).total_seconds() / 86400
                    if lo_days <= gap <= hi_days and (best is None or abs(gap) < best[1]):
                        best = (i, abs(gap), k0 == ka)
        if best:
            out.append((r.Index, best[0], best[2]))
    j = pd.DataFrame(out, columns=["mi", "pi", "pm_yes_is_0"]).drop_duplicates("pi")
    res = pd.concat([mm.loc[j.mi].reset_index(drop=True),
                     pm.iloc[j.pi.values].reset_index(drop=True).add_prefix("pm_")], axis=1)
    res["pm_yes_is_0"] = j.pm_yes_is_0.values
    # settlement agreement check (outcome 0 settled at 1 means player0 won)
    res["pm_y"] = np.where(res.pm_yes_is_0, res.pm_settle0, 1 - res.pm_settle0)
    return res


def load_matched() -> pd.DataFrame:
    pp = ROOT / "M3/cache/preds.pkl"
    return pd.read_pickle(pp if pp.exists() else ROOT / "M3/cache/matched.pkl")


def joined_markets() -> pd.DataFrame:
    mm = load_matched().query(VALID)
    return join(mm, pd.read_csv(PM / "markets.csv", dtype={"token0": str, "token1": str}))


def price_path(token: str, yes_is_0: bool) -> pd.Series | None:
    """Polymarket price of the Kalshi YES player, indexed by naive-UTC minute."""
    f = PM / "history" / f"{token}.json"
    if not f.exists():
        return None
    h = json.loads(f.read_text())
    if not h:
        return None
    s = pd.Series([x["p"] for x in h], index=pd.to_datetime([x["t"] for x in h], unit="s"))
    s = s[~s.index.duplicated(keep="last")].sort_index()
    # a new market shows a flat 0.5 placeholder until the book forms: drop that lead-in
    moved = (s != 0.5).to_numpy()
    if not moved.any():
        return None
    s = s.iloc[moved.argmax():]
    return s if yes_is_0 else 1 - s
