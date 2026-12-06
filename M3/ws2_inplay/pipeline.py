"""Per-match preparation shared by the synthetic test and the real run."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from data import ROOT, load_points_and_preds, match_kalshi, minute_tape, get_candles
from align import boundaries, fmt_of, generic_path, work_units, calibrate_d, S_TOUR
from paris_forecast.model import inplay_probs

CACHE = Path(__file__).resolve().parent / "results" / "prepared.pkl"


def prepare(force=False):
    if CACHE.exists() and not force:
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    mt, pts, pr = load_points_and_preds()
    j = match_kalshi(mt)
    pk = pd.read_pickle(ROOT / "M3/cache/preds.pkl").set_index("event_ticker")
    candles = pd.read_pickle(ROOT / "M3/cache/candles_by_ticker.pkl")
    out = []
    for r in j.itertuples(index=False):
        p = pts[pts.match_id == r.match_id].sort_values("pt").reset_index(drop=True)
        q = pr[pr.match_id == r.match_id].sort_values("pt").reset_index(drop=True)
        if len(p) != len(q) or not p.state_ok.all():
            continue
        T = pk.loc[r.event_ticker, "T"]
        tml_min = pk.loc[r.event_ticker, "minutes"]
        W0 = T - pd.Timedelta(minutes=30)
        tape = minute_tape(get_candles(r.ticker, candles), r.yes_is_p1, W0, r.settle)
        if tape.mid.notna().sum() < 30:
            continue
        pre = tape[(tape.t <= T)].mid.dropna()
        m_pre = float(pre.iloc[-10:].median()) if len(pre) else float(tape.mid.dropna().iloc[:10].median())
        fmt = fmt_of(r)
        g = generic_path(p, fmt, m_pre, int(r.p1_wins))
        gs = generic_path(p, fmt, m_pre, int(r.p1_wins), mode="sets")
        kinds = boundaries(p)
        u = work_units(kinds)
        preds = {c: np.r_[q[c].values, float(r.p1_wins)] for c in q.columns if c.startswith("p_")}
        # hybrid: market-anchored pre-match strength + the domain model's Bayesian in-play
        # serve updating (n0 = 200 as in the M2 config). Not used for alignment.
        d = calibrate_d(m_pre, fmt, bool(p.p1_serving.iat[0]))
        preds["p_mkt_bayes"] = np.r_[inplay_probs(S_TOUR + d, S_TOUR - d, p, fmt, 200), float(r.p1_wins)]
        out.append(dict(match_id=r.match_id, source=r.source, event=r.event_ticker,
                        competition=r.competition, y=int(r.p1_wins), N=len(p), T=T, W0=W0,
                        settle=r.settle, tml_minutes=tml_min, m_pre=m_pre, fmt=fmt,
                        pts=p, kinds=kinds, u=u, g=g, g_sets=gs, preds=preds, tape=tape))
    with open(CACHE, "wb") as f:
        pickle.dump(out, f)
    return out


if __name__ == "__main__":
    ms = prepare(force=True)
    print(len(ms), pd.Series([m["source"] for m in ms]).value_counts().to_dict())
