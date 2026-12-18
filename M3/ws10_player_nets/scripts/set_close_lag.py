"""python -I scripts/set_close_lag.py   (after scripts/exp_rg2026.py)

How far Kalshi's set-market close lags the real end of a set, and what that does to the
main pipeline's set-break checkpoints (first candle 30-90 s after the set market closes).

For every charted, aligned Swiatek match from 18 Jun 2025 on:
  * set end time from the alignment (with the soft close anchors, as used), and again with
    the anchors switched off, so the lag is not just the anchors' prior;
  * games of the next set already finished at the main pipeline's checkpoint;
  * Kalshi's price right after the set-ending game vs at the main pipeline's checkpoint.
"""
import pickle
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from tennis_kalshi.config import OUTPUTS, PLAYERS
from tennis_kalshi.names import norm_name
from tennis_kalshi.data.kalshi_parse import load_bundle
from tennis_kalshi.experiments import timeline as tl
from tennis_kalshi.forecasts.kalshi import kalshi_prob

# ATP port: every charted, aligned match of the 8 players (each match once)
OUT = OUTPUTS
cases, seen = {"tune": [], "test": []}, set()
for _name in PLAYERS:
    _f = OUTPUTS / "players" / norm_name(_name).replace(" ", "_") / "cases.pkl"
    if not _f.exists():
        continue
    _c = pickle.loads(_f.read_bytes())
    for _g in ("tune", "test"):
        for _x in _c[_g]:
            if _x.event not in seen:
                seen.add(_x.event)
                cases[_g].append(_x)


def align_no_anchor(cm):
    m = cm.bundle["match"]
    sched = m["sched_start"].timestamp()
    close = m["market_close"].timestamp() if pd.notna(m["market_close"]) else m["end"].timestamp()
    t_lo, t_hi = sched - 3600, close + 600
    from tennis_kalshi.forecasts.kalshi import inplay_start
    st = inplay_start(cm.bundle["candles"][m["ticker_a"]], sched)
    p0 = tl.kalshi_pre(cm, st if st is not None else sched)
    obs = tl.target_price_path(cm, t_lo, t_hi)
    kinds = tl._gap_kind(cm.points)
    for _ in range(2):
        ref0 = tl.reference_path(cm, p0)
        starts = tl.align(ref0, obs, kinds, None)
        for _ in range(3):
            ref = tl._level_shift(ref0, obs, starts)
            starts = tl.align(ref, obs, kinds, None)
        t_end = t_lo + tl.BIN_S * starts[1:] + tl.BIN_S / 2
        p_new = tl.kalshi_pre(cm, t_end[0] - 40)
        if abs(p_new - p0) < 0.005:
            break
        p0 = p_new
    return t_end


rows = []
for grp in ("tune", "test"):
    for c in cases[grp]:
        b = load_bundle(tl.EVENTS / f"{c.event}.json")
        cm = c.aligned.cm
        cm.bundle = b
        m = b["match"]
        t_is_a = m["key_a"] == cm.target
        pts = cm.points.reset_index(drop=True)
        t_with = c.aligned.t_point_end
        try:
            t_wo = align_no_anchor(cm)
        except Exception as e:                       # no feasible path without anchors
            print(c.event, "no-anchor alignment failed:", e, file=sys.stderr)
            t_wo = np.full(len(pts), np.nan)
        set_end_idx = list(pts.index[pts["set_end"]])
        ca, cb = b["candles"][m["ticker_a"]], b["candles"].get(m["ticker_b"])
        for k, i in enumerate(set_end_idx, start=1):
            last = k == len(set_end_idx)
            close = m["market_close"] if last else m.get(f"set{k}_close")
            if close is None or pd.isna(close):
                continue
            close = close.timestamp()
            rec = {"group": grp, "event": c.event, "opponent": c.opponent, "date": c.date.date(), "set": k,
                   "last_set": last, "y": c.y, "lag_s": close - t_with[i], "lag_s_no_anchor": close - t_wo[i]}
            if not last and k <= 2:
                ts = ca["ts"].to_numpy()
                ok = ts[(ts >= close + 30) & (ts <= close + 90)]
                t_cp = float(ok[0]) if ok.size else np.nan
                nxt = pts.index > i
                rec["t_cp_minus_set_end_s"] = t_cp - t_with[i]
                rec["next_set_points_before_cp"] = int(((t_with <= t_cp) & nxt).sum())
                rec["next_set_games_before_cp"] = int(((t_with <= t_cp) & nxt & pts["game_end"].to_numpy()).sum())
                kp = kalshi_prob(ca, cb, t_cp)["p"] if np.isfinite(t_cp) else np.nan
                rec["p_kalshi_at_cp"] = kp if t_is_a else 1 - kp
                cp = c.cps[c.cps["pt"] == int(pts.loc[i, "pt"])]
                rec["p_kalshi_at_set_end"] = float(cp["p_kalshi"].iloc[0]) if len(cp) else np.nan
            rows.append(rec)

d = pd.DataFrame(rows)
d.to_csv(OUT / "set_close_lag.csv", index=False)
pd.set_option("display.width", 250)
print(f"{d['event'].nunique()} matches, {len(d)} set ends")
for col in ("lag_s", "lag_s_no_anchor"):
    x = d[col].dropna() / 60
    print(f"{col:>18}: median {x.median():.1f} min, IQR {x.quantile(.25):.1f}-{x.quantile(.75):.1f}, "
          f"range {x.min():.1f}-{x.max():.1f}, n={len(x)}")
agree = (d["lag_s"] - d["lag_s_no_anchor"]).abs() / 60
print(f"anchor vs no-anchor set-end time: median |diff| {agree.median():.1f} min, within 2 min: {(agree <= 2).mean():.0%}")
s = d[d["p_kalshi_at_cp"].notna()]
print(f"\nset-break checkpoints (sets 1-2, not last): {len(s)}")
print("next-set games already played at the main pipeline's checkpoint:",
      s["next_set_games_before_cp"].value_counts().sort_index().to_dict())
print("next-set points already played:", s["next_set_points_before_cp"].describe().round(1).to_dict())
for col in ("p_kalshi_at_set_end", "p_kalshi_at_cp"):
    print(f"Kalshi Brier {col}: {((s[col] - s['y']) ** 2).mean():.4f}")
print(f"mean |price move| set end -> checkpoint: {(s['p_kalshi_at_cp'] - s['p_kalshi_at_set_end']).abs().mean():.3f}")
print(d.round(3).to_string())
