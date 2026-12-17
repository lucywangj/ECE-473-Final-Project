"""WS16: edge features for the M3 evaluation set -> M3/ws16_edges/cache/edges.pkl.

Families (PROTOCOL.md):
  1 recovery   : hours between the previous match's end (Kalshi close time) and this start
  2 crowd      : who Kalshi's bettors are (stars, Americans, attention, overreaction)
  3 schedule   : warm-ups before Slams, home events, travel, points to defend, late season
  4 conditions : surface switches, court speed (ace-rate proxy), venue affinity

Every feature uses only information public before the match starts.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3"))
sys.path.insert(0, str(HERE))
from kalshi_bench import kalshi  # noqa: E402
from kalshi_bench.features import load_tml, name_key  # noqa: E402
import venues  # noqa: E402

CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)

PTS = {"G": {"W": 2000, "F": 1300, "SF": 800, "QF": 400, "R16": 200, "R32": 100, "R64": 50, "R128": 10},
       "M": {"W": 1000, "F": 650, "SF": 400, "QF": 200, "R16": 100, "R32": 50, "R64": 30, "R128": 10},
       "500": {"W": 500, "F": 330, "SF": 200, "QF": 100, "R16": 50, "R32": 25},
       "250": {"W": 250, "F": 165, "SF": 100, "QF": 50, "R16": 25, "R32": 13}}
TOUR = {"G", "M", "500", "250", "F"}
FINALS = {"atp-finals", "next-gen-finals"}
H = pd.Timedelta(hours=1)


def eval_set() -> pd.DataFrame:
    """Same events and filter as M3/scripts/run_eval.py."""
    df = pd.read_pickle(ROOT / "M3/cache/preds.pkl")
    ok = (df.bid >= 0.01) & (df.ask <= 0.99) & (df.spread > 0) & (df.spread <= 0.10) & (df.quote_age_min <= 120)
    df = df[ok & df.p_ensemble.notna()].copy().reset_index(drop=True)
    df["month"] = df.settle.dt.to_period("M").astype(str)
    df["start"] = df["T"] + pd.Timedelta(minutes=15)
    return df


def recovery_hours(start: pd.Timestamp, prev_closes: np.ndarray, guard_min=20):
    """Hours from the latest close strictly before start - guard to start (None if no earlier close)."""
    i = bisect_left(prev_closes, np.datetime64(start - pd.Timedelta(minutes=guard_min))) - 1
    if i < 0:
        return None, None
    prev = pd.Timestamp(prev_closes[i])
    return (start - prev) / H, prev


def surface_openers(d: pd.DataFrame, gap_days=28, window_days=7) -> set:
    """(surface, tour-event start) pairs in the first `window_days` of a surface swing: the swing
    begins at a tour start with no other tour start on that surface in the previous `gap_days`."""
    t = d[d.level.isin(TOUR) & ~d.is_quali][["surface", "start"]].drop_duplicates()
    out = set()
    for s, g in t.groupby("surface"):
        starts = sorted(g.start.unique())
        run0 = starts[0]
        for i, st in enumerate(starts):
            if i > 0 and (st - starts[i - 1]) > np.timedelta64(gap_days, "D"):
                run0 = st
            if (st - run0) <= np.timedelta64(window_days, "D"):
                out.add((s, pd.Timestamp(st)))
    return out


def main():
    df = eval_set()
    print(f"evaluation set: {len(df)} events", flush=True)

    # ------------------------------------------------------------------ TML long table
    d = load_tml()
    d["match_key"] = d.tourney_id.astype(str) + "|" + d.match_num.astype(str) + "|" + d.src
    d["canon"] = d.tourney_name.map(venues.canon)
    d["year"] = d.start.dt.year
    idx_of = dict(zip(d.match_key, d.index))
    rows = []
    for side, other in (("winner", "loser"), ("loser", "winner")):
        rows.append(pd.DataFrame(dict(
            p=d[f"{side}_name"].map(name_key), i=d.index, date=d.est_date, surface=d.surface,
            tid=d.tourney_id, canon=d.canon, year=d.year, level=d.level, rnd=d["round"],
            quali=d.is_quali, won=int(side == "winner"))))
    long = pd.concat(rows).sort_values(["p", "i"]).reset_index(drop=True)
    by_p = {p: g.reset_index(drop=True) for p, g in long.groupby("p", sort=False)}
    ioc = {}
    for side in ("winner", "loser"):
        for nm, c in zip(d[f"{side}_name"], d[f"{side}_ioc"]):
            ioc[name_key(nm)] = c

    # edition-level tables: ace rate (court speed proxy), round reached / points, slam starts
    tour = d[d.level.isin(TOUR) & ~d.is_quali].copy()
    tour["aces"] = tour.w_ace + tour.l_ace
    tour["svpt"] = tour.w_svpt + tour.l_svpt
    tv = tour[tour.svpt.notna() & tour.aces.notna() & (tour.svpt > 0)]
    ed = tv.groupby(["canon", "year"]).agg(aces=("aces", "sum"), svpt=("svpt", "sum"), n=("aces", "size"))
    ed = ed[ed.n >= 8]
    ed["lrate"] = np.log(ed.aces / ed.svpt)
    mu_l, sd_l = ed.lrate.mean(), ed.lrate.std()
    lrate = ed.lrate.to_dict()
    slam_starts = np.array(sorted(d[(d.level == "G") & ~d.is_quali].start.unique()), dtype="datetime64[ns]")
    openers = surface_openers(d)

    reached = {}  # (canon, year, player) -> points
    for (cn, yr, lv), g in tour.groupby(["canon", "year", "level"]):
        table = PTS.get(lv)
        if table is None:
            continue
        best = {}
        for w, l, r in zip(g.winner_name, g.loser_name, g["round"]):
            for nm, won in ((w, True), (l, False)):
                k = name_key(nm)
                lab = "W" if (r == "F" and won) else r
                pts = table.get(lab, 0)
                best[k] = max(best.get(k, 0), pts)
        for k, v in best.items():
            reached[(cn, yr, k)] = reached.get((cn, yr, k), 0) + v

    # ------------------------------------------------------------------ Kalshi histories
    m = kalshi.load_markets()
    m["close"] = pd.to_datetime(m.close_time, format="ISO8601", utc=True).dt.tz_localize(None)
    closes = defaultdict(list)
    for k1, k2, c in zip(m.k1, m.k2, m.close):
        closes[k1].append(c)
        closes[k2].append(c)
    closes = {k: np.array(sorted(v), dtype="datetime64[ns]") for k, v in closes.items()}

    allp = pd.read_pickle(ROOT / "M3/cache/preds.pkl")
    allp["close"] = pd.to_datetime(allp.close_time, format="ISO8601", utc=True).dt.tz_localize(None)
    okq = (allp.bid >= 0.01) & (allp.ask <= 0.99) & (allp.spread <= 0.10)
    hist = defaultdict(list)  # player -> (close, log volume, surprise or nan)
    for r, ok in zip(allp.itertuples(index=False), okq):
        lv = np.log1p(r.vol_total) if pd.notna(r.vol_total) else np.nan
        for k, won, p in ((r.k1, r.y, r.mid), (r.k2, 1 - r.y, 1 - r.mid)):
            hist[k].append((r.close, lv, (won - p) if ok and pd.notna(p) else np.nan))
    hist = {k: sorted(v) for k, v in hist.items()}

    cpath = ROOT / "M3/cache/candles_by_ticker.pkl"
    candles = pd.read_pickle(cpath) if cpath.exists() else kalshi.load_candles(df.ticker)

    # ------------------------------------------------------------------ per event
    out = []
    n_kalshi_prev = 0
    for r in df.itertuples(index=False):
        loc = venues.location(r.tourney)
        cn = venues.canon(r.tourney)
        start = r.start
        ti = idx_of.get(r.match_key)
        trow = d.loc[ti] if ti is not None else None
        yr = r.tourney_start.year
        feats = dict(event_ticker=r.event_ticker)
        sides = {}
        for tag, kk, tml_name, sfx in (("yes", r.k1, r.p1 if r.yes_is_p1 else r.p2, "1" if r.yes_is_p1 else "2"),
                                       ("no", r.k2, r.p2 if r.yes_is_p1 else r.p1, "2" if r.yes_is_p1 else "1")):
            tk = name_key(tml_name)
            s = {}
            # ---- 1 recovery
            hrs, prev = recovery_hours(start, closes.get(kk, np.array([], dtype="datetime64[ns]")))
            if hrs is not None and hrs <= 7 * 24:
                s["rec_src_kalshi"] = 1.0
                n_kalshi_prev += 1
            else:
                hrs, prev = float(getattr(r, f"rest_{sfx}")) * 24, None
                s["rec_src_kalshi"] = 0.0
            s["rec_hours"] = hrs
            hc = float(np.clip(hrs, 1, 72))
            s["log_rec"] = np.log(hc)
            s["short_rec"] = float(hrs < 24)
            late = 0.0
            if prev is not None and loc is not None and hrs < 36:
                lh = venues.local_hour(loc[1], prev.to_pydatetime())
                late = float(lh >= 22 or lh < 5)
            s["late_finish"] = late
            pm = float(getattr(r, f"prev_min_{sfx}") or 0)
            s["fatigue"] = (pm if np.isfinite(pm) else 0.0) / max(hc, 6.0)
            s["rest_days"] = float(getattr(r, f"rest_{sfx}"))
            # ---- 2 crowd
            rank = getattr(r, f"rank_{sfx}")
            s["top10"] = float(pd.notna(rank) and rank <= 10)
            s["top20"] = float(pd.notna(rank) and rank <= 20)
            hh = hist.get(kk, [])
            j = bisect_left([h[0] for h in hh], start - pd.Timedelta(minutes=20))
            earlier = hh[:j]
            vols = [h[1] for h in earlier[-20:] if np.isfinite(h[1])]
            s["attention"] = np.mean(vols) if len(vols) >= 3 else np.nan
            s["prev_surprise"] = 0.0
            if earlier and (start - earlier[-1][0]) <= pd.Timedelta(days=14) and np.isfinite(earlier[-1][2]):
                s["prev_surprise"] = earlier[-1][2]
            s["usa"] = float(ioc.get(tk) == "USA")
            # ---- 3 schedule / 4 conditions from the TML history
            g = by_p.get(tk)
            prior = g[g.i < ti] if (g is not None and ti is not None) else None
            s["home"] = float(loc is not None and ioc.get(tk) == loc[0])
            s["travel"], s["tz_shift"], s["travel_known"] = 0.0, 0.0, 0.0
            s["surf_new"], s["venue_aff"] = 0.0, 0.0
            if prior is not None and len(prior):
                last = prior.iloc[-1]
                cur_date = trow.est_date
                if last.tid != trow.tourney_id and (cur_date - last.date).days <= 14:
                    ploc = venues.VENUES.get(last.canon)
                    if ploc is not None and loc is not None:
                        s["travel_known"] = 1.0
                        s["travel"] = float(ploc[2] != loc[2])
                        now = start.to_pydatetime()
                        dz = abs(venues.utc_offset_hours(loc[1], now) - venues.utc_offset_hours(ploc[1], now))
                        s["tz_shift"] = min(dz, 24 - dz)
                recent = prior[prior.date >= cur_date - pd.Timedelta(days=60)]
                active = (prior.date >= cur_date - pd.Timedelta(days=30)).any()
                s["surf_new"] = float(active and not (recent.surface == trow.surface).any())
                past = prior[(prior.canon == cn) & (prior.year < yr) & ~prior.quali]
                tourp = prior[prior.level.isin(TOUR) & ~prior.quali]
                base = (tourp.won.sum() + 1) / (len(tourp) + 2)
                s["venue_aff"] = (past.won.sum() - len(past) * base) / (len(past) + 5)
            s["defend"] = np.log1p(reached.get((cn, yr - 1, tk), 0))
            s["srvbias"] = float(getattr(r, f"srv_{sfx}") - getattr(r, f"ret_{sfx}"))
            sides[tag] = s
        for k in sides["yes"]:
            feats[f"{k}_yes"], feats[f"{k}_no"] = sides["yes"][k], sides["no"][k]

        # ---- event-level
        ts = r.tourney_start
        gap = (slam_starts - np.datetime64(ts, "ns")) / np.timedelta64(1, "D")
        feats["preslam"] = float(r.level != "G" and ((gap > 0) & (gap <= 10)).any())
        feats["late_season"] = float(r.settle.month in (10, 11) and cn not in FINALS)
        feats["surf_open"] = float((r.surface, pd.Timestamp(ts)) in openers)
        ly = lrate.get((cn, yr - 1))
        feats["speed_z"] = (ly - mu_l) / sd_l if ly is not None else np.nan
        chg = np.nan
        if ly is not None and trow is not None:
            cur = tv[(tv.canon == cn) & (tv.year == yr) & (tv.rord < trow.rord)]
            if len(cur) >= 8:
                chg = np.log(cur.aces.sum() / cur.svpt.sum()) - ly
        feats["speed_chg"] = chg
        # ---- price drift T-24h -> T (YES orientation)
        cg = candles.get(r.ticker)
        drift = np.nan
        if cg is not None:
            t24 = r.T - pd.Timedelta(hours=24)
            q = cg[(cg.t <= t24) & (cg.t > t24 - pd.Timedelta(hours=2))]
            q = q[(q.yes_bid_close >= 0.01) & (q.yes_ask_close <= 0.99)]
            if len(q):
                drift = r.mid - 0.5 * (q.yes_bid_close.iloc[-1] + q.yes_ask_close.iloc[-1])
        feats["drift24"] = drift
        out.append(feats)

    e = pd.DataFrame(out)
    keep = ["event_ticker", "ticker", "settle", "T", "start", "month", "y", "mid", "bid", "ask", "spread",
            "vol_24h_pre", "tourney", "level", "surface", "round_f", "player", "opponent",
            "p_ensemble", "d_rest"]
    e = df[keep].merge(e, on="event_ticker")
    e.to_pickle(CACHE / "edges.pkl")
    print(f"recovery measured from Kalshi close times: {n_kalshi_prev} of {2 * len(e)} player-sides")
    num = e.select_dtypes("number")
    print(num.describe().T[["count", "mean", "std", "min", "50%", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
