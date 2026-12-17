"""Confirmation test of 4a (first match on this surface in 60 days while active in the last 30)
on WTA (Kalshi) and Challenger (Polymarket) matches. Pre-registered in PROTOCOL.md (addendum 2).

Needs the same caches as confirm.py. Writes results/confirm_surface*.csv.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3"))
sys.path.insert(0, str(HERE))
from kalshi_bench.features import load_tml, name_key  # noqa: E402
from confirm import summarize, gaps, GUARD, OUT  # noqa: E402
from wta import RAW, venue_of  # noqa: E402

WTA_SURFACE = {
    "Wimbledon": "Grass", "Eastbourne": "Grass", "Bad Homburg": "Grass", "Nottingham": "Grass",
    "Berlin": "Grass", "London": "Grass", "S-Hertogenbosch": "Grass",
    "French Open": "Clay", "Madrid": "Clay", "Rome": "Clay", "Iasi": "Clay", "Hamburg": "Clay",
    "Charleston": "Clay", "Rouen": "Clay", "Bogota": "Clay", "Rabat": "Clay", "Linz": "Clay",
    "Stuttgart": "Clay", "Strasbourg": "Clay",
}  # every other WTA venue in wta.WTA_TZ is hard court
D60, D30 = pd.Timedelta(days=60), pd.Timedelta(days=30)


def switched(prior_dates, prior_surf, cur_date, surface) -> float:
    """4a as in build.py: active in the last 30 days, no match on this surface in the last 60."""
    if len(prior_dates) == 0:
        return 0.0
    recent = prior_dates >= cur_date - D60
    active = (prior_dates >= cur_date - D30).any()
    return float(active and not (prior_surf[recent] == surface).any())


def challenger_sample() -> pd.DataFrame:
    d = load_tml()
    d["match_key"] = d.tourney_id.astype(str) + "|" + d.match_num.astype(str) + "|" + d.src
    idx_of = dict(zip(d.match_key, d.index))
    long = pd.concat([pd.DataFrame(dict(p=d[f"{s}_name"].map(name_key), i=d.index, date=d.est_date,
                                        surface=d.surface)) for s in ("winner", "loser")])
    by_p = {p: g.sort_values("i") for p, g in long.groupby("p", sort=False)}
    e = pd.read_pickle(ROOT / "M3/ws13_thin/cache/eval.pkl")
    e = e[e.p_poly.between(0.01, 0.99)].copy()
    flags = {"yes": [], "no": []}
    for r in e.itertuples():
        ti = idx_of[r.match_key]
        cur = d.loc[ti]
        for side, nm in (("yes", r.p1 if r.yes_is_p1 else r.p2), ("no", r.p2 if r.yes_is_p1 else r.p1)):
            g = by_p.get(name_key(nm))
            pr = g[g.i < ti] if g is not None else g
            flags[side].append(0.0 if pr is None else
                               switched(pr.date.to_numpy(), pr.surface.to_numpy(), cur.est_date, cur.surface))
    return pd.DataFrame(dict(sample="Challenger (Polymarket)", y=e.y.astype(float).values, price=e.p_poly.values,
                             sw_yes=flags["yes"], sw_no=flags["no"], cluster=e.cluster.values))


def wta_sample() -> pd.DataFrame:
    ms = pd.DataFrame([json.loads(line) for line in open(RAW / "markets.jsonl")])
    ms = ms[ms.result.isin(["yes", "no"])].copy()
    ms["close"] = pd.to_datetime(ms.close_time, format="ISO8601", utc=True).dt.tz_localize(None)
    ms["venue"] = [venue_of(r, None) for r in ms.rules_primary]
    ms["surface"] = ms.venue.map(lambda v: WTA_SURFACE.get(v, "Hard") if v else None)
    aug25 = ms.surface.isna() & (ms.close.dt.strftime("%Y-%m") == "2025-08")
    ms.loc[aug25, "surface"] = "Hard"
    ms["surface"] = ms.surface.fillna("?")  # team events: activity, unknown surface
    from wta import _parse_rules  # player named in each market's rules
    ms["k"] = [name_key(_parse_rules(r)[0] or s) for r, s in zip(ms.rules_primary, ms.yes_sub_title)]
    hist = defaultdict(list)
    for k, c, s in zip(ms.k, ms.close, ms.surface):
        hist[k].append((c, s))
    hist = {k: (np.array([c for c, _ in sorted(v)], dtype="datetime64[ns]"),
                np.array([s for _, s in sorted(v)])) for k, v in hist.items()}

    j = pd.read_pickle(HERE / "cache/wta_events.pkl")
    ok = (j.bid >= 0.01) & (j.ask <= 0.99) & (j.spread > 0) & (j.spread <= 0.10) & j.venue.notna()
    j = j[ok & (j.start >= "2025-08-17")].copy()
    j["surface"] = j.venue.map(lambda v: WTA_SURFACE.get(v, "Hard"))

    def flag(player, start, surface):
        h = hist.get(name_key(player))
        if h is None:
            return 0.0
        n = bisect_left(h[0], np.datetime64(start - GUARD))
        return switched(h[0][:n], h[1][:n], np.datetime64(start), surface)

    j["sw_yes"] = [flag(p, s, sf) for p, s, sf in zip(j.player, j.start, j.surface)]
    j["sw_no"] = [flag(p, s, sf) for p, s, sf in zip(j.opponent, j.start, j.surface)]
    wk = j.start.dt.to_period("W").astype(str)
    return pd.DataFrame(dict(sample="WTA (Kalshi)", y=j.y.astype(float).values, price=j.mid.values,
                             sw_yes=j.sw_yes.values, sw_no=j.sw_no.values,
                             cluster=(j.venue.astype(str) + "|" + wk).values))


def atp_sample() -> pd.DataFrame:
    e = pd.read_pickle(HERE / "cache/edges.pkl")
    wk = e.start.dt.to_period("W").astype(str)
    return pd.DataFrame(dict(sample="ATP (Kalshi, discovery)", y=e.y.astype(float), price=e.mid,
                             sw_yes=e.surf_new_yes, sw_no=e.surf_new_no, cluster=e.tourney.astype(str) + "|" + wk))


def main():
    pd.set_option("display.width", 220, "display.max_columns", 30)
    s = {"WTA (Kalshi)": wta_sample(), "Challenger (Polymarket)": challenger_sample(),
         "ATP (Kalshi, discovery)": atp_sample()}
    s["Confirmation: WTA + Challenger"] = pd.concat([s["WTA (Kalshi)"], s["Challenger (Polymarket)"]],
                                                    ignore_index=True)
    res = pd.DataFrame([summarize(k, d, "sw_yes", "sw_no") for k, d in s.items()])
    res.to_csv(OUT / "confirm_surface.csv", index=False)
    print("== Surface-switch confirmation test (pre-registered; one-sided H0: gap >= 0) ==")
    print(res.round(4).T.to_string())
    pool = gaps(s["Confirmation: WTA + Challenger"], "sw_yes", "sw_no")
    pool.to_csv(OUT / "confirm_surface_matches.csv", index=False)


if __name__ == "__main__":
    main()
