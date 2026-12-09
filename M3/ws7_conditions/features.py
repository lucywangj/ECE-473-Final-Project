"""Heat and schedule features (definitions fixed in README's pre-registration).

Outputs (data/weather/):
  tml_heat.pkl     per TML match since 2016: hot (archive, daily apparent max >= 30 C at an outdoor venue),
                   heat response of each player from matches dated >= 1 day earlier (resp*_1/2) and >= 2 days
                   earlier (resp*_lag2_1/2, used at the T - 24 h horizon)
  kalshi_feats.pkl per Kalshi event: weather at the venue (forecast API), F1-F6 at T and at T - 24 h,
                   oriented YES minus NO

    python M3/ws7_conditions/features.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from fetch_weather import cache_path, instances_kalshi, instances_tml, venue_lookup  # noqa: E402
from venues import is_team  # noqa: E402

W = ROOT / "data/weather"
HOT = 30.0
SHRINK = 20.0
WINDOW_H = 96.0
START_LAG = pd.Timedelta(minutes=15)


def daily_table(api, inst):
    """(tourney, tourney_start) -> DataFrame indexed by local date with tmax, app_max, rh."""
    get = venue_lookup()
    out = {}
    for r in inst.itertuples(index=False):
        loc = get(r.tourney, r.tourney_start)
        if loc is None:
            continue
        p = cache_path(api, loc[0], loc[1], r.d0, r.d1)
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        if "daily" not in d:
            continue
        dd = d["daily"]
        t = pd.DataFrame({"date": pd.to_datetime(dd["time"]), "tmax": dd["temperature_2m_max"],
                          "app_max": dd["apparent_temperature_max"], "rh": dd["relative_humidity_2m_mean"]})
        hourly = None
        if "hourly" in d:
            h = d["hourly"]
            hourly = pd.DataFrame({"time": pd.to_datetime(h["time"]), "temp": h["temperature_2m"],
                                   "app": h["apparent_temperature"], "rh": h["relative_humidity_2m"]}).set_index("time")
        out[(r.tourney, pd.Timestamp(r.tourney_start))] = (t.set_index("date"), hourly, d.get("timezone"))
    return out


def tml_heat():
    f = pd.read_pickle(ROOT / "M3/cache/features_tuned.pkl")
    f = f[f.date >= "2016-01-01"].reset_index(drop=True)
    wx = daily_table("archive", instances_tml())
    app = []
    for r in f[["tourney", "tourney_start", "date", "indoor", "level"]].itertuples(index=False):
        if r.indoor or r.level == "D" or is_team(r.tourney):
            app.append(np.nan)
            continue
        t = wx.get((r.tourney, pd.Timestamp(r.tourney_start)))
        app.append(t[0].app_max.get(pd.Timestamp(r.date), np.nan) if t else np.nan)
    f["app_max"] = app
    f["has_wx"] = f.app_max.notna()
    f["hot"] = (f.app_max >= HOT).astype(float)

    # walk-forward heat response, processed one date at a time
    S = defaultdict(lambda: np.zeros(4))  # sum_hot, n_hot, sum_not, n_not
    hist = defaultdict(list)  # player -> [(date, stats snapshot)] for the lag-2 version
    cols = {k: np.full(len(f), np.nan) for k in ("resp_1", "resp_2", "resp_lag2_1", "resp_lag2_2")}

    def resp(s):
        return s[0] / (s[1] + SHRINK) - s[2] / (s[3] + SHRINK)

    def lag2(p, d):
        for dd, snap in reversed(hist[p]):
            if dd < d - pd.Timedelta(days=1):
                return resp(snap)
        return 0.0

    for d, g in f.groupby("date", sort=True):
        for i, r in zip(g.index, g.itertuples(index=False)):
            cols["resp_1"][i], cols["resp_2"][i] = resp(S[r.p1]), resp(S[r.p2])
            cols["resp_lag2_1"][i], cols["resp_lag2_2"][i] = lag2(r.p1, d), lag2(r.p2, d)
        for r in g.itertuples(index=False):
            if not r.has_wx:
                continue
            res1 = r.y - r.p_elo
            for p, res in ((r.p1, res1), (r.p2, -res1)):
                k = 0 if r.hot else 2
                S[p][k] += res
                S[p][k + 1] += 1
        for p in set(g.p1) | set(g.p2):
            hist[p].append((d, S[p].copy()))
    for k, v in cols.items():
        f[k] = v
    keep = ["match_key", "date", "tourney", "tourney_start", "level", "indoor", "p1", "p2", "y", "p_elo",
            "app_max", "has_wx", "hot", "resp_1", "resp_2", "resp_lag2_1", "resp_lag2_2"]
    f[keep].to_pickle(W / "tml_heat.pkl")
    return f[keep]


def kalshi_feats(heat):
    sys.path.insert(0, str(ROOT / "M3/ws1_news"))
    sys.path.insert(0, str(ROOT / "M3"))
    import link_news as L
    ev = L.load_events()
    allk = pd.read_pickle(ROOT / "M3/cache/preds.pkl")  # every matched Kalshi event, for previous matches
    get = venue_lookup()
    wx = daily_table("forecast", instances_kalshi())

    def tz_of(tourney, start):
        loc = get(tourney, start)
        return ZoneInfo(loc[2]) if loc and isinstance(loc[2], str) else ZoneInfo("UTC")

    # previous-match history per player from all Kalshi events
    rows = []
    for r in allk.itertuples(index=False):
        if pd.isna(r.T) or pd.isna(r.settle):
            continue
        tz = tz_of(r.tourney, r.tourney_start)
        start_local = (r.T + START_LAG).tz_localize("UTC").tz_convert(tz)
        settle_local = r.settle.tz_localize("UTC").tz_convert(tz)
        for p in (r.p1, r.p2):
            rows.append(dict(player=p, event=r.event_ticker, T=r.T, settle=r.settle, minutes=r.minutes,
                             start_day=start_local.date(), settle_hour=settle_local.hour))
    H = pd.DataFrame(rows).drop_duplicates(["player", "event"]).sort_values("settle")
    by_p = {p: g.reset_index(drop=True) for p, g in H.groupby("player")}
    hk = heat.set_index("match_key")

    out = []
    for r in ev.itertuples(index=False):
        tz = tz_of(r.tourney, r.tourney_start)
        start = r.T + START_LAG
        start_local = start.tz_localize("UTC").tz_convert(tz)
        rec = dict(event_ticker=r.event_ticker, night=float(start_local.hour >= 18), indoor=float(r.indoor))
        # weather (outdoor only)
        app_day = app_start = rh = np.nan
        t = wx.get((r.tourney, pd.Timestamp(r.tourney_start)))
        if t is not None and not r.indoor:
            daily, hourly, _ = t
            app_day = daily.app_max.get(pd.Timestamp(start_local.date()), np.nan)
            rh = daily.rh.get(pd.Timestamp(start_local.date()), np.nan)
            if hourly is not None:
                key = start_local.tz_localize(None).floor("h")
                app_start = hourly.app.get(key, np.nan)
        rec.update(app_max=app_day, app_start=app_start, rh_mean=rh,
                   hot_daily=float(app_day >= HOT) if not np.isnan(app_day) else 0.0,
                   hot_start=float(app_start >= HOT) if not np.isnan(app_start) else 0.0)
        hrow = hk.loc[r.match_key] if r.match_key in hk.index else None
        yes, no = (r.p1, r.p2) if r.yes_is_p1 else (r.p2, r.p1)
        for hz, lag in (("T", pd.Timedelta(0)), ("T24", pd.Timedelta(hours=24))):
            if hrow is not None:
                suf = "" if hz == "T" else "lag2_"
                r1, r2 = hrow[f"resp_{suf}1"], hrow[f"resp_{suf}2"]
                d_resp = (r1 - r2) if r.yes_is_p1 else (r2 - r1)
            else:
                d_resp = 0.0
            rec[f"heat_daily_{hz}"] = rec["hot_daily"] * d_resp
            rec[f"heat_start_{hz}"] = rec["hot_start"] * d_resp
            sched = {}
            for side, p in (("yes", yes), ("no", no)):
                g = by_p.get(p)
                prev = None
                if g is not None:
                    c = g[(g.settle <= r.T - lag) & (g.event != r.event_ticker)
                          & (g.settle >= start - pd.Timedelta(hours=WINDOW_H))]
                    prev = c.iloc[-1] if len(c) else None
                turn = WINDOW_H if prev is None else min((start - prev.settle).total_seconds() / 3600, WINDOW_H)
                late = 0.0 if prev is None else float(prev.settle_hour >= 22 or prev.settle_hour < 4)
                plen = 0.0 if prev is None or pd.isna(prev.minutes) else prev.minutes / 60
                consec = 1
                if g is not None:
                    days = set(g[(g.settle <= r.T - lag) & (g.event != r.event_ticker)].start_day)
                    day = start_local.date()
                    while consec < 5 and (day - timedelta(days=consec)) in days:
                        consec += 1
                sched[side] = (np.log1p(turn), late, consec, plen, prev is not None)
            for j, name in enumerate(("d_turn", "d_late", "d_consec", "d_prevlen")):
                rec[f"{name}_{hz}"] = sched["yes"][j] - sched["no"][j]
            rec[f"has_prev_{hz}"] = float(sched["yes"][4] or sched["no"][4])
        out.append(rec)
    k = pd.DataFrame(out)
    k.to_pickle(W / "kalshi_feats.pkl")
    return k


def main():
    heat = tml_heat()
    print(f"TML since 2016: {len(heat)} matches, {int(heat.has_wx.sum())} outdoor with weather, "
          f"{int(heat.hot[heat.has_wx].sum())} hot")
    k = kalshi_feats(heat)
    out = k[k.indoor == 0]
    print(f"Kalshi: {len(k)} events, outdoor {len(out)}, with forecast {int(out.app_max.notna().sum())}, "
          f"hot daily {int(k.hot_daily.sum())}, hot at start {int(k.hot_start.sum())}, "
          f"night {int(k.night.sum())}, previous match within 96 h (T) {int(k.has_prev_T.sum())}")


if __name__ == "__main__":
    main()
