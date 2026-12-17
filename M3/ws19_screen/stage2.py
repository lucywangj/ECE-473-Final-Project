"""WS19 stage 2: re-test the stage-1 leads on Kalshi (ATP, WTA) and Polymarket (Challenger).
Tests fixed in PROTOCOL_STAGE2.md.

    python M3/ws19_screen/stage2.py     # -> results/stage2_*.csv, results/stage2_log.txt
"""
from pathlib import Path
import glob

import numpy as np
import pandas as pd
from scipy.stats import norm

import importlib.util

_spec = importlib.util.spec_from_file_location("ws19_analyze", Path(__file__).resolve().parent / "analyze.py")
A = importlib.util.module_from_spec(_spec)  # by path: other workstreams also have an analyze.py
_spec.loader.exec_module(A)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results"
RNG = np.random.default_rng(1)
B = 2000
ALT = 1000
C_PLAYED, C_DOWN, C_ACCL = 0.095, -0.123, 0.39  # fixed from stage 1
THETAS = [0.0, 0.01, 0.02]
RR = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3, "R128": 4, "R64": 5, "R32": 6, "R16": 7, "QF": 8, "SF": 9, "F": 10, "RR": 6, "BR": 10}


def fee(p):
    return 0.07 * p * (1 - p)


# ------------------------------------------------------------------ ATP + Challenger features (TML)
def tml_long():
    """one row per (TML match, player): tournament id, approx date, round rank, won, price, final, entry."""
    f = pd.read_pickle(ROOT / "M3/cache/features.pkl")[["match_key", "date", "tourney", "round", "p1", "p2", "y", "p_elo"]]
    f["tid"] = f.match_key.str.split("|").str[0]
    # market prices for p1 where we have them: Kalshi mid, else Polymarket, else Elo
    pr = pd.read_pickle(ROOT / "M3/cache/preds.pkl")[["match_key", "mid", "yes_is_p1"]].dropna(subset=["mid"])
    kal = pd.Series(np.where(pr.yes_is_p1, pr.mid, 1 - pr.mid), index=pr.match_key)
    kal = kal[~kal.index.duplicated()]
    poly = pd.read_pickle(ROOT / "M3/ws13_thin/cache/eval.pkl").set_index("match_key").p_poly
    poly = poly[~poly.index.duplicated()]
    p1 = f.match_key.map(kal).fillna(f.match_key.map(poly)).fillna(f.p_elo)
    # entry (Q/LL/...) from the raw TML files
    ent = {}
    for fn in glob.glob(str(ROOT / "data/tennismylife/raw/20*.csv")):
        name = Path(fn).name
        if not name[:4].isdigit() or int(name[:4]) < 2018:
            continue
        r = pd.read_csv(fn, usecols=["tourney_id", "match_num", "winner_name", "winner_entry", "loser_name", "loser_entry"])
        for t, m, wn, we, ln, le in r.itertuples(index=False):
            key = f"{t}|{m}|{name}"
            ent[(key, wn)], ent[(key, ln)] = we, le
    rows = []
    for side, other in (("p1", "p2"), ("p2", "p1")):
        won = f.y if side == "p1" else 1 - f.y
        price = p1 if side == "p1" else 1 - p1
        rows.append(pd.DataFrame({"match_key": f.match_key, "tid": f.tid, "date": f.date, "tourney": f.tourney,
                                  "rr": f["round"].map(RR).fillna(6), "player": f[side], "won": won.astype(float),
                                  "price": price, "final": (f["round"] == "F").astype(float)}))
    L = pd.concat(rows, ignore_index=True)
    L["entry"] = [ent.get((k, p)) for k, p in zip(L.match_key, L.player)]
    L = L.sort_values(["player", "date", "rr"]).reset_index(drop=True)
    return L


def needed_keys():
    p = pd.read_pickle(ROOT / "M3/cache/preds.pkl")[["match_key", "p1", "p2"]]
    c = pd.read_pickle(ROOT / "M3/ws13_thin/cache/eval.pkl")[["match_key", "p1", "p2"]]
    m = pd.concat([p, c])
    return set(zip(m.match_key, m.p1)) | set(zip(m.match_key, m.p2))


def tml_features(L, need):
    """per (match_key, player) in `need`: played earlier at this tournament, letdown, recent altitude event."""
    elev = pd.read_csv(HERE / "cache/venues.csv").set_index("tourney_name").elevation
    L["alt"] = L.tourney.map(elev).fillna(0) >= ALT
    out = {}
    L["need"] = [k in need for k in zip(L.match_key, L.player)]
    for player, g in L[L.player.isin(set(L.player[L.need]))].groupby("player", sort=False):
        g = g.reset_index(drop=True)
        for i in np.flatnonzero(g.need.to_numpy()):
            r = g.iloc[i]
            same = g[(g.tid == r.tid) & (g.rr < r.rr)]
            played = float(len(same) > 0 or r.entry == "Q")
            down = 0.0
            if i > 0:
                pv = g.iloc[i - 1]
                days = (r.date - pv.date).days
                if pv.won == 1 and ((pv.price <= 0.30 and days <= 10) or (pv.final == 1 and pv.tid != r.tid and days <= 8)):
                    down = 1.0
            recent_alt = g[(g.tid != r.tid) & g.alt & (g.date < r.date) & (g.date >= r.date - pd.Timedelta(days=14))]
            out[(r.match_key, player)] = (played, down, float(played == 1 or len(recent_alt) > 0))
    return out


# ------------------------------------------------------------------ samples
def kalshi_atp(F):
    e = pd.read_pickle(ROOT / "M3/ws16_edges/cache/edges.pkl")
    p = pd.read_pickle(ROOT / "M3/cache/preds.pkl")[["event_ticker", "match_key", "p1", "p2", "yes_is_p1", "tourney_start"]]
    d = e.merge(p, on="event_ticker", how="left", validate="one_to_one")
    yes = np.where(d.yes_is_p1, d.p1, d.p2)
    no = np.where(d.yes_is_p1, d.p2, d.p1)
    fy = [F.get((k, a), (np.nan,) * 3) for k, a in zip(d.match_key, yes)]
    fn = [F.get((k, b), (np.nan,) * 3) for k, b in zip(d.match_key, no)]
    d["x_played"] = [a[0] - b[0] for a, b in zip(fy, fn)]
    d["x_down"] = [a[1] - b[1] for a, b in zip(fy, fn)]
    d["x_accl"] = 0.0
    d["alt_venue"] = False
    d["p"], d["sample"] = d.mid, "kalshi_atp"
    d["p24"] = (d.mid - d.drift24).where(d.drift24.notna())
    d["edition"] = "atp " + d.tourney.astype(str) + " " + d.tourney_start.astype(str)
    print(f"kalshi ATP: {len(d)} events, features found for {d.x_played.notna().mean():.1%}")
    return d.dropna(subset=["x_played"])[["sample", "edition", "p", "p24", "y", "bid", "ask", "x_played", "x_down", "x_accl", "alt_venue"]]


def challenger(F):
    c = pd.read_pickle(ROOT / "M3/ws13_thin/cache/eval.pkl")
    elev = pd.read_csv(HERE / "cache/venues.csv").set_index("tourney_name").elevation
    f1 = [F.get((k, a), (np.nan,) * 3) for k, a in zip(c.match_key, c.p1)]
    f2 = [F.get((k, b), (np.nan,) * 3) for k, b in zip(c.match_key, c.p2)]
    c["x_played"] = [a[0] - b[0] for a, b in zip(f1, f2)]
    c["x_down"] = [a[1] - b[1] for a, b in zip(f1, f2)]
    c["alt_venue"] = c.tourney.map(elev).fillna(0) >= ALT
    c["x_accl"] = np.where(c.alt_venue, [a[2] - b[2] for a, b in zip(f1, f2)], 0.0)
    c["p"], c["p24"], c["sample"] = c.p_poly, c.p_poly_m24h, "poly_challenger"
    c["bid"] = c["ask"] = np.nan
    c["edition"] = "ch " + c.tourney.astype(str) + " " + c.tourney_start.astype(str)
    print(f"Polymarket Challenger: {len(c)} matches, features found for {c.x_played.notna().mean():.1%}, "
          f"altitude venues {int(c.alt_venue.sum())}")
    return c.dropna(subset=["x_played"])[["sample", "edition", "p", "p24", "y", "bid", "ask", "x_played", "x_down", "x_accl", "alt_venue"]]


def kalshi_wta():
    """features from Kalshi's own WTA markets (no TML data for the WTA)."""
    w = pd.read_pickle(ROOT / "M3/ws16_edges/cache/wta_events.pkl").sort_values("start").reset_index(drop=True)
    # edition: same venue, starts no more than 10 days apart
    w["edition"] = ""
    for v, g in w.groupby("venue"):
        ed = (g.start.diff() > pd.Timedelta(days=10)).cumsum()
        w.loc[g.index, "edition"] = "wta " + v + " " + ed.astype(str)
    last_at_ed = w.groupby("edition").start.transform("max") == w.start
    rows = []  # long: one row per (event, player)
    for i, r in w.iterrows():
        for pl, yes in ((r.player, True), (r.opponent, False)):
            won = r.y if yes else 1 - r.y
            price = r.mid if yes else (1 - r.mid if pd.notna(r.mid) else np.nan)
            rows.append((i, pl, r.start, r.edition, float(won), price, bool(last_at_ed[i])))
    L = pd.DataFrame(rows, columns=["i", "player", "start", "edition", "won", "price", "last"]).sort_values(["player", "start"])
    feat = {}
    for pl, g in L.groupby("player", sort=False):
        g = g.reset_index(drop=True)
        for j, r in g.iterrows():
            played = float(((g.edition == r.edition) & (g.start < r.start)).any())
            down = 0.0
            if j > 0:
                pv = g.iloc[j - 1]
                days = (r.start - pv.start).days
                if pv.won == 1 and ((pv.price <= 0.30 and days <= 10) or (pv["last"] and pv.edition != r.edition and days <= 8)):
                    down = 1.0
            feat[(r.i, pl)] = (played, down)
    w["x_played"] = [feat[(i, a)][0] - feat[(i, b)][0] for i, a, b in zip(w.index, w.player, w.opponent)]
    w["x_down"] = [feat[(i, a)][1] - feat[(i, b)][1] for i, a, b in zip(w.index, w.player, w.opponent)]
    ok = w.mid.notna() & (w.bid >= 0.01) & (w.ask <= 0.99) & (w.ask - w.bid <= 0.10)
    w = w[ok].copy()
    w["p"], w["p24"], w["sample"], w["x_accl"], w["alt_venue"] = w.mid, np.nan, "kalshi_wta", 0.0, False
    print(f"Kalshi WTA: {len(w)} events with a valid book")
    return w[["sample", "edition", "p", "p24", "y", "bid", "ask", "x_played", "x_down", "x_accl", "alt_venue"]]


# ------------------------------------------------------------------ tests
def pooled_test(d, xcol, price="p", B=B):
    d = d[d[price].between(0.01, 0.99)]
    lp = A.logit(d[price].to_numpy())
    samples = sorted(d["sample"].unique())
    X = np.column_stack([lp * (d["sample"] == s).to_numpy() for s in samples] + [d[xcol].to_numpy(float)])
    y = d.y.to_numpy(float)
    est = A.fit(X, y)[-1]
    cl = A.Clusters(d.edition.to_numpy())
    boot = np.array([A.fit(X[ii], y[ii])[-1] for ii in (cl.sample() for _ in range(B))])
    se = boot.std()
    return dict(n=len(d), n_active=int((d[xcol] != 0).sum()), c=est, se=se, ci_lo=np.percentile(boot, 2.5),
                ci_hi=np.percentile(boot, 97.5), p=2 * norm.sf(abs(est) / se))


def holm(p, alpha=0.05):
    p = np.asarray(p)
    order = np.argsort(p)
    passed = np.zeros(len(p), bool)
    for k, i in enumerate(order):
        if p[i] <= alpha / (len(p) - k):
            passed[i] = True
        else:
            break
    return passed


def forecast(d):
    played_term = np.where(d.alt_venue, C_ACCL * d.x_accl,
                           np.where(d["sample"] == "poly_challenger", 0.0, C_PLAYED * d.x_played))
    return A.sigmoid(A.logit(d.p.to_numpy()) + played_term + C_DOWN * d.x_down.to_numpy())


def trade_kalshi(d):
    q, y = forecast(d), d.y.to_numpy(float)
    ask, bid = d.ask.to_numpy(), d.bid.to_numpy()
    rows = []
    for th in THETAS:
        ey = q - ask - fee(ask)
        en = (1 - q) - (1 - bid) - fee(1 - bid)
        by = (ey > th) & (ey >= en)
        bn = (en > th) & ~by
        prof = np.where(by, y - ask - fee(ask), 0.0) + np.where(bn, (1 - y) - (1 - bid) - fee(1 - bid), 0.0)
        rows.append(summarise(d, prof, by | bn, th, "Kalshi taker (ATP + WTA)"))
    return rows


def trade_poly(d, half=0.01):
    q, y, p = forecast(d), d.y.to_numpy(float), d.p.to_numpy()
    rows = []
    for th in THETAS:
        e1, e2 = q - (p + half), (1 - q) - (1 - p + half)
        b1 = (e1 > th) & (e1 >= e2)
        b2 = (e2 > th) & ~b1
        prof = np.where(b1, y - (p + half), 0.0) + np.where(b2, (1 - y) - (1 - p + half), 0.0)
        rows.append(summarise(d, prof, b1 | b2, th, "Polymarket Challenger (1c half-spread)"))
    return rows


def summarise(d, prof, bet, th, label):
    n = int(bet.sum())
    if n == 0:
        return dict(venue=label, theta=th, bets=0)
    cl = A.Clusters(d.edition.to_numpy())
    bs = []
    for _ in range(B):
        ii = cl.sample()
        nb = bet[ii].sum()
        bs.append(prof[ii].sum() / nb if nb else np.nan)
    return dict(venue=label, theta=th, bets=n, profit_per_contract_cents=100 * prof.sum() / n,
                ci_lo=100 * np.nanpercentile(bs, 2.5), ci_hi=100 * np.nanpercentile(bs, 97.5))


def main():
    OUT.mkdir(exist_ok=True)
    log = open(OUT / "stage2_log.txt", "w", encoding="utf-8")

    def say(*a):
        print(*a)
        print(*a, file=log, flush=True)

    L = tml_long()
    F = tml_features(L, needed_keys())
    d = pd.concat([kalshi_atp(F), kalshi_wta(), challenger(F)], ignore_index=True)
    d["y"] = d.y.astype(float)
    d.to_pickle(HERE / "cache/stage2_sample.pkl")
    say(f"stage-2 sample: {len(d)} events; by sample {d['sample'].value_counts().to_dict()}")
    say("active (feature differs between players):",
        {s: dict(played=int((g.x_played != 0).sum()), down=int((g.x_down != 0).sum()), accl=int((g.x_accl != 0).sum()))
         for s, g in d.groupby("sample")})

    prim = []
    kal = d[d["sample"].str.startswith("kalshi")]  # amendment: H1 can't be measured on Challenger
    prim.append(dict(test="H1 already played at the event (Kalshi ATP + WTA)", **pooled_test(kal, "x_played")))
    prim.append(dict(test="H2 letdown", **pooled_test(d, "x_down")))
    prim.append(dict(test="H3 acclimatised at altitude (Challenger >= 1000 m)",
                     **pooled_test(d[d.alt_venue.astype(bool)], "x_accl")))
    prim = pd.DataFrame(prim)
    prim["holm_pass"] = holm(prim.p.to_numpy())
    say("\n== STAGE 2 PRIMARY (Holm, alpha = 0.05 over 3)")
    say(prim.round(4).to_string(index=False))

    tr = pd.DataFrame(trade_kalshi(d[d["sample"].str.startswith("kalshi")]) +
                      trade_poly(d[d["sample"] == "poly_challenger"]))
    say("\n== TRADING (coefficients fixed from stage 1; profit in cents per contract)")
    say(tr.round(3).to_string(index=False))

    sec = []
    for s, g in d.groupby("sample"):
        for x in ["x_played", "x_down"]:
            sec.append(dict(check=f"{s} {x}", **pooled_test(g, x, B=1000)))
    early = d[d.p24.notna()]
    for x in ["x_played", "x_down"]:
        sec.append(dict(check=f"day before (T-24h) {x}", **pooled_test(early, x, price="p24", B=1000)))
    # overlap check: stage-1 'already played' on bookmaker data before 2025-06-01
    s1 = pd.read_pickle(HERE / "cache/sample.pkl")
    s1 = s1[(s1.date >= "2003-01-01") & (s1.date < "2025-06-01") & (s1.alt_venue == 0)].reset_index(drop=True)
    s1["lp"] = A.logit(s1.p.to_numpy())
    seen = pd.concat([s1[["edition", "id1", "date"]].set_axis(["edition", "id", "date"], axis=1),
                      s1[["edition", "id2", "date"]].set_axis(["edition", "id", "date"], axis=1)]).groupby(["edition", "id"]).date.min()
    for k in "12":
        first = pd.Series(list(zip(s1.edition, s1[f"id{k}"]))).map(seen).to_numpy()
        s1[f"played{k}"] = ((s1.date.to_numpy() > first) | (s1[f"entry{k}"] == "Q")).astype(float)
    sec.append(dict(check="stage-1 bookmaker data before 2025-06, < 1000 m: played", **A.test_one(s1, "oriented", "played")))
    sec = pd.DataFrame(sec)
    say("\n== SECONDARY (uncorrected)")
    say(sec.round(4).to_string(index=False))

    prim.to_csv(OUT / "stage2_primary.csv", index=False)
    tr.to_csv(OUT / "stage2_trading.csv", index=False)
    sec.to_csv(OUT / "stage2_secondary.csv", index=False)
    log.close()


if __name__ == "__main__":
    main()
