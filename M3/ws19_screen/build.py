"""Join the Kaggle odds to TennisMyLife and build the 12 pre-registered features (PROTOCOL.md).

    python M3/ws19_screen/venues.py        # first (geocoding, cached)
    python M3/ws19_screen/build.py         # -> cache/sample.pkl (pre-registered sample, 2003+)
    python M3/ws19_screen/build.py 2001    # -> cache/sample_2001.pkl (extension: 2001-02 with estimated dates)

Orientation: every oriented feature is f(Player_1) - f(Player_2), with y = 1 if Player_1 won.
History features use only earlier tournaments (TML, dated by tourney start) or earlier dates (odds).
"""
from pathlib import Path
import glob
import sys
import time

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / "cache"
sys.path.insert(0, str(ROOT / "M3/ws12_odds"))
from odds import _td_name  # noqa: E402
sys.path.insert(0, str(ROOT / "M1"))
from paris_forecast.tml import name_key  # noqa: E402

TOUR_LEVELS = {"G", "M", "A", "F", "O", "250", "500"}  # TML tour main draw (no Davis Cup "D")
BIG_SERVE = 0.10
SHRINK_K = 20
ALT = 1000


# ---------------------------------------------------------------- loading
FIRST_YEAR = 2003  # set from the command line; 2001 adds 2001-02 with estimated match dates


def load_tml():
    frames = []
    for f in glob.glob(str(ROOT / "data/tennismylife/raw/20*.csv")):
        name = Path(f).name
        if not name[:4].isdigit():
            continue
        kind = "quali" if "quali" in name else "chall" if "challenger" in name else "tour"
        d = pd.read_csv(f, low_memory=False)
        d["kind"] = kind
        frames.append(d)
    t = pd.concat(frames, ignore_index=True)
    t["start"] = pd.to_datetime(t.tourney_date.astype(int).astype(str), format="%Y%m%d")
    t = t[t.start >= f"{FIRST_YEAR - 1}-12-01"].reset_index(drop=True)
    return t


def load_odds():
    k = pd.read_csv(ROOT / "data/odds/raw/kaggle_atp_tennis.csv")
    k["date"] = pd.to_datetime(k.Date)
    k = k.reset_index(drop=True)
    return k


# ---------------------------------------------------------------- join
def _tml_keys(full):
    """'Roberto Bautista Agut' -> {('bautistaagut','r'), ('agut','r'), ('bautista','r')}: every run of
    surname tokens, spaces removed, so 'Bautista R.', 'Mpetshi G.' and 'O Connell C.' all match."""
    tok = name_key(full).split()
    if len(tok) < 2:
        return {("".join(tok), "")}
    return {("".join(tok[i:j]), tok[0][0]) for i in range(1, len(tok)) for j in range(i + 1, len(tok) + 1)}


def _odds_key(name):
    sur, ini = _td_name(name)
    return sur.replace(" ", ""), ini


def join(k, t):
    """odds row -> TML tour main-draw row: surname pair, date within [start - 3, start + 16], same winner.
    Candidates whose first initials agree are preferred; a mismatch (e.g. Oleksandr / Alexandr) is allowed."""
    tm = t[(t.kind == "tour") & t.tourney_level.astype(str).isin(TOUR_LEVELS)]
    idx = {}
    for i, w, l, s in zip(tm.index, tm.winner_name, tm.loser_name, tm.start.values):
        for sw, iw in _tml_keys(w):
            for sl, il in _tml_keys(l):
                idx.setdefault((sw, sl), []).append((i, iw, il, s))
    out = np.full(len(k), -1)
    for r in k[k.date >= f"{FIRST_YEAR}-01-01"].itertuples():
        loser = r.Player_2 if r.Winner == r.Player_1 else r.Player_1
        (ws, wi), (ls, li) = _odds_key(r.Winner), _odds_key(loser)
        best, score = -1, None
        for i, iw, il, s in idx.get((ws, ls), []):
            g = (np.datetime64(r.date, "ns") - s) / np.timedelta64(1, "D")
            if not -3 <= g <= 16:
                continue
            sc = (int(bool(wi and iw and wi != iw)) + int(bool(li and il and li != il)), g)
            if score is None or sc < score:
                best, score = i, sc
        out[r.Index] = best
    return out


# ---------------------------------------------------------------- helpers
class History:
    """per-player sorted (date, value) arrays with prefix sums / prefix minima, for as-of queries."""

    def __init__(self, pid, date, *vals, mode="sum"):
        d = pd.DataFrame({"pid": pid, "date": pd.to_datetime(date)})
        for j, v in enumerate(vals):
            d[f"v{j}"] = v
        d = d.dropna(subset=["pid"]).sort_values(["pid", "date"])
        self.g = {}
        for p, g in d.groupby("pid", sort=False):
            arr = [g[f"v{j}"].to_numpy(float) for j in range(len(vals))]
            acc = [np.minimum.accumulate(a) if mode == "min" else np.cumsum(a) for a in arr]
            self.g[p] = (g.date.values, acc)

    def upto(self, pid, date, inclusive=False):
        """accumulated values over records dated < date (<= if inclusive); None if none."""
        if pid not in self.g:
            return None
        dates, acc = self.g[pid]
        n = np.searchsorted(dates, np.datetime64(date, "ns"), side="right" if inclusive else "left")
        return None if n == 0 else [a[n - 1] for a in acc]


def player_rows(t):
    """TML long format: one row per (match, player), with venue and serve stats."""
    cols = dict(id="{}_id", name="{}_name", rank="{}_rank", hand="{}_hand", ioc="{}_ioc", entry="{}_entry")
    w = t[["tourney_id", "tourney_name", "start", "kind", "round", "indoor"] + [c.format("winner") for c in cols.values()]
          + ["w_ace", "w_svpt"]].copy()
    l = t[["tourney_id", "tourney_name", "start", "kind", "round", "indoor"] + [c.format("loser") for c in cols.values()]
          + ["l_ace", "l_svpt"]].copy()
    w.columns = l.columns = ["tourney_id", "tourney_name", "start", "kind", "round", "indoor"] + list(cols) + ["ace", "svpt"]
    return pd.concat([w, l], ignore_index=True)


# ---------------------------------------------------------------- features
def impute_dates(k, t):
    """Before 2003 the odds data carries only the tournament start date. Estimate each match's date as
    TML tournament start + the median offset for its draw size and round, learned on 2003-2010 rows
    (validated on 2003-04 from a 2005+ fit: 53 % exact, 94 % within 1 day, mean error 0.55 days)."""
    j = k[k.ti >= 0]
    tr = t.loc[j.ti]
    draw = pd.to_numeric(tr.draw_size, errors="coerce").to_numpy()
    dbk = np.select([draw >= 96, draw >= 48], [128, 56], 32)
    off = pd.DataFrame({"dbk": dbk, "Round": j.Round.to_numpy(), "start": tr.start.to_numpy(),
                        "off": (j.date.to_numpy() - tr.start.to_numpy()) / np.timedelta64(1, "D"),
                        "yr": j.date.dt.year.to_numpy()}, index=j.index)
    med = off[(off.yr >= 2003) & (off.yr <= 2010)].groupby(["dbk", "Round"]).off.median().round()
    old = off[off.yr < 2003]
    est = pd.Series(old.set_index(["dbk", "Round"]).index.map(med), index=old.index).fillna(off.off.median())
    k["date_estimated"] = False
    k.loc[old.index, "date"] = old.start + pd.to_timedelta(est, unit="D")
    k.loc[old.index, "date_estimated"] = True
    print(f"estimated match dates for {len(old)} rows before 2003")
    return k


def build():
    t, k = load_tml(), load_odds()
    v = pd.read_csv(CACHE / "venues.csv").set_index("tourney_name")
    t["elev"] = t.tourney_name.map(v.elevation)
    t0 = time.time()
    k["ti"] = join(k, t)
    if FIRST_YEAR < 2003:
        k = impute_dates(k, t)
    dup = k.ti.duplicated(keep=False) & (k.ti >= 0)
    print(f"dropping {dup.sum()} odds rows that share a TML match")
    k.loc[dup, "ti"] = -1
    n_in = (k.date >= f"{FIRST_YEAR}-01-01").sum()
    print(f"join: {(k.ti >= 0).sum()} of {n_in} odds rows {FIRST_YEAR}+ matched "
          f"({(k.ti >= 0).sum() / n_in:.1%}) in {time.time() - t0:.0f}s")

    # name -> id map from joined rows (for the 2000-2002 rank history that predates the join)
    j = k[k.ti >= 0].copy()
    tr = t.loc[j.ti]
    p1_won = (j.Winner == j.Player_1).to_numpy()
    for c in ["id", "hand", "ioc", "entry", "name"]:
        w, l = tr[f"winner_{c}"].to_numpy(), tr[f"loser_{c}"].to_numpy()
        j[f"{c}1"], j[f"{c}2"] = np.where(p1_won, w, l), np.where(p1_won, l, w)
    j["tourney_id"], j["tourney_name"], j["start"] = tr.tourney_id.values, tr.tourney_name.values, tr.start.values
    j["indoor"], j["elev"] = tr.indoor.values, tr.elev.values
    j["round_tml"] = tr["round"].values
    name2id = pd.concat([j[["Player_1", "id1"]].set_axis(["n", "id"], axis=1),
                         j[["Player_2", "id2"]].set_axis(["n", "id"], axis=1)]).groupby("n").id.agg(lambda s: s.mode().iat[0])

    ok = (j.Odd_1 > 1) & (j.Odd_2 > 1)
    j = j[ok].copy()
    i1, i2 = 1 / j.Odd_1, 1 / j.Odd_2
    j["p"] = i1 / (i1 + i2)
    j["y"] = p1_won[ok.to_numpy()].astype(float)
    j["edition"] = j.Tournament + " " + j.date.dt.year.astype(str)
    j = j.sort_values("date").reset_index(drop=True)
    print(f"sample with odds: {len(j)}")
    P = player_rows(t)

    # 1. goal just reached: first time ranked <= 100 / 50 / 10 within the last 28 days (history from 2000)
    rk = pd.concat([
        P[["id", "start", "rank"]].rename(columns={"start": "date"}),
        k.assign(id=k.Player_1.map(name2id))[["id", "date", "Rank_1"]].rename(columns={"Rank_1": "rank"}),
        k.assign(id=k.Player_2.map(name2id))[["id", "date", "Rank_2"]].rename(columns={"Rank_2": "rank"}),
    ])
    rk["rank"] = pd.to_numeric(rk["rank"], errors="coerce")
    rk = rk[(rk["rank"] > 0) & rk.id.notna()]
    H = History(rk.id, rk.date, rk["rank"], mode="min")
    first_seen = rk.groupby("id").date.min()

    def milestone(pid, date, rank_now):
        before = H.upto(pid, date - pd.Timedelta(days=28))
        before = before[0] if before else np.inf
        recent = H.upto(pid, date, inclusive=True)
        now = min(recent[0] if recent else np.inf, rank_now if rank_now > 0 else np.inf)
        if first_seen.get(pid, date) > date - pd.Timedelta(days=730):
            return 0.0  # need two years of history to call it a first
        return float(any(now <= T < before for T in (100, 50, 10)))

    # 2. chasing a Slam entry cutoff: rank 90-130, match 6-12 weeks before a Slam start
    slam_starts = np.sort(k[k.Series == "Grand Slam"].groupby(["Tournament", k.date.dt.year]).date.min().values)

    def chasing(date, rank_now):
        if not 90 <= rank_now <= 130:
            return 0.0
        dd = (slam_starts - np.datetime64(date, "ns")) / np.timedelta64(1, "D")
        return float(((dd > 42) & (dd <= 84)).any())

    # 3. layoff rust: tournament starts per player across all TML levels
    starts = P.dropna(subset=["id"]).groupby("id").start.apply(lambda s: np.sort(s.unique()))

    def layoff(pid, start, rank_now):
        if not 0 < rank_now <= 150 or pid not in starts.index:
            return 0.0
        s = starts[pid]
        s = s[s <= np.datetime64(start, "ns")]
        # this tournament (index n) or the one before it is a return, and the return started <= 21 days ago
        n = len(s) - 1
        for i in (n, n - 1):
            if i < 1 or (np.datetime64(start, "ns") - s[i]) / np.timedelta64(1, "D") > 21:
                continue
            gap = (s[i] - s[i - 1]) / np.timedelta64(1, "D") - 7
            if gap >= (100 if pd.Timestamp(s[i]).month == 1 else 60):
                return 1.0
        return 0.0

    # 5b. ace rate over previous 365 days (earlier tournaments only)
    Pa = P.dropna(subset=["id", "ace", "svpt"])
    A = History(Pa.id, Pa.start, Pa.ace, Pa.svpt)

    def ace_rate(pid, start):
        now = A.upto(pid, start)
        then = A.upto(pid, start - pd.Timedelta(days=365))
        if now is None:
            return np.nan
        ace, sv = now[0] - (then[0] if then else 0), now[1] - (then[1] if then else 0)
        return ace / sv if sv >= 200 else np.nan

    # 8b. altitude: player's TML tournaments at >= ALT m (to check the previous 14 days)
    alt_starts = P[P.tourney_name.map(v.elevation).fillna(0) >= ALT].dropna(subset=["id"]).groupby("id").start.apply(
        lambda s: np.sort(s.unique()))

    rows = []
    for r in j.itertuples():
        f = {}
        for s in ("1", "2"):
            pid, rank_now = getattr(r, f"id{s}"), getattr(r, f"Rank_{s}")
            f[f"mile{s}"] = milestone(pid, r.date, rank_now) if r.date.year >= 2005 else 0.0
            f[f"chase{s}"] = chasing(r.date, rank_now)
            f[f"lay{s}"] = layoff(pid, r.start, rank_now)
            f[f"ace{s}"] = ace_rate(pid, r.start)
        rows.append(f)
    j = pd.concat([j, pd.DataFrame(rows)], axis=1)
    print(f"per-player features done ({time.time() - t0:.0f}s)")

    # 5a/5b matchup residuals and 7 letdown: one pass over dates, using strictly earlier dates
    j["lefty1"], j["lefty2"] = (j.hand1 == "L").astype(float), (j.hand2 == "L").astype(float)
    j["bigsv1"], j["bigsv2"] = (j.ace1 >= BIG_SERVE).astype(float), (j.ace2 >= BIG_SERVE).astype(float)
    acc = {}      # (pid, type) -> [sum resid, n]
    last = {}     # pid -> (date, won, price, was_final)
    feat = {c: np.zeros(len(j)) for c in ["resL1", "resL2", "resB1", "resB2", "down1", "down2"]}
    for _, g in j.groupby("date", sort=True):
        for i in g.index:
            r = j.loc[i]
            for s, o in (("1", "2"), ("2", "1")):
                pid = r[f"id{s}"]
                if r[f"lefty{o}"] == 1:
                    a = acc.get((pid, "L"), [0.0, 0])
                    feat[f"resL{s}"][i] = a[0] / (a[1] + SHRINK_K)
                if r[f"bigsv{o}"] == 1:
                    a = acc.get((pid, "B"), [0.0, 0])
                    feat[f"resB{s}"][i] = a[0] / (a[1] + SHRINK_K)
                lp = last.get(pid)
                if lp:
                    days = (r.date - lp[0]).days
                    feat[f"down{s}"][i] = float((lp[1] and lp[2] <= 0.30 and days <= 10) or (lp[1] and lp[3] and days <= 8))
        for i in g.index:  # update after the whole day
            r = j.loc[i]
            for s, o in (("1", "2"), ("2", "1")):
                pid = r[f"id{s}"]
                ps = r.p if s == "1" else 1 - r.p
                ys = r.y if s == "1" else 1 - r.y
                for typ, flag in (("L", r[f"lefty{o}"]), ("B", r[f"bigsv{o}"])):
                    if flag == 1:
                        a = acc.setdefault((pid, typ), [0.0, 0])
                        a[0] += ys - ps
                        a[1] += 1
                last[pid] = (r.date, ys == 1, ps, r.Round == "The Final")
    for c, a in feat.items():
        j[c] = a
    print(f"sequential features done ({time.time() - t0:.0f}s)")

    # 8b acclimatised: earlier match at this event (incl. qualifying) or a >= ALT m tournament in the previous 14 days
    j["alt_venue"] = (j.elev.fillna(0) >= ALT).astype(float)
    seen = pd.concat([j[["edition", "id1", "date"]].set_axis(["edition", "id", "date"], axis=1),
                      j[["edition", "id2", "date"]].set_axis(["edition", "id", "date"], axis=1)])
    seen = seen.groupby(["edition", "id"]).date.min()
    for s in ("1", "2"):
        first = pd.Series(list(zip(j.edition, j[f"id{s}"]))).map(seen).to_numpy()
        earlier = j.date.to_numpy() > first
        prev_alt = np.array([pid in alt_starts.index and bool(((alt_starts[pid] < np.datetime64(st, "ns")) &
                             ((np.datetime64(st, "ns") - alt_starts[pid]) / np.timedelta64(1, "D") <= 14)).any())
                             for pid, st in zip(j[f"id{s}"], j.start)])
        j[f"accl{s}"] = (j.alt_venue == 1) & (earlier | (j[f"entry{s}"] == "Q") | prev_alt)
        j[f"accl{s}"] = j[f"accl{s}"].astype(float)

    # 4. entry, 6. compatriots
    for s in ("1", "2"):
        j[f"q{s}"] = (j[f"entry{s}"] == "Q").astype(float)
        j[f"ll{s}"] = (j[f"entry{s}"] == "LL").astype(float)
    j["compat"] = ((j.ioc1 == j.ioc2) & j.ioc1.notna()).astype(float)
    j["outdoor"] = (j.indoor.astype(str) == "O").astype(float)
    j.to_pickle(CACHE / ("sample_nopm.pkl" if FIRST_YEAR == 2003 else f"sample_nopm_{FIRST_YEAR}.pkl"))
    return j


# ---------------------------------------------------------------- 9. air quality
def add_pm25(j):
    v = pd.read_csv(CACHE / "venues.csv").set_index("tourney_name")
    sub = j[(j.date >= "2022-08-01") & (j.outdoor == 1)]
    ed = sub.groupby(["tourney_name", "edition"]).date.agg(["min", "max"]).reset_index()
    pm = {}
    cdir = CACHE / "pm25"
    cdir.mkdir(exist_ok=True)
    for e in ed.itertuples():
        f = cdir / f"{e.edition.replace(' ', '_').replace('/', '_')}.csv"
        if not f.exists():
            lat, lon = v.loc[e.tourney_name, "lat"], v.loc[e.tourney_name, "lon"]
            for attempt in range(5):
                try:
                    r = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", timeout=60, params=dict(
                        latitude=lat, longitude=lon, start_date=e.min.date().isoformat(),
                        end_date=e.max.date().isoformat(), hourly="pm2_5", timezone="auto"))
                    r.raise_for_status()
                    break
                except requests.RequestException:
                    if attempt == 4:
                        raise
                    time.sleep(5 * (attempt + 1))
            pd.DataFrame(r.json()["hourly"]).to_csv(f, index=False)
            time.sleep(0.2)
        h = pd.read_csv(f, parse_dates=["time"])
        h = h[h.time.dt.hour.between(10, 20)]
        for dte, val in h.groupby(h.time.dt.normalize()).pm2_5.mean().items():
            pm[(e.edition, dte)] = val
    j["pm25"] = [pm.get((e, d), np.nan) if (o == 1 and d >= pd.Timestamp("2022-08-01")) else np.nan
                 for e, d, o in zip(j.edition, j.date, j.outdoor)]
    return j


if __name__ == "__main__":
    if len(sys.argv) > 1:
        FIRST_YEAR = int(sys.argv[1])
    j = build()
    j = add_pm25(j)
    j.to_pickle(CACHE / ("sample.pkl" if FIRST_YEAR == 2003 else f"sample_{FIRST_YEAR}.pkl"))
    feats = ["mile", "chase", "lay", "q", "ll", "accl", "down"]
    print(pd.Series({f: int((j[f + "1"] + j[f + "2"] > 0).sum()) for f in feats}).to_string())
    print("lefty-opp matches:", int(((j.lefty1 + j.lefty2) > 0).sum()), "| big-server-opp:",
          int(((j.bigsv1 + j.bigsv2) > 0).sum()), "| compatriots:", int(j.compat.sum()),
          "| altitude venue:", int(j.alt_venue.sum()), "| pm25 rows:", int(j.pm25.notna().sum()))
