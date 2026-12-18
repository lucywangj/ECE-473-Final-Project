"""Workstream 4: does Bluesky chatter carry information Kalshi hasn't priced, and can a
market maker use it?

Inputs: data/bluesky/posts.pkl (collect.py), M3/cache/preds.pkl, M3/cache/candles_by_ticker.pkl,
M3/ws3_mm/cache/events.pkl (ws3 run_grid.py: events, stack coefficients, prepared tape arrays).

A. Signals at T: post counts, attention share, injury/withdrawal keyword posts.
   Residual test y ~ logit(mid_T) + signal (Bonferroni); rolling market+signals stacking.
B. Speed: after the first injury-keyword post about a player, does Kalshi's mid move against
   that player (30 min, 2 h, to T)? Compared with placebo times drawn uniformly from the
   same event's window.
C. Market making: ws3's training-selected strategies, plus "pull both quotes for N minutes
   after an injury-keyword post" (and after a burst of posts). N is chosen on the training
   period; test-period effects are reported with paired bootstrap CIs, and against a placebo
   that shifts every post to a random time in the same window.
"""
from __future__ import annotations

from pathlib import Path
import pickle
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3"))
sys.path.insert(0, str(ROOT / "M3/ws3_mm"))
from kalshi_bench import evaluate as ev  # noqa: E402
import mmsim as M  # noqa: E402

OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "results"
OUT.mkdir(exist_ok=True)
pd.set_option("display.width", 220, "display.max_columns", 30)

INJ = re.compile(
    r"injur|lesi[oó]n|lesionad|infortun|blessure|bless[eé]|verletz|withdr[ae]w|pull(?:s|ed)? out|"
    r"forfait|forfeit|walkover|w/o\b|ritir|abandon|physio|medical time|\bmto\b|in pain|\bpain\b|"
    r"\bill\b|illness|sick|blister|wrist|ankle|knee|hamstring|abdominal|\bback (?:problem|issue|spasm)|"
    r"shoulder|strapp|taped|fitness (?:doubt|concern)|doubtful|cramp", re.I)

# ------------------------------------------------------------------ load
posts = pd.read_pickle(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/bluesky/posts.pkl")
posts["inj"] = posts.text.str.contains(INJ)
df = pd.read_pickle(ROOT / "M3/cache/preds.pkl")
ok = (df.bid >= 0.01) & (df.ask <= 0.99) & (df.spread > 0) & (df.spread <= 0.10) & (df.quote_age_min <= 120)
df = df[ok].reset_index(drop=True)
df["month"] = df.settle.dt.to_period("M").astype(str)
df["p_market"] = df.mid
print(f"events {len(df)}; posts {len(posts)} on {posts.event_ticker.nunique()} events; "
      f"injury-keyword posts {int(posts.inj.sum())} on {posts[posts.inj].event_ticker.nunique()} events")

# ------------------------------------------------------------------ A. signals at T
def side_counts(p, mask=None, since=None):
    q = p if mask is None else p[mask]
    if since is not None:
        q = q[q.ts >= q["T"] - pd.Timedelta(hours=since)]
    c = q.groupby(["event_ticker", "side"]).size().unstack(fill_value=0)
    return c.reindex(columns=["yes", "no"], fill_value=0)


feat = pd.DataFrame(index=df.event_ticker)
for name, (mask, since) in {"all48": (None, None), "all6": (None, 7), "inj48": (posts.inj, None),
                             "inj6": (posts.inj, 7)}.items():
    c = side_counts(posts, mask, since).reindex(feat.index, fill_value=0)
    feat[f"d_{name}"] = np.log1p(c.yes) - np.log1p(c.no)      # attention / injury talk, YES minus NO
    feat[f"n_{name}"] = c.yes + c.no
df = df.join(feat, on="event_ticker")
SIG = ["d_all48", "d_all6", "d_inj48", "d_inj6"]
cov = pd.DataFrame(dict(events=[len(df)], any_post=[(df.n_all48 > 0).sum()],
                        any_injury_post=[(df.n_inj48 > 0).sum()],
                        median_posts=[df.n_all48.median()]))
cov.to_csv(OUT / "coverage.csv", index=False)
print("\n== Coverage ==\n", cov)

base_X = ev.logit(df.p_market)[:, None]
base = LogisticRegression(C=np.inf).fit(base_X, df.y)
ll0 = -ev.logloss(base.predict_proba(base_X)[:, 1], df.y).sum()
rows = []
for s in SIG:
    x = df[s].values
    x = (x - x.mean()) / (x.std() + 1e-12)
    X = np.c_[ev.logit(df.p_market), x]
    lr = LogisticRegression(C=np.inf).fit(X, df.y)
    st = 2 * (-ev.logloss(lr.predict_proba(X)[:, 1], df.y).sum() - ll0)
    rows.append(dict(signal=s, coef_per_sd=lr.coef_[0][1], lr_stat=st, p_value=chi2.sf(st, 1)))
rt = pd.DataFrame(rows)
rt["bonferroni_sig"] = rt.p_value < 0.05 / len(rt)
rt.to_csv(OUT / "residual_tests.csv", index=False)
print("\n== Does a Bluesky signal explain the market's error at T? (in-sample) ==\n", rt.round(4))

# rolling stack: market + signals, fit on earlier months only
pred = pd.Series(np.nan, index=df.index)
for m in sorted(df.month.unique()):
    tr, te = df[df.month < m], df[df.month == m]
    if len(tr) < 600:
        continue
    cols = lambda d: np.c_[ev.logit(d.p_market), d[SIG].values]
    lr = LogisticRegression(C=1.0).fit(cols(tr), tr.y)
    pred[te.index] = lr.predict_proba(cols(te))[:, 1]
h = pred.notna()
d_ll = ev.logloss(pred[h], df.y[h]) - ev.logloss(df.p_market[h], df.y[h])
m_, lo, hi = ev.boot_ci(d_ll.values)
stack = pd.DataFrame([dict(n=int(h.sum()), dlogloss_vs_market=m_, ci_lo=lo, ci_hi=hi)])
stack.to_csv(OUT / "stack_scores.csv", index=False)
print("\n== Market + Bluesky signals, walk-forward (Δ log-loss vs market) ==\n", stack.round(4))

# ------------------------------------------------------------------ B. speed / lead test
candles = pd.read_pickle(ROOT / "M3/cache/candles_by_ticker.pkl")
tick = df.set_index("event_ticker")[["ticker", "T", "y"]]


def mid_at(g, t):
    q = g[(g.t <= t) & (g.t > t - pd.Timedelta(minutes=30))]
    q = q[(q.yes_bid_close >= 0.01) & (q.yes_ask_close <= 0.99) & (q.yes_ask_close > q.yes_bid_close)]
    return np.nan if q.empty else 0.5 * (q.yes_bid_close.iloc[-1] + q.yes_ask_close.iloc[-1])


rng = np.random.default_rng(0)
first = posts[posts.inj & posts.event_ticker.isin(tick.index)].sort_values("ts").groupby(["event_ticker", "side"]).head(1)
lead = []
for r in first.itertuples(index=False):
    tk, T = tick.loc[r.event_ticker, "ticker"], tick.loc[r.event_ticker, "T"]
    g = candles.get(tk)
    if g is None:
        continue
    sgn = -1.0 if r.side == "yes" else 1.0   # positive = moved AGAINST the flagged player
    lo_, hi_ = T - pd.Timedelta(hours=48), T - pd.Timedelta(minutes=60)
    for kind, t0 in (("post", r.ts), ("placebo", lo_ + (hi_ - lo_) * rng.random())):
        m0 = mid_at(g, t0)
        if np.isnan(m0):
            continue
        rec = dict(event=r.event_ticker, side=r.side, kind=kind)
        for lab, dt in (("30m", pd.Timedelta(minutes=30)), ("2h", pd.Timedelta(hours=2))):
            t1 = min(t0 + dt, T)
            m1 = mid_at(g, t1)
            rec[lab] = sgn * (m1 - m0) if not np.isnan(m1) else np.nan
        mT = mid_at(g, T)
        rec["toT"] = sgn * (mT - m0) if not np.isnan(mT) else np.nan
        lead.append(rec)
lead = pd.DataFrame(lead)
lt = []
for col in ("30m", "2h", "toT"):
    for kind in ("post", "placebo"):
        x = lead[lead.kind == kind][col].dropna().values
        if len(x) > 5:
            m_, lo, hi = ev.boot_ci(x)
            lt.append(dict(horizon=col, at=kind, n=len(x), mean_move_against_flagged=m_, ci_lo=lo, ci_hi=hi))
lt = pd.DataFrame(lt)
lt.to_csv(OUT / "lead_test.csv", index=False)
print("\n== After the first injury-keyword post: Kalshi mid move against the flagged player ==\n", lt.round(4))

# ------------------------------------------------------------------ C. market making
with open(ROOT / "M3/ws3_mm/cache/events.pkl", "rb") as f:
    edf, coef, prep = pickle.load(f)
edf = edf.set_index("event_ticker")
sel = pd.read_csv(ROOT / "M3/ws3_mm/results/selected_strategies.csv")
grid = {s["name"]: s for s in M.strategy_grid()}
BASE = {w: {lab: grid[sel[(sel.window == w) & (sel.label == lab)].strategy.iloc[0]]
            for lab in ("a_baseline_mid", "b_model_filter")} for w in ("early", "late")}

post_times = {k: g.ts.values.astype("datetime64[ns]") for k, g in posts.groupby("event_ticker")}
inj_times = {k: g.ts.values.astype("datetime64[ns]") for k, g in posts[posts.inj].groupby("event_ticker")}


def news_mask(t, times, n_min, burst=0):
    """Rows whose quoting minute starts within n_min minutes after a post (post strictly before
    the minute's quote time t - 1min). burst>0: require >= burst posts in the 30 min before."""
    if times is None or len(times) == 0:
        return np.zeros(len(t), bool)
    times = np.sort(times)
    qt = t - np.timedelta64(1, "m")                       # quote decided at end of previous minute
    k = np.searchsorted(times, qt, side="right")          # posts with ts <= qt
    if burst:
        k0 = np.searchsorted(times, qt - np.timedelta64(30, "m"), side="right")
        return (k - k0) >= burst
    last = np.where(k > 0, times[np.maximum(k - 1, 0)], np.datetime64("NaT"))
    return (k > 0) & ((qt - last) <= np.timedelta64(n_min, "m"))


def placebo_times(times, T, rng):
    if times is None or len(times) == 0:
        return times
    lo_, hi_ = T - np.timedelta64(48, "h"), T - np.timedelta64(60, "m")
    span = (hi_ - lo_) / np.timedelta64(1, "s")
    return lo_ + (rng.random(len(times)) * span).astype("timedelta64[s]")


VARIANTS = [("none", None, 0, 0)] + [(f"inj_pull{n}", "inj", n, 0) for n in (15, 60, 180)] + \
           [(f"burst{b}_pull", "all", 0, b) for b in (3, 10)]
rows = []
rng = np.random.default_rng(1)
for ev_id, r in edf.iterrows():
    for w in ("early", "late"):
        e = prep.get((ev_id, w))
        if e is None or e["n"] == 0:
            continue
        T = e["T"]
        src = {"inj": inj_times.get(ev_id), "all": post_times.get(ev_id)}
        plc = {k: placebo_times(v, T, rng) for k, v in src.items()}
        for lab, s in BASE[w].items():
            fair, hb0, ha0 = M.quote_params(e, r, s)
            for vname, kind, n_min, burst in VARIANTS:
                for real in (True, False):
                    if kind is None and not real:
                        continue
                    hb, ha = hb0.copy(), ha0.copy()
                    if kind is not None:
                        times = (src if real else plc)[kind]
                        mask = news_mask(e["t"], times, n_min, burst)
                        hb[mask] = np.inf
                        ha[mask] = np.inf
                    fills = M.simulate(e, fair, hb, ha, skew=s["skew"], max_inv=s["max_inv"])
                    o, _ = M.summarize(e, fills, r["y"])
                    rows.append(dict(event=ev_id, period=r["period"], window=w, base=lab,
                                     variant=vname if real else vname + "_placebo", pnl=o["pnl"],
                                     fills=o["n_fills"]))
mm = pd.DataFrame(rows)
mm.to_csv(OUT / "mm_per_event.csv.gz", index=False)

res = []
for (w, lab, per), g in mm.groupby(["window", "base", "period"]):
    piv = g.pivot_table(index="event", columns="variant", values="pnl")
    for v in piv.columns:
        if v == "none":
            continue
        d = (piv[v] - piv["none"]).dropna().values
        m_, lo, hi = ev.boot_ci(d)
        res.append(dict(window=w, base=lab, period=per, variant=v, n=len(d), gain_vs_no_news=m_,
                        ci_lo=lo, ci_hi=hi, share_events_changed=(np.abs(d) > 1e-9).mean()))
res = pd.DataFrame(res)
res.to_csv(OUT / "mm_news_effects.csv", index=False)
# pick the best real variant per (window, base) on TRAIN, report it (and its placebo) on TEST
pick = (res[(res.period == "train") & ~res.variant.str.endswith("placebo")]
        .sort_values("gain_vs_no_news").groupby(["window", "base"]).tail(1)[["window", "base", "variant"]])
head = []
for p in pick.itertuples(index=False):
    for v in (p.variant, p.variant + "_placebo"):
        head.append(res[(res.window == p.window) & (res.base == p.base) & (res.period == "test") & (res.variant == v)])
head = pd.concat(head)
head.to_csv(OUT / "mm_headline.csv", index=False)
print("\n== Market making: news-pull variants, all (gain in $/event vs same strategy without news) ==")
print(res.sort_values(["window", "base", "period", "variant"]).round(3).to_string(index=False))
print("\n== Headline: variant chosen on train, test period, with placebo ==\n", head.round(3).to_string(index=False))
