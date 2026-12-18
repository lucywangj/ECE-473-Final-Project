"""Signals and Kalshi mids at H = T - 24 h for ws3's event set (see README: pre-registered rules).

* regex news: ws1's linker and extractor with the cutoff moved from T to H
  (H - 7 d <= published <= H - 60 min, modified <= H)
* LLM pilot: ws1's blinded extractions, kept only if every article in the item passes the news rule at H
* Bluesky: ws4's strict-filtered posts with created and indexed in [T - 48 h, H - 60 min]
* mids at T - 24 h, T - 6 h, T (valid book, spread <= 10c, quote age <= 120 min)

Output: M3/ws6_early_news/results/events_h24.csv.gz, coverage.csv
Run from the repo root:  .venv/bin/python M3/ws6_early_news/signals.py
"""
from __future__ import annotations

import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "M3/ws1_news"))
from extract_regex import extract  # noqa: E402
from link_news import name_patterns, norm, sentences  # noqa: E402

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
H_OFF = pd.Timedelta(hours=24)
BUF = pd.Timedelta(minutes=60)
WINDOW = pd.Timedelta(days=7)
REGEX_SIG = ["n_art", "injury", "withdrawal", "fatigue", "pos_form", "neg_form", "coaching"]
LLM_SIG = ["injury", "withdrawal", "fatigue", "form"]
# ws4's injury keyword list (copied: ws4/analyze.py runs its analysis at import)
INJ = re.compile(
    r"injur|lesi[oó]n|lesionad|infortun|blessure|bless[eé]|verletz|withdr[ae]w|pull(?:s|ed)? out|"
    r"forfait|forfeit|walkover|w/o\b|ritir|abandon|physio|medical time|\bmto\b|in pain|\bpain\b|"
    r"\bill\b|illness|sick|blister|wrist|ankle|knee|hamstring|abdominal|\bback (?:problem|issue|spasm)|"
    r"shoulder|strapp|taped|fitness (?:doubt|concern)|doubtful|cramp", re.I)


def load_events():
    with open(ROOT / "M3/ws3_mm/cache/events.pkl", "rb") as f:
        df, _, _ = pickle.load(f)
    df = df.copy()
    df["H"] = df["T"] - H_OFF
    return df


def mids(df):
    candles = pd.read_pickle(ROOT / "M3/cache/candles_by_ticker.pkl")
    out = {k: [] for k in ("m24", "s24", "m6", "mT")}
    for r in df.itertuples(index=False):
        g = candles.get(r.ticker)
        for lab, h in (("m24", 24), ("m6", 6), ("mT", 0)):
            m, s = np.nan, np.nan
            if g is not None:
                t = r.T - pd.Timedelta(hours=h)
                q = g[(g.t <= t) & (g.t > t - pd.Timedelta(minutes=120))]
                q = q[(q.yes_bid_close >= 0.01) & (q.yes_ask_close <= 0.99) & (q.yes_ask_close > q.yes_bid_close)
                      & (q.yes_ask_close - q.yes_bid_close <= 0.10 + 1e-9)]
                if len(q):
                    m = 0.5 * (q.yes_bid_close.iloc[-1] + q.yes_ask_close.iloc[-1])
                    s = q.yes_ask_close.iloc[-1] - q.yes_bid_close.iloc[-1]
            out[lab].append(m)
            if lab == "m24":
                out["s24"].append(s)
    for k, v in out.items():
        df[k] = v
    return df


def regex_signals(df):
    art = pd.read_pickle(ROOT / "data/news/articles.pkl")
    art["ntitle"], art["ntext"] = art.title.map(norm), art.text.map(norm)
    pats = name_patterns(df)
    pub = art.published.values
    rows = []
    for r in df.itertuples(index=False):
        lo, hi = np.datetime64(r.H - WINDOW), np.datetime64(r.H - BUF)
        cand = art[(pub >= lo) & (pub <= hi) & (art.modified.values <= np.datetime64(r.H))]
        for side, name in (("yes", r.player), ("no", r.opponent)):
            pat = pats[name]
            for a in cand.itertuples(index=False):
                if not (pat.search(a.ntitle) or pat.search(a.ntext)):
                    continue
                sents = sentences(a.text)
                hit = [i for i, s in enumerate(sents) if pat.search(norm(s))]
                keep = sorted({j for i in hit for j in (i, i + 1) if j < len(sents)})
                snip = " ".join(sents[j] for j in keep)[:4000]
                assert a.published <= r.H - BUF and a.modified <= r.H
                rows.append(dict(event_ticker=r.event_ticker, side=side, art_id=a.id, **extract(snip)))
    sn = pd.DataFrame(rows)
    agg = sn.groupby(["event_ticker", "side"]).agg(
        n_art=("art_id", "nunique"), injury=("injury", "max"), withdrawal=("withdrawal", "max"),
        fatigue=("fatigue", "max"), pos_form=("pos_form", "sum"), neg_form=("neg_form", "sum"),
        coaching=("coaching", "max")).reset_index()
    for c in ("n_art", "pos_form", "neg_form"):
        agg[c] = np.log1p(agg[c])  # as ws1
    w = agg.pivot(index="event_ticker", columns="side")
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    out = pd.DataFrame(index=df.event_ticker)
    for s in REGEX_SIG:
        y = w.get(f"{s}_yes", pd.Series(dtype=float)).reindex(out.index).fillna(0.0)
        n = w.get(f"{s}_no", pd.Series(dtype=float)).reindex(out.index).fillna(0.0)
        out[f"d_{s}"] = (y - n).values
    sides = sn.groupby("event_ticker").side.nunique()
    out["news_any"] = out.index.isin(sides.index)
    out["news_both"] = out.index.isin(sides[sides == 2].index)
    return out.reset_index()


def llm_signals(df):
    ex = pd.read_csv(ROOT / "M3/ws1_news/results/llm_extractions.csv")
    key = pd.read_csv(ROOT / "data/news/llm_pilot/key.csv", parse_dates=["published"])
    art = pd.read_pickle(ROOT / "data/news/articles.pkl")[["link", "modified"]].drop_duplicates("link")
    key = key.merge(art, on="link", how="left")
    Hm = df.set_index("event_ticker").H
    key["H"] = key.event_ticker.map(Hm)
    key = key[key.H.notna()]
    key["ok"] = (key.published <= key.H - BUF) & (key.modified <= key.H)
    item_ok = key.groupby("item").ok.all()
    ex = ex[ex.item.isin(item_ok[item_ok].index)]
    out = pd.DataFrame(index=df.event_ticker)
    pilot_events = set(key.event_ticker)
    for s in LLM_SIG:
        for side in ("yes", "no"):
            m = ex[ex.side == side].set_index("event_ticker")[s]
            out[f"llm_{s}_{side}"] = out.index.map(m).astype(float)
    for s in LLM_SIG:
        out[f"llm_d_{s}"] = out[f"llm_{s}_yes"].fillna(0) - out[f"llm_{s}_no"].fillna(0)
    out["llm_d_score"] = out.llm_d_form - out.llm_d_injury - out.llm_d_fatigue - out.llm_d_withdrawal
    out["llm_items_ok"] = out[[f"llm_injury_yes", "llm_injury_no"]].notna().sum(axis=1)
    out["in_llm_pilot"] = out.index.isin(pilot_events)
    return out[["llm_d_score", "llm_items_ok", "in_llm_pilot"]].reset_index()


def bluesky_signals(df):
    p = pd.read_pickle(ROOT / "data/bluesky/posts_strict.pkl")
    Hm = df.set_index("event_ticker")
    p = p[p.event_ticker.isin(Hm.index)].copy()
    p["H"] = p.event_ticker.map(Hm.H)
    lo = p.event_ticker.map(Hm["T"]) - pd.Timedelta(hours=48)
    p = p[(p.created >= lo) & (p.indexed >= lo) & (p.created <= p.H - BUF) & (p.indexed <= p.H - BUF)]
    p["inj"] = p.text.str.contains(INJ)
    out = pd.DataFrame(index=df.event_ticker)
    for name, q in (("all", p), ("inj", p[p.inj])):
        c = q.groupby(["event_ticker", "side"]).size().unstack(fill_value=0).reindex(
            index=out.index, columns=["yes", "no"], fill_value=0)
        out[f"d_bsky_{name}"] = (np.log1p(c.yes) - np.log1p(c.no)).values
        out[f"n_bsky_{name}"] = (c.yes + c.no).values
    return out.reset_index()


def main():
    df = load_events()
    df = mids(df)
    df = df.merge(regex_signals(df), on="event_ticker", how="left")
    df = df.merge(bluesky_signals(df), on="event_ticker", how="left")
    df = df.merge(llm_signals(df), on="event_ticker", how="left")
    keep = ["event_ticker", "ticker", "settle", "T", "H", "period", "month", "y", "p_ensemble", "mid",
            "m24", "s24", "m6", "mT", "liq_tercile"] + [c for c in df.columns if c.startswith(("d_", "n_bsky", "news_", "llm_"))] \
        + ["in_llm_pilot"]
    if "month" not in df:
        df["month"] = df.settle.dt.to_period("M").astype(str)
    df[[c for c in dict.fromkeys(keep) if c in df]].to_csv(OUT / "events_h24.csv.gz", index=False)

    cov = []
    for per in ("train", "test", "all"):
        g = df if per == "all" else df[df.period == per]
        cov.append(dict(period=per, events=len(g), valid_mid_T24=int(g.m24.notna().sum()),
                        valid_mid_T24_and_T6=int((g.m24.notna() & g.m6.notna()).sum()),
                        news_any=int(g.news_any.sum()), news_both_sides=int(g.news_both.sum()),
                        bsky_any=int((g.n_bsky_all > 0).sum()), bsky_injury_any=int((g.n_bsky_inj > 0).sum()),
                        llm_pilot_events=int(g.in_llm_pilot.sum()),
                        llm_items_usable_at_H=int(g.llm_items_ok.sum())))
    cov = pd.DataFrame(cov)
    cov.to_csv(OUT / "coverage.csv", index=False)
    print(cov.to_string(index=False))


if __name__ == "__main__":
    main()
