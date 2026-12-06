"""Link news articles to Kalshi events, keeping only text published strictly before T.

For every event in the valid-book evaluation set and each of its two players we collect
the sentences that mention the player from articles with

    T - 7 days  <=  published  <=  T - CUTOFF_BUFFER          (publish time, UTC)
    modified <= T                                              (strict: no later edits)

`CUTOFF_BUFFER` (60 min) adds margin in case T is late (T = settle - TML duration - 15 min).
Output: data/news/snippets.pkl (one row per event x side x article) and
M3/ws1_news/results/coverage.csv.

Run from the repo root:  .venv/bin/python M3/ws1_news/link_news.py
"""
from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NEWS = ROOT / "data/news"
OUT = ROOT / "M3/ws1_news/results"
CUTOFF_BUFFER = pd.Timedelta(minutes=60)
WINDOW = pd.Timedelta(days=7)
CLEAN_FROM = pd.Timestamp("2026-07-01")  # after the extractor's (Claude's) knowledge cutoff


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s.replace("-", " ")).strip().lower()


QUOTE_COLS = ["bid", "ask", "quote_age_min", "vol_24h_pre", "path_inplay30", "path_pre30", "vol_total"]
REFILL = NEWS / "requotes_missing.pkl"


def refill_quotes(df: pd.DataFrame) -> pd.DataFrame:
    """M3/cache/preds.pkl lacks bid/ask from ~2026-09-29 on (Kalshi API field change, since fixed
    in data/kalshi/processed/candles.csv.gz). Recompute the pre-match quote at the same T with
    the unchanged M3 function kalshi.prematch_quotes on the rebuilt candles; cached in data/news/."""
    sys.path.insert(0, str(ROOT / "M3"))
    from kalshi_bench import kalshi
    miss = df.bid.isna() & (df.settle >= "2026-09-01")
    if REFILL.exists():
        q = pd.read_pickle(REFILL)
    else:
        sub = df[miss].copy()
        candles = kalshi.load_candles(sub.ticker)
        q = kalshi.prematch_quotes(sub.drop(columns=QUOTE_COLS + ["mid", "spread", "T"]), candles)
        q = q[["event_ticker", "T"] + QUOTE_COLS + ["mid", "spread"]]
        q.to_pickle(REFILL)
        pd.to_pickle(candles, NEWS / "candles_missing.pkl")
    q = q.set_index("event_ticker")
    idx = df.event_ticker.isin(q.index) & miss
    for c in QUOTE_COLS + ["mid", "spread"]:
        df.loc[idx, c] = df.loc[idx, "event_ticker"].map(q[c]).values
    df["requoted"] = idx
    return df


def load_candles_all() -> dict:
    c = pd.read_pickle(ROOT / "M3/cache/candles_by_ticker.pkl")
    extra = NEWS / "candles_missing.pkl"
    if extra.exists():
        c.update(pd.read_pickle(extra))  # rebuilt candles for the re-quoted (Oct-Nov) events
    return c


def load_events() -> pd.DataFrame:
    df = refill_quotes(pd.read_pickle(ROOT / "M3/cache/preds.pkl"))
    ok = (df.bid >= 0.01) & (df.ask <= 0.99) & (df.spread > 0) & (df.spread <= 0.10) & (df.quote_age_min <= 120)
    df = df[ok & df.p_ensemble.notna()].copy().reset_index(drop=True)
    df["p_market"] = df.mid
    df["month"] = df.settle.dt.to_period("M").astype(str)
    df["clean"] = df.settle >= CLEAN_FROM
    return df


def name_patterns(events: pd.DataFrame) -> dict[str, re.Pattern]:
    names = pd.unique(pd.concat([events.player, events.opponent]))
    surn = {n: " ".join(norm(n).split()[1:]) for n in names}
    counts = pd.Series(list(surn.values())).value_counts()
    pats = {}
    for n in names:
        full = norm(n)
        alts = [re.escape(full)]
        s = surn[n]
        # surname alone only if long enough and unique among the players in our markets
        if len(s) >= 5 and counts.get(s, 0) == 1:
            alts.append(re.escape(s))
        pats[n] = re.compile(r"\b(" + "|".join(alts) + r")\b")
    return pats


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'“])", text) if s.strip()]


def main():
    ev = load_events()
    art = pd.read_pickle(NEWS / "articles.pkl")
    art["ntitle"], art["ntext"] = art.title.map(norm), art.text.map(norm)
    pats = name_patterns(ev)
    pub = art.published.values
    rows = []
    for r in ev.itertuples(index=False):
        lo, hi = np.datetime64(r.T - WINDOW), np.datetime64(r.T - CUTOFF_BUFFER)
        cand = art[(pub >= lo) & (pub <= hi)]
        for side, name in (("yes", r.player), ("no", r.opponent)):
            pat = pats[name]
            for a in cand.itertuples(index=False):
                if not (pat.search(a.ntitle) or pat.search(a.ntext)):
                    continue
                sents = sentences(a.text)
                hit = [i for i, s in enumerate(sents) if pat.search(norm(s))]
                keep = sorted({j for i in hit for j in (i, i + 1) if j < len(sents)})
                rows.append(dict(event_ticker=r.event_ticker, side=side, name=name, site=a.site, art_id=a.id,
                                 link=a.link, published=a.published, modified=a.modified, T=r.T,
                                 strict_ok=a.modified <= r.T, in_title=bool(pat.search(a.ntitle)),
                                 title=a.title, snippet=" ".join(sents[j] for j in keep)[:4000]))
    sn = pd.DataFrame(rows)
    sn.to_pickle(NEWS / "snippets.pkl")
    strict = sn[sn.strict_ok]
    cov = []
    for lab, g in ev.groupby("clean"):
        e = set(strict.event_ticker)
        cov.append(dict(period="2026-07+ (clean)" if lab else "pre-2026-07", n_events=len(g),
                        events_with_any_news=g.event_ticker.isin(e).sum(),
                        events_with_news_both_sides=g.event_ticker.isin(
                            set(strict.groupby("event_ticker").side.nunique().loc[lambda s: s == 2].index)).sum()))
    cov = pd.DataFrame(cov)
    cov.to_csv(OUT / "coverage.csv", index=False)
    print(cov)
    print("snippet rows", len(sn), "strict", len(strict), "dropped for later modification", (~sn.strict_ok).sum())


if __name__ == "__main__":
    main()
