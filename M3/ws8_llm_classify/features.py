"""Per-match features from the saved LLM labels (no API calls), at H = T - 24 h and H = T.

Universe: ws3's early-window event set (M3/ws3_mm/cache/events.pkl, via ws6's events_h24.csv.gz, which
already carries the Kalshi mids at T - 24 h (m24), T - 6 h (m6) and M3's mid at T). All events settle after
the labeller's 2025-08-31 knowledge cutoff.

Unit -> (event, side) mapping: news units via data/news/snippets.pkl on (link, name); Bluesky units via
data/bluesky/posts_strict.pkl on (uri, name). Horizon rules (README analysis plan):
  news     H - 7 d <= published <= H - 60 min and modified <= H
  bluesky  T - 48 h <= created, indexed <= H - 60 min
Event signal = YES-side count minus NO-side count (raw counts, as the plan specifies).

    python M3/ws8_llm_classify/features.py  ->  results/features_H24.csv.gz, results/features_T.csv.gz
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results"
BUF, WINDOW, BSKY_LO = pd.Timedelta(minutes=60), pd.Timedelta(days=7), pd.Timedelta(hours=48)

# per-side counts (name -> boolean rule on unit labels)
COUNTS = {
    "bad_new": lambda u: u.fitness.isin(["current_problem", "withdrawal"]) & (u.is_new == 1),
    "recovered": lambda u: u.fitness == "recovered_or_fit",
    "mental_neg": lambda u: u.mental == -1,
    "mental_pos": lambda u: u.mental == 1,
    "form_pos": lambda u: u.form == 1,
    "form_neg": lambda u: u.form == -1,
    "motivation_pos": lambda u: u.motivation == 1,
    "conditions": lambda u: u.conditions == 1,
    "n_units": lambda u: pd.Series(True, index=u.index),
    # rare fields: descriptive only
    "practice_any": lambda u: u.practice != 0,
    "schedule": lambda u: u.schedule == 1,
    "offcourt": lambda u: u.offcourt == 1,
    "coaching": lambda u: u.coaching == 1,
}


def links():
    """All (unit, event, side, timestamps) rows."""
    u = pd.read_pickle(ROOT / "data/llm_cache/batch/full_v2/units_labelled.pkl").reset_index()
    sn = pd.read_pickle(ROOT / "data/news/snippets.pkl")
    sn = sn[sn.strict_ok][["link", "name", "event_ticker", "side", "published", "modified"]]
    news = u[u.source == "news"].drop(columns=["published"]).merge(
        sn.rename(columns={"link": "key"}), on=["key", "name"], how="inner")
    p = pd.read_pickle(ROOT / "data/bluesky/posts_strict.pkl")[["uri", "name", "event_ticker", "side", "created", "indexed"]]
    bs = u[u.source == "bluesky"].drop(columns=["published"]).merge(
        p.rename(columns={"uri": "key"}), on=["key", "name"], how="inner")
    return news, bs


def build(ev: pd.DataFrame, news, bs, horizon: str) -> pd.DataFrame:
    H = ev.set_index("event_ticker")["T"] - (pd.Timedelta(hours=24) if horizon == "H24" else pd.Timedelta(0))
    T = ev.set_index("event_ticker")["T"]
    n = news[news.event_ticker.isin(H.index)].copy()
    h = n.event_ticker.map(H)
    n = n[(n.published <= h - BUF) & (n.modified <= h) & (n.published >= h - WINDOW)]
    b = bs[bs.event_ticker.isin(H.index)].copy()
    hb, lo = b.event_ticker.map(H), b.event_ticker.map(T) - BSKY_LO
    b = b[(b.created >= lo) & (b.indexed >= lo) & (b.created <= hb - BUF) & (b.indexed <= hb - BUF)]
    units = pd.concat([n.assign(src="news"), b.assign(src="bluesky")], ignore_index=True)
    out = pd.DataFrame(index=ev.event_ticker)
    for name, rule in COUNTS.items():
        q = units[rule(units)]
        c = q.groupby(["event_ticker", "side"]).size().unstack(fill_value=0).reindex(
            index=out.index, columns=["yes", "no"], fill_value=0)
        out[f"d_{name}"] = (c.yes - c.no).values
        out[f"any_{name}"] = ((c.yes + c.no) > 0).values
    out["n_news_units"] = n.groupby("event_ticker").size().reindex(out.index, fill_value=0).values
    out["n_bsky_units"] = b.groupby("event_ticker").size().reindex(out.index, fill_value=0).values
    return out.reset_index()


def main():
    OUT.mkdir(exist_ok=True)
    ev = pd.read_csv(ROOT / "M3/ws6_early_news/results/events_h24.csv.gz", parse_dates=["settle", "T", "H"])
    ev = ev[ev.settle > "2025-08-31"][["event_ticker", "ticker", "settle", "T", "month", "y", "p_ensemble",
                                        "mid", "m24", "m6", "liq_tercile"]]
    ev["split"] = np.select([ev.settle < "2026-04-01", ev.settle < "2026-08-01"], ["fit", "val"], "test")
    news, bs = links()
    for hz in ("H24", "T"):
        f = ev.merge(build(ev, news, bs, hz), on="event_ticker", how="left")
        f.to_csv(OUT / f"features_{hz}.csv.gz", index=False)
        print(hz, len(f), "events; any unit:", int((f.n_news_units + f.n_bsky_units > 0).sum()),
              "bad_new either side:", int(f.any_bad_new.sum()))


if __name__ == "__main__":
    main()
