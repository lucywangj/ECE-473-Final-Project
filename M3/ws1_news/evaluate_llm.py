"""Evaluate the LLM-extraction pilot (clean period only: events settled 2026-07-01 .. 2026-11).

Inputs: M3/ws1_news/llm_extractions/extract_*.csv  (Claude's blinded extractions, one row per
        opaque item = event x side; see README for the protocol), data/news/llm_pilot/key.csv.
Outputs: results/llm_extractions.csv (signals + evidence URL + publish time per item),
         results/llm_residual_tests.csv, llm_combo_scores.csv, llm_taker.csv, llm_news_moves.csv,
         llm_vs_regex_agreement.csv.
Run from the repo root:  .venv/bin/python M3/ws1_news/evaluate_llm.py
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M3"))
sys.path.insert(0, str(ROOT / "M3/ws1_news"))
from kalshi_bench import evaluate as ev  # noqa: E402
from link_news import load_candles_all, load_events  # noqa: E402
from evaluate_news import (combo_table, crossfit_combo, news_moves, residual_tests,  # noqa: E402
                           summarize_moves)

OUT = ROOT / "M3/ws1_news/results"
SIG = ["injury", "withdrawal", "fatigue", "form", "coaching", "conditions"]


def main():
    ex = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "M3/ws1_news/llm_extractions/extract_*.csv")))])
    ex = ex.drop_duplicates("item")
    key = pd.read_csv(ROOT / "data/news/llm_pilot/key.csv", parse_dates=["published"])
    items = key.groupby("item").agg(event_ticker=("event_ticker", "first"), side=("side", "first"),
                                    player=("player", "first")).reset_index()
    x = items.merge(ex, on="item", how="inner")
    evid = key.rename(columns={"art_idx": "evidence_idx"})[["item", "evidence_idx", "link", "published"]]
    x = x.merge(evid, on=["item", "evidence_idx"], how="left")
    x = x.rename(columns={"link": "evidence_url", "published": "evidence_published_utc"})
    x.to_csv(OUT / "llm_extractions.csv", index=False)
    print(len(x), "extracted items;", (x[SIG] != 0).any(axis=1).sum(), "with any nonzero signal")

    df = load_events()
    pilot = set(items.event_ticker)
    df = df[df.event_ticker.isin(pilot)].copy().reset_index(drop=True)
    for s in SIG:
        for side in ("yes", "no"):
            m = x[x.side == side].set_index("event_ticker")[s]
            df[f"{s}_{side}"] = df.event_ticker.map(m).fillna(0).astype(float)
        df[f"d_{s}"] = df[f"{s}_yes"] - df[f"{s}_no"]
    # pre-registered composite: + form, - injury, - fatigue, - withdrawal (no fitting)
    df["d_score"] = df.d_form - df.d_injury - df.d_fatigue - df.d_withdrawal
    D = [f"d_{s}" for s in SIG] + ["d_score"]
    print(f"pilot events: {len(df)} (clean period), months: {sorted(df.month.unique())}")

    # (a) residual tests
    res = residual_tests(df, D, "LLM pilot, clean")
    res.to_csv(OUT / "llm_residual_tests.csv", index=False)
    print("== (a) LLM signals vs market residual ==\n", res.round(4).to_string(index=False))

    # (b) combination, leave-one-month-out (pilot is too small and all post-cutoff for walk-forward)
    df["p_mkt_llm"] = crossfit_combo(df, ["d_form", "d_injury", "d_fatigue"])
    df["p_mkt_score"] = crossfit_combo(df, ["d_score"])
    df["p_mkt_model"] = crossfit_combo(df, [], model_col="p_ensemble")
    ct = combo_table(df, ["p_mkt_llm", "p_mkt_score", "p_mkt_model", "p_ensemble"], "LLM pilot (LOMO cross-fit)")
    ct.to_csv(OUT / "llm_combo_scores.csv", index=False)
    print("\n== (b) market + LLM signals vs market ==\n", ct.round(4).to_string(index=False))

    # (c) taker backtests
    tb = []
    for c in ["p_mkt_llm", "p_mkt_score"]:
        t = ev.taker_backtest(df, c, thresholds=(0.0, 0.02, 0.04))
        tb.append(t)
    g = df[df.d_score != 0].copy()
    g["p_rule"] = np.where(g.d_score > 0, 1.0, 0.0)  # buy the side the composite favours, at any price
    t = ev.taker_backtest(g, "p_rule", thresholds=(0.0,))
    t["forecast"] = "rule: back side with higher d_score"
    tb.append(t)
    tb = pd.concat(tb)
    tb.to_csv(OUT / "llm_taker.csv", index=False)
    print("\n== (c) taker backtests ==\n", tb.round(4).to_string(index=False))

    # (d) did the market move between the evidence article and T?
    fl = []
    for s, d, cond in [("llm_injury", -1, x.injury > 0), ("llm_fatigue", -1, x.fatigue > 0),
                       ("llm_form+", 1, x.form > 0), ("llm_form-", -1, x.form < 0)]:
        f = x[cond][["event_ticker", "side", "evidence_published_utc"]].rename(
            columns={"evidence_published_utc": "t_news"}).dropna()
        f["signal"], f["direction"] = s, d
        fl.append(f)
    fl = pd.concat(fl)
    fl["t_news"] = pd.to_datetime(fl.t_news)
    mv = news_moves(df, fl, load_candles_all())
    ms = summarize_moves(mv)
    ms.to_csv(OUT / "llm_news_moves.csv", index=False)
    print("\n== (d) market move news->T and residual after T ==\n", ms.round(4).to_string(index=False))

    # agreement with the regex extractor on the same event-sides
    rg = pd.read_csv(OUT / "signals_regex.csv")
    agree = []
    for side in ("yes", "no"):
        a = df[["event_ticker", f"injury_{side}", f"fatigue_{side}"]].merge(
            rg[["event_ticker", f"injury_{side}", f"fatigue_{side}"]], on="event_ticker", suffixes=("_llm", "_rx"))
        for s in ("injury", "fatigue"):
            l, r = a[f"{s}_{side}_llm"] > 0, a[f"{s}_{side}_rx"] > 0
            agree.append(dict(signal=s, side=side, llm_pos=int(l.sum()), regex_pos=int(r.sum()),
                              both=int((l & r).sum()), agreement=float((l == r).mean())))
    pd.DataFrame(agree).to_csv(OUT / "llm_vs_regex_agreement.csv", index=False)
    print("\n== LLM vs regex agreement ==\n", pd.DataFrame(agree).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
