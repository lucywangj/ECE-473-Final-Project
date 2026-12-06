"""Evaluate news signals against the Kalshi pre-match mid with the M3 tools.

  (a) residual test: y ~ logit(mid) + signal (likelihood-ratio, Bonferroni), per period
  (b) market + signals (+ model) combination, out of sample, vs market alone (bootstrap CI)
  (c) taker backtest at the real bid/ask with Kalshi's fee
  (d) did the market already move on the news? oriented mid change from news time to T

Periods: "clean" = settled 2026-07-01 onward (Jul-Nov 2026; Oct-Nov quotes re-read from the rebuilt candles, see link_news.refill_quotes) (after the extractor's knowledge cutoff),
"pre" = earlier events (less clean for the LLM extractor; fine for the regex extractor).

Run from the repo root:  .venv/bin/python M3/ws1_news/evaluate_news.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M3"))
sys.path.insert(0, str(ROOT / "M3/ws1_news"))
from kalshi_bench import evaluate as ev  # noqa: E402
from link_news import load_candles_all, load_events  # noqa: E402

OUT = ROOT / "M3/ws1_news/results"
pd.set_option("display.width", 220, "display.max_columns", 30)


# ------------------------------------------------------------------ (a)
def residual_tests(df: pd.DataFrame, sigs: list[str], label: str) -> pd.DataFrame:
    rows = []
    y = df.y.values
    xm = ev.logit(df.p_market.values)[:, None]
    base = LogisticRegression(C=np.inf).fit(xm, y)
    ll0 = -ev.logloss(base.predict_proba(xm)[:, 1], y).sum()
    for s in sigs:
        x = df[s].astype(float).values
        nz = int((x != 0).sum())
        if nz < 5 or x.std() == 0:
            rows.append(dict(sample=label, signal=s, n=len(df), n_nonzero=nz))
            continue
        X = np.c_[xm, (x - x.mean()) / x.std()]
        lr = LogisticRegression(C=np.inf).fit(X, y)
        stat = 2 * (-ev.logloss(lr.predict_proba(X)[:, 1], y).sum() - ll0)
        rows.append(dict(sample=label, signal=s, n=len(df), n_nonzero=nz, coef_market=lr.coef_[0][0],
                         coef_per_sd=lr.coef_[0][1], lr_stat=stat, p_value=chi2.sf(stat, 1),
                         mean_resid_when_pos=float((y - df.p_market)[x > 0].mean()) if (x > 0).any() else np.nan,
                         mean_resid_when_neg=float((y - df.p_market)[x < 0].mean()) if (x < 0).any() else np.nan))
    out = pd.DataFrame(rows)
    out["bonferroni_sig"] = out.p_value < 0.05 / max(1, out.p_value.notna().sum())
    return out


# ------------------------------------------------------------------ (b)
def _design(d, sigs, model_col):
    X = [ev.logit(d.p_market.values)]
    if model_col:
        X.append(ev.logit(d[model_col].values))
    X += [d[s].astype(float).values for s in sigs]
    return np.column_stack(X)


def rolling_combo(df, sigs, model_col=None, min_train=600, C=1.0):
    """Fit on earlier months only (as ev.rolling_stack), several signal columns."""
    out = pd.Series(np.nan, index=df.index)
    for m in sorted(df.month.unique()):
        tr = df[df.month < m]
        if len(tr) < min_train:
            continue
        lr = LogisticRegression(C=C, max_iter=2000).fit(_design(tr, sigs, model_col), tr.y)
        te = df[df.month == m]
        out[te.index] = lr.predict_proba(_design(te, sigs, model_col))[:, 1]
    return out


def crossfit_combo(df, sigs, model_col=None, C=1.0):
    """Leave-one-month-out (uses later months for training: only for the small LLM pilot)."""
    out = pd.Series(np.nan, index=df.index)
    for m in sorted(df.month.unique()):
        tr, te = df[df.month != m], df[df.month == m]
        lr = LogisticRegression(C=C, max_iter=2000).fit(_design(tr, sigs, model_col), tr.y)
        out[te.index] = lr.predict_proba(_design(te, sigs, model_col))[:, 1]
    return out


def combo_table(df, cols, label):
    t = ev.score_table(df, ["p_market"] + cols)
    t.insert(0, "sample", label)
    return t


# ------------------------------------------------------------------ (d)
def mid_at(g: pd.DataFrame, t) -> float:
    q = g[(g.t <= t) & g.yes_bid_close.notna() & (g.yes_ask_close > 0) & (g.yes_bid_close > 0)]
    if q.empty:
        return np.nan
    last = q.iloc[-1]
    if (t - last.t) > pd.Timedelta(hours=6):
        return np.nan
    return 0.5 * (last.yes_bid_close + last.yes_ask_close)


def news_moves(ev_df, flags: pd.DataFrame, candles) -> pd.DataFrame:
    """flags: rows (event_ticker, side, signal, t_news, direction) with direction = expected sign of
    the move in that side's win probability (-1 for injury etc.). Returns oriented mid change
    from news time to T and the same change over the same lag for a random no-news side."""
    e = ev_df.set_index("event_ticker")
    rows = []
    for r in flags.itertuples(index=False):
        if r.event_ticker not in e.index:
            continue
        x = e.loc[r.event_ticker]
        g = candles.get(x.ticker)
        if g is None:
            continue
        m0, m1 = mid_at(g, r.t_news), x.mid
        sgn = 1 if r.side == "yes" else -1
        rows.append(dict(event_ticker=r.event_ticker, side=r.side, signal=r.signal, direction=r.direction,
                         lag_h=(x["T"] - r.t_news).total_seconds() / 3600,
                         d_mid_oriented=sgn * (m1 - m0) if not np.isnan(m0) else np.nan,
                         won=int(x.y == 1) if r.side == "yes" else int(x.y == 0),
                         p_T=0.5 + sgn * (m1 - 0.5)))
    return pd.DataFrame(rows)


def summarize_moves(mv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (s, d), g in mv.groupby(["signal", "direction"]):
        gg = g.dropna(subset=["d_mid_oriented"])
        r = dict(signal=s, expected_direction=d, n_sides=len(g), n_with_quote_at_news=len(gg),
                 median_lag_h=g.lag_h.median())
        if len(gg) >= 5:
            m, lo, hi = ev.boot_ci(d * gg.d_mid_oriented.values)
            r.update(move_in_expected_dir=m, move_ci_lo=lo, move_ci_hi=hi,
                     share_moved_expected=float((d * gg.d_mid_oriented > 0).mean()))
        # residual after T: did the side under-/over-perform the mid at T?
        m, lo, hi = ev.boot_ci(d * (g.won - g.p_T).values)
        r.update(resid_after_T_in_expected_dir=m, resid_ci_lo=lo, resid_ci_hi=hi)
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main (regex extractor, all events)
REGEX_SIGS = ["d_n_art", "d_injury", "d_withdrawal", "d_fatigue", "d_pos_form", "d_neg_form", "d_coaching",
              "has_news", "conditions_any"]


def main():
    df = load_events()
    sg = pd.read_csv(OUT / "signals_regex.csv")
    df = df.merge(sg, on="event_ticker", how="left")
    df["has_news"] = df.n_art_yes.notna().astype(float)
    df["conditions_any"] = (df.conditions_yes.fillna(0) + df.conditions_no.fillna(0) > 0).astype(float)
    for s in REGEX_SIGS:
        df[s] = df[s].fillna(0.0)
    # 'has_news' and 'conditions_any' are not directional: they test y - mid symmetry; skip in LR.
    DIR = [s for s in REGEX_SIGS if s.startswith("d_")]

    # (a)
    res = []
    for lab, g in [("all", df), ("clean 2026-07+", df[df.clean]), ("pre 2026-07", df[~df.clean]),
                   ("news-covered events", df[df.has_news == 1])]:
        res.append(residual_tests(g.reset_index(drop=True), DIR, lab))
    res = pd.concat(res)
    res.to_csv(OUT / "regex_residual_tests.csv", index=False)
    print("== (a) regex signals vs market residual ==\n", res.round(4).to_string(index=False))

    # (b) rolling combination, fit on earlier months only
    df["p_mkt_sig"] = rolling_combo(df, DIR)
    df["p_mkt_sig_model"] = rolling_combo(df, DIR, model_col="p_ensemble")
    df["p_mkt_model"] = rolling_combo(df, [], model_col="p_ensemble")
    cols = ["p_mkt_sig", "p_mkt_model", "p_mkt_sig_model"]
    ok = df[cols].notna().all(axis=1)
    ct = pd.concat([combo_table(df[ok], cols, "all (rolling)"),
                    combo_table(df[ok & df.clean], cols, "clean 2026-07+"),
                    combo_table(df[ok & (df.has_news == 1)], cols, "news-covered events")])
    ct.to_csv(OUT / "regex_combo_scores.csv", index=False)
    print("\n== (b) rolling market+signals(+model) vs market ==\n", ct.round(4).to_string(index=False))

    # (c) taker backtests
    tb = []
    for lab, g in [("all", df[ok]), ("clean 2026-07+", df[ok & df.clean])]:
        for c in cols:
            t = ev.taker_backtest(g, c, thresholds=(0.0, 0.02, 0.04))
            t.insert(0, "sample", lab)
            tb.append(t)
    # a-priori rule, no fitting: fade the side whose snippets carry a stronger injury mention (d_injury>=2)
    g = df[df.d_injury.abs() >= 2].copy()
    g["p_rule"] = np.where(g.d_injury > 0, 0.0, 1.0)  # bet against the injured side at any price
    t = ev.taker_backtest(g, "p_rule", thresholds=(0.0,))
    t.insert(0, "sample", "rule: fade injured side (|d_injury|>=2)")
    tb.append(t)
    tb = pd.concat(tb)
    tb.to_csv(OUT / "regex_taker.csv", index=False)
    print("\n== (c) taker backtests ==\n", tb.round(4).to_string(index=False))

    # (d) did the market move on the news?
    sn = pd.read_pickle(ROOT / "data/news/snippets.pkl")
    sn = sn[sn.strict_ok].copy()
    from extract_regex import extract
    x = pd.DataFrame([extract(s) for s in sn.snippet], index=sn.index)
    sn = pd.concat([sn, x], axis=1)
    fl = []
    for sig, cond, d in [("injury>=2", sn.injury >= 2, -1), ("withdrawal", sn.withdrawal > 0, -1),
                         ("fatigue", sn.fatigue > 0, -1), ("neg_form", sn.neg_form > 0, -1),
                         ("pos_form", sn.pos_form > 0, +1)]:
        f = sn[cond].groupby(["event_ticker", "side"]).published.min().reset_index()
        f.columns = ["event_ticker", "side", "t_news"]
        f["signal"], f["direction"] = sig, d
        fl.append(f)
    fl = pd.concat(fl)
    candles = load_candles_all()
    mv = news_moves(df, fl, candles)
    mv.to_csv(OUT / "regex_news_moves_detail.csv", index=False)
    ms = summarize_moves(mv)
    ms.to_csv(OUT / "regex_news_moves.csv", index=False)
    print("\n== (d) market move from news time to T (oriented to the expected direction) ==\n",
          ms.round(4).to_string(index=False))
    df.to_pickle(ROOT / "data/news/eval_regex.pkl")


if __name__ == "__main__":
    main()
