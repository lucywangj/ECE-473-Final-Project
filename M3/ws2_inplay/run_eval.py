"""Compare in-play forecasts with the Kalshi mid at aligned times.

Uses results/alignment.pkl (generic-model alignment; no forecasting model was used to
build it). A forecast at minute t uses the score after n(t - L) points, L = 0, 1, 2 minutes
(L > 0 guards against the alignment placing points slightly before the market saw them).

Outputs (results/): scores_inplay.csv, scores_setbreak.csv, leadlag.csv, encompassing.csv,
taker_inplay.csv, fig_aligned_match.png, fig_heldout_shift.png
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from pipeline import prepare
from data import ROOT

OUT = ROOT / "M3/ws2_inplay/results"
MODELS = ["p_domain", "p_logistic", "p_point_share", "p_elo", "p_mkt_bayes", "generic"]
NB = 2000
rng = np.random.default_rng(1)
EPS = 0.005


def ll(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def boot_mean(df, col, by="match_id"):
    """Pooled mean of col with match-clustered bootstrap CI."""
    g = df.groupby(by)[col].agg(["sum", "size"])
    s, c = g["sum"].values, g["size"].values
    b = rng.integers(0, len(g), (NB, len(g)))
    est = s[b].sum(1) / c[b].sum(1)
    return s.sum() / c.sum(), np.quantile(est, 0.025), np.quantile(est, 0.975)


def snapshots(ms, al, L):
    rows = []
    for m in ms:
        a = al[m["match_id"]]
        n, tp = a["n"], m["tape"]
        N = m["N"]
        nl = np.r_[np.zeros(L, int), n[:len(n) - L]] if L else n
        ok = (n >= 1) & (n < N) & (nl < N) & np.isfinite(tp.mid.values) & (tp.spread.values <= 0.10)
        idx = np.where(ok)[0]
        d = pd.DataFrame({"match_id": m["match_id"], "source": m["source"], "t": idx,
                          "competitive": 0.15 <= m["m_pre"] <= 0.85, "y": m["y"],
                          "mid": tp.mid.values[idx], "bid": tp.bid.values[idx], "ask": tp.ask.values[idx],
                          "n": nl[idx]})
        for c in MODELS[:-1]:
            d[c] = m["preds"][c][nl[idx]]
        d["generic"] = m["g"][nl[idx]]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def score_table(S, label):
    out = []
    subsets = {"all": S, "paris2026": S[S.source == "paris2026"], "mcp": S[S.source == "mcp"],
               "competitive": S[S.competitive]}
    for sname, d in subsets.items():
        d = d.copy()
        d["ll_mkt"] = ll(d.mid, d.y)
        d["br_mkt"] = (d.mid - d.y) ** 2
        base = boot_mean(d, "ll_mkt")
        out.append(dict(snap=label, subset=sname, model="kalshi_mid", n_matches=d.match_id.nunique(),
                        n_snap=len(d), logloss=base[0], brier=d.br_mkt.mean(), d_ll=0, lo=np.nan, hi=np.nan,
                        d_brier=0, b_lo=np.nan, b_hi=np.nan))
        for c in MODELS:
            d["dll"] = ll(d[c], d.y) - d.ll_mkt
            d["dbr"] = (d[c] - d.y) ** 2 - d.br_mkt
            e, lo, hi = boot_mean(d, "dll")
            eb, blo, bhi = boot_mean(d, "dbr")
            out.append(dict(snap=label, subset=sname, model=c, n_matches=d.match_id.nunique(), n_snap=len(d),
                            logloss=ll(d[c], d.y).mean(), brier=((d[c] - d.y) ** 2).mean(),
                            d_ll=e, lo=lo, hi=hi, d_brier=eb, b_lo=blo, b_hi=bhi))
    return pd.DataFrame(out)


def setbreak_snaps(ms, al):
    rows = []
    for m in ms:
        a = al[m["match_id"]]
        n, tau, tp = a["n"], a["tau"], m["tape"]
        for k in np.where(m["kinds"] == "set")[0] + 1:        # k = points completed at set end
            t = tau[k - 1] + 1                                # minute after the set ended
            if t >= len(n) or n[t] >= m["N"]:
                continue
            k = n[t]                                          # score as aligned (k or k+1)
            mid = tp.mid.values[t]
            if not np.isfinite(mid) or tp.spread.values[t] > 0.10:
                continue
            r = dict(match_id=m["match_id"], source=m["source"], competitive=0.15 <= m["m_pre"] <= 0.85,
                     y=m["y"], mid=mid, bid=tp.bid.values[t], ask=tp.ask.values[t], n=k, generic=m["g"][k])
            for c in MODELS[:-1]:
                r[c] = m["preds"][c][k]
            rows.append(r)
    return pd.DataFrame(rows)


def ols_boot(d, ycol, xcols):
    X = np.column_stack([np.ones(len(d))] + [d[c].values for c in xcols])
    y = d[ycol].values
    ids = d.match_id.values
    u, inv = np.unique(ids, return_inverse=True)
    groups = [np.where(inv == i)[0] for i in range(len(u))]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    bs = []
    for _ in range(500):
        b = rng.integers(0, len(u), len(u))
        ix = np.concatenate([groups[i] for i in b])
        bs.append(np.linalg.lstsq(X[ix], y[ix], rcond=None)[0])
    bs = np.array(bs)
    return beta, np.quantile(bs, 0.025, 0), np.quantile(bs, 0.975, 0)


def leadlag(ms, al):
    """Minute-level: does (domain - mid) predict the mid's next-h-minute change, beyond
    (generic - mid)? Uses state lagged by L minutes."""
    out = []
    for L in (0, 1, 2):
        for h in (1, 3, 10):
            rows = []
            for m in ms:
                n, tp, N = al[m["match_id"]]["n"], m["tape"], m["N"]
                nl = np.r_[np.zeros(L, int), n[:len(n) - L]] if L else n
                mid = tp.mid.values
                T = len(n)
                t = np.arange(T - h)
                ok = (n[t] >= 1) & (n[t + h] < N) & (nl[t] < N) & np.isfinite(mid[t]) & np.isfinite(mid[t + h])
                t = t[ok]
                rows.append(pd.DataFrame({"match_id": m["match_id"], "dm": mid[t + h] - mid[t],
                                          "x_dom": m["preds"]["p_domain"][nl[t]] - mid[t],
                                          "x_gen": m["g"][nl[t]] - mid[t]}))
            d = pd.concat(rows, ignore_index=True)
            for spec in (["x_dom"], ["x_gen"], ["x_dom", "x_gen"]):
                beta, lo, hi = ols_boot(d, "dm", spec)
                for j, c in enumerate(spec):
                    out.append(dict(L=L, h=h, spec="+".join(spec), coef=c, beta=beta[j + 1],
                                    lo=lo[j + 1], hi=hi[j + 1], n=len(d)))
    return pd.DataFrame(out)


def encompassing(S):
    """Logit(y) on logit(mid) and logit(domain) at in-play snapshots (thinned to every 5th
    minute), match-clustered bootstrap."""
    from sklearn.linear_model import LogisticRegression
    d = S[S.t % 5 == 0]
    X = np.column_stack([logit(d.mid), logit(d.p_domain)])
    y = d.y.values
    fit = lambda ix: LogisticRegression(C=1e6, max_iter=1000).fit(X[ix], y[ix]).coef_[0]  # noqa: E731
    beta = fit(np.arange(len(d)))
    u, inv = np.unique(d.match_id.values, return_inverse=True)
    groups = [np.where(inv == i)[0] for i in range(len(u))]
    bs = []
    for _ in range(300):
        b = rng.integers(0, len(u), len(u))
        ix = np.concatenate([groups[i] for i in b])
        if y[ix].min() == y[ix].max():
            continue
        bs.append(fit(ix))
    bs = np.array(bs)
    return pd.DataFrame({"coef": ["logit_mid", "logit_domain"], "beta": beta,
                         "lo": np.quantile(bs, 0.025, 0), "hi": np.quantile(bs, 0.975, 0), "n_snap": len(d),
                         "n_matches": len(u)})


def fee(p):
    return 0.07 * p * (1 - p)


def taker(S, model, theta):
    d = S
    buy = (d[model] - d.ask > theta) & (d.ask < 0.99)
    sell = (d.bid - d[model] > theta) & (d.bid > 0.01)
    pnl = np.where(buy, d.y - d.ask - fee(d.ask), np.where(sell, (1 - d.y) - (1 - d.bid) - fee(1 - d.bid), np.nan))
    t = d.assign(pnl=pnl)[buy | sell]
    if len(t) < 5:
        return dict(n_trades=len(t), n_matches=t.match_id.nunique(), pnl=np.nan, lo=np.nan, hi=np.nan)
    e, lo, hi = boot_mean(t, "pnl")
    return dict(n_trades=len(t), n_matches=t.match_id.nunique(), pnl=e, lo=lo, hi=hi)


def figures(ms, al, shift):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = {"mkt": "#257de0", "dom": "#f47230", "gen": "#00b894"}
    cands = [m for m in ms if m["source"] == "paris2026" and 0.3 <= m["m_pre"] <= 0.7 and m["fmt"].best_of == 3
             and (m["kinds"] == "set").sum() == 2]
    m = cands[0]
    a, tp = al[m["match_id"]], m["tape"]
    n = a["n"]
    x = (tp.t - tp.t.iloc[0]).dt.total_seconds() / 60
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(x, tp.mid, color=C["mkt"], lw=2, label="Kalshi mid (p1)")
    ax.plot(x, m["g"][n], color=C["gen"], lw=1.5, ls="--", label="generic Markov at aligned score (used to align)")
    ax.plot(x, m["preds"]["p_domain"][n], color=C["dom"], lw=1.5, label="domain model at aligned score (not used)")
    for k in np.where(m["kinds"] == "set")[0]:
        ax.axvline(x.iloc[a["tau"][k]], color="#999999", lw=1, ls=":")
    ax.axvline(x.iloc[a["tau"][0]], color="#666666", lw=1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("minutes from window start (T - 30 min)")
    ax.set_ylabel("P(p1 wins)")
    p = m["pts"]
    ax.set_title(f"{m['match_id']}  ({p1name(m)})  aligned {a['tau'][-1]-a['tau'][0]+1} min vs official {m['tml_minutes']:.0f} min",
                 fontsize=10, color="#191919")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#eeeeee")
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(OUT / "fig_aligned_match.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.errorbar(shift.index, shift.corr_heldout, yerr=[shift.corr_heldout - shift.ci_lo, shift.ci_hi - shift.corr_heldout],
                color=C["mkt"], marker="o", ms=5, lw=2, capsize=2, label="held-out minutes")
    ax.plot(shift.index, shift.corr_insample, color="#999999", marker="s", ms=4, lw=1, ls="--", label="in-sample (fitted) minutes")
    ax.axhline(0, color="#cccccc", lw=1)
    ax.set_xlabel("shift of aligned score path (minutes; + = later)")
    ax.set_ylabel("corr(Δ Kalshi mid, Δ generic price)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_heldout_shift.png", dpi=130)
    plt.close(fig)
    return m["match_id"]


def p1name(m):
    mt = pd.read_csv(ROOT / "data/paris_2026/processed/matches.csv").set_index("match_id")
    r = mt.loc[m["match_id"]]
    return f"p1 = {r.p1} vs {r.p2}"


def main():
    ms = prepare()
    with open(OUT / "alignment.pkl", "rb") as f:
        al = pickle.load(f)
    tabs, snaps = [], {}
    for L in (0, 1, 2):
        S = snapshots(ms, al, L)
        snaps[L] = S
        tabs.append(score_table(S, f"minute_L{L}"))
    SB = setbreak_snaps(ms, al)
    sb = score_table(SB.assign(t=0), "set_break")
    sc = pd.concat(tabs + [sb], ignore_index=True)
    sc.round(5).to_csv(OUT / "scores_inplay.csv", index=False)
    with pd.option_context("display.width", 200):
        print(sc[sc.subset.isin(["all", "paris2026"])].round(4).to_string())

    llg = leadlag(ms, al)
    llg.round(4).to_csv(OUT / "leadlag.csv", index=False)
    print(llg.round(3).to_string())

    enc = encompassing(snaps[1])
    enc.round(4).to_csv(OUT / "encompassing.csv", index=False)
    print(enc.round(3).to_string())

    rows = []
    for L in (-1, 0, 1, 2):
        S = snaps[L] if L >= 0 else snapshots_future(ms, al)
        for model in ("p_domain", "p_logistic", "p_mkt_bayes", "generic"):
            for th in (0.03, 0.05, 0.10):
                rows.append(dict(L=L, model=model, theta=th, **taker(S, model, th)))
    tk = pd.DataFrame(rows)
    tk.round(4).to_csv(OUT / "taker_inplay.csv", index=False)
    print(tk.round(4).to_string())

    shift = pd.read_csv(OUT / "align_heldout_shift.csv", index_col=0)
    print("figure match:", figures(ms, al, shift))


def snapshots_future(ms, al):
    """PLACEBO with look-ahead: state one minute in the FUTURE (n(t+1)). Shows how much a
    1-minute timing error toward the future would inflate a taker backtest."""
    rows = []
    for m in ms:
        n, tp, N = al[m["match_id"]]["n"], m["tape"], m["N"]
        nf = np.r_[n[1:], N]
        ok = (n >= 1) & (nf < N) & np.isfinite(tp.mid.values) & (tp.spread.values <= 0.10)
        idx = np.where(ok)[0]
        d = pd.DataFrame({"match_id": m["match_id"], "y": m["y"], "mid": tp.mid.values[idx],
                          "bid": tp.bid.values[idx], "ask": tp.ask.values[idx]})
        for c in ("p_domain", "p_logistic", "p_mkt_bayes"):
            d[c] = m["preds"][c][nf[idx]]
        d["generic"] = m["g"][nf[idx]]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    main()
