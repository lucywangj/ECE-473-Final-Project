"""Scoring, market-combination, and trading backtests against real Kalshi quotes."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

EPS = 1e-4


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def logloss(p, y):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier(p, y):
    return (np.asarray(p, float) - y) ** 2


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x))).mean(axis=1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def score_table(df, cols, ref="p_market"):
    rows = []
    y = df.y.values
    for c in cols:
        ll, br = logloss(df[c], y), brier(df[c], y)
        d_ll = ll - logloss(df[ref], y)
        m, lo, hi = boot_ci(d_ll)
        rows.append(dict(forecast=c, n=len(df), logloss=ll.mean(), brier=br.mean(),
                         accuracy=((df[c] > 0.5) == y).mean(),
                         dlogloss_vs_market=m, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def rolling_stack(df, model_col, min_train=600, month_col="month"):
    """P(y) = sigmoid(a + b*logit(mid) + c*logit(model)), fit on earlier months only."""
    out = pd.Series(np.nan, index=df.index)
    months = sorted(df[month_col].unique())
    for m in months:
        tr = df[df[month_col] < m]
        if len(tr) < min_train:
            continue
        X = np.c_[logit(tr.p_market), logit(tr[model_col])]
        lr = LogisticRegression(C=10.0).fit(X, tr.y)
        te = df[df[month_col] == m]
        out[te.index] = lr.predict_proba(np.c_[logit(te.p_market), logit(te[model_col])])[:, 1]
    return out


def encompassing(df, model_col):
    """In-sample: coefficients on logit(market) and logit(model) + likelihood-ratio test."""
    from scipy.stats import chi2
    y = df.y.values
    X1 = np.c_[logit(df.p_market), logit(df[model_col])]
    full = LogisticRegression(C=np.inf).fit(X1, y)
    base = LogisticRegression(C=np.inf).fit(X1[:, :1], y)
    ll1 = -logloss(full.predict_proba(X1)[:, 1], y).sum()
    ll0 = -logloss(base.predict_proba(X1[:, :1])[:, 1], y).sum()
    lr = 2 * (ll1 - ll0)
    return dict(intercept=full.intercept_[0], b_market=full.coef_[0][0], b_model=full.coef_[0][1],
                lr_stat=lr, p_value=chi2.sf(lr, 1))


def kalshi_fee(price, rate=0.07):
    """Kalshi trading fee per contract (rate * P * (1-P)), before rounding up to the cent."""
    return rate * price * (1 - price)


def taker_backtest(df, p_col, thresholds=(0.0, 0.02, 0.04, 0.06, 0.08, 0.10), fee_rate=0.07):
    """At the pre-match decision time, buy YES at the ask if p - ask > th, or buy NO at
    (1 - bid) if bid - p > th. One contract; held to settlement."""
    rows = []
    for th in thresholds:
        buy_yes = (df[p_col] - df.ask) > th
        buy_no = (df.bid - df[p_col]) > th
        pnl = np.where(buy_yes, df.y - df.ask - kalshi_fee(df.ask, fee_rate),
                       np.where(buy_no, (1 - df.y) - (1 - df.bid) - kalshi_fee(df.bid, fee_rate), np.nan))
        cost = np.where(buy_yes, df.ask, np.where(buy_no, 1 - df.bid, np.nan))
        traded = ~np.isnan(pnl)
        if traded.sum() < 5:
            rows.append(dict(forecast=p_col, threshold=th, n_trades=int(traded.sum())))
            continue
        m, lo, hi = boot_ci(pnl[traded])
        rows.append(dict(forecast=p_col, threshold=th, n_trades=int(traded.sum()),
                         pnl_per_contract=m, ci_lo=lo, ci_hi=hi,
                         roi=np.nansum(pnl) / np.nansum(cost), total_pnl=np.nansum(pnl)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- market making
def simulate_mm(g: pd.DataFrame, y: int, fair_fn, half=0.02, size=10, max_inv=100,
                maker_fee_rate=0.0, skew=0.0005):
    """Passive quoting on Kalshi's real pre-match tape, one row per 1-minute candle.

    Each minute the MM posts bid = fair - half - skew*inv and ask = fair + half - skew*inv
    (1-cent grid, never crossing the previous minute's Kalshi book: post-only).
    Fills come only from Kalshi's real trades in that minute:
      bid fills if the minute's lowest trade < bid, or == bid while our bid was strictly
      better than Kalshi's best bid (we would have been first in the queue); ask symmetric.
    `fair_fn(prev_mid)` gives the fair value from the information available at the start
    of the minute. Inventory is held to settlement ($1 if YES).
    """
    inv, cash, n_fill, vol = 0, 0.0, 0, 0
    prev_bid = g.yes_bid_close.shift(1).values
    prev_ask = g.yes_ask_close.shift(1).values
    lo, hi = g.price_low.values, g.price_high.values
    for i in range(1, len(g)):
        pb, pa = prev_bid[i], prev_ask[i]
        if np.isnan(pb) or np.isnan(pa) or pa <= 0 or pb >= 1:
            continue
        mid = 0.5 * (pb + pa)
        fair = fair_fn(mid)
        r = fair - skew * inv
        b = np.floor((r - half) * 100 + 1e-9) / 100
        a = np.ceil((r + half) * 100 - 1e-9) / 100
        b = min(b, pa - 0.01)
        a = max(a, pb + 0.01)
        if np.isnan(lo[i]):
            continue
        if b >= 0.01 and inv < max_inv and (lo[i] < b or (lo[i] == b and b > pb)):
            q = min(size, max_inv - inv)
            inv += q
            cash -= q * (b + kalshi_fee(b, maker_fee_rate))
            n_fill += 1
            vol += q
        if a <= 0.99 and inv > -max_inv and (hi[i] > a or (hi[i] == a and a < pa)):
            q = min(size, inv + max_inv)
            inv -= q
            cash += q * (a - kalshi_fee(a, maker_fee_rate))
            n_fill += 1
            vol += q
    pnl = cash + inv * y
    return dict(pnl=pnl, fills=n_fill, volume=vol, final_inv=inv)
