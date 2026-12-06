"""Workstream 3: market-making simulator on Kalshi's real pre-match ATP tape.

Extends M3/kalshi_bench/evaluate.simulate_mm (left untouched) with
  * integer-cent prices (no float-equality issues in the at-price fill rule),
  * per-side half-widths (so a side can be widened or pulled),
  * three fill models (strict trade-through / base / lenient at-price),
  * an event-driven loop: inventory only changes at fills, so quotes are recomputed
    vectorised between fills instead of minute by minute,
  * per-fill records for markout / adverse-selection decomposition.

Timing convention (no look-ahead): candle i covers the minute ending at t_i. Our quote
for minute i is computed from the book at the close of the previous candle (i-1) and the
trailing volume through candle i-1. Fills in minute i come from candle i's real trades.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "M3/ws3_mm/cache"
SPLIT = pd.Timestamp("2026-03-01")
WINDOWS = {"late": (6.0, 0.0), "early": (24.0, 6.0)}  # hours before T: (start, end]
TAKER, MAKER = 0.07, 0.0175
EPS = 1e-4


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-z))


def fee(p_dollars, rate):
    return rate * p_dollars * (1 - p_dollars)


# ------------------------------------------------------------------ data prep
def load_events():
    """Valid-book events with rolling stack coefficients (earlier months only)."""
    from sklearn.linear_model import LogisticRegression
    df = pd.read_pickle(ROOT / "M3/cache/preds.pkl")
    ok = (df.bid >= 0.01) & (df.ask <= 0.99) & (df.spread > 0) & (df.spread <= 0.10) & (df.quote_age_min <= 120)
    df = df[ok & df.p_ensemble.notna()].copy().reset_index(drop=True)
    df["month"] = df.settle.dt.to_period("M").astype(str)
    coef = {}
    for m in sorted(df.month.unique()):
        tr = df[df.month < m]
        if len(tr) >= 600:
            X = np.c_[logit(tr.mid), logit(tr.p_ensemble)]
            lr = LogisticRegression(C=10.0).fit(X, tr.y)
            coef[m] = (lr.intercept_[0], *lr.coef_[0])
    df = df[df.month.isin(coef)].reset_index(drop=True)
    df[["st_a", "st_bm", "st_bx"]] = np.array([coef[m] for m in df.month])
    df["period"] = np.where(df.settle < SPLIT, "train", "test")
    df["liq_tercile"] = pd.qcut(df.vol_24h_pre.rank(method="first"), 3, labels=["low", "mid", "high"]).astype(str)
    return df, coef


def prep_event(g: pd.DataFrame, T: pd.Timestamp, win: str):
    """Arrays for one event/window. Returns None if there is nothing to simulate."""
    h0, h1 = WINDOWS[win]
    g = g.sort_values("t").reset_index(drop=True)
    bid = np.round(g.yes_bid_close.values * 100)
    ask = np.round(g.yes_ask_close.values * 100)
    vol = g.volume.fillna(0).values
    # trailing 60-min volume through the previous candle (strictly before minute i)
    v60 = pd.Series(vol, index=g.t).rolling("60min").sum().values
    pb = np.r_[np.nan, bid[:-1]]
    pa = np.r_[np.nan, ask[:-1]]
    pv60 = np.r_[0.0, v60[:-1]]
    t = g.t.values
    start, end = T - pd.Timedelta(hours=h0), T - pd.Timedelta(hours=h1)
    inwin = (g.t > start) & (g.t <= end)
    # mid series for markouts (book close as of each candle)
    midc = 0.5 * (bid + ask)
    okb = (bid >= 1) & (ask <= 99) & (ask > bid)
    tm, mm = t[okb], midc[okb]
    # end-of-window book (as of window end)
    k = np.searchsorted(tm, np.datetime64(end), side="right") - 1
    if k < 0:
        return None
    jb = np.where(okb & (t <= np.datetime64(end)))[0][-1]
    end_bid, end_ask = bid[jb], ask[jb]
    lo = np.round(g.price_low.values * 100)
    hi = np.round(g.price_high.values * 100)
    valid = inwin.values & (pb >= 1) & (pa <= 99) & (pa > pb)
    n_quote_min = int(valid.sum())
    sel = valid & ~np.isnan(lo) & (vol > 0)
    if sel.sum() == 0:
        return dict(n=0, n_quote_min=n_quote_min, end_mid=mm[k], end_bid=end_bid, end_ask=end_ask)
    idx = np.where(sel)[0]
    return dict(
        n=len(idx), n_quote_min=n_quote_min,
        t=t[idx], pb=pb[idx], pa=pa[idx], lo=lo[idx], hi=hi[idx], vol=vol[idx], pv60=pv60[idx],
        tm=tm, mm=mm, end_mid=mm[k], end_bid=end_bid, end_ask=end_ask, end_t=np.datetime64(end),
        T=np.datetime64(T),
    )


# ------------------------------------------------------------------ strategies
def quote_params(e, ev_row, s):
    """Per-row fair value (cents) and bid/ask half-widths (cents) for strategy dict s.
    Uses only the previous candle's book / trailing volume and pre-match model output."""
    mid = 0.5 * (e["pb"] + e["pa"])
    spr = e["pa"] - e["pb"]
    if s["fair"] == "mid":
        fair = mid
    elif s["fair"] == "model":
        fair = np.full_like(mid, 100 * ev_row["p_ensemble"])
    elif s["fair"] == "blend":
        z = ev_row["st_a"] + ev_row["st_bm"] * logit(mid / 100) + ev_row["st_bx"] * logit(ev_row["p_ensemble"])
        fair = 100 * sig(z)
    else:
        raise ValueError(s["fair"])
    h = np.full_like(mid, float(s["half"]))
    if s.get("alpha", 0):  # liquidity-aware: at least alpha * Kalshi half-spread
        h = np.maximum(h, s["alpha"] * spr / 2)
    if s.get("lowvol_thr", 0):
        h = h + s.get("lowvol_add", 1) * (e["pv60"] < s["lowvol_thr"])
    hb, ha = h.copy(), h.copy()
    d = s.get("filt_d", 0)
    if d:
        dis = 100 * ev_row["p_ensemble"] - mid  # >0: model says YES is cheap -> our ask is the exposed side
        add = np.inf if s["filt_act"] == "pull" else float(s["filt_act"])
        ha = np.where(dis > 100 * d, ha + add, ha)
        hb = np.where(dis < -100 * d, hb + add, hb)
    return fair, hb, ha


def simulate(e, fair, hb, ha, skew=0.05, size=10, max_inv=100, fill="base"):
    """Event-driven replay. skew in cents per contract of inventory. Returns fill list."""
    n = e["n"]
    pb, pa, lo, hi, vol = e["pb"], e["pa"], e["lo"], e["hi"], e["vol"]
    inv, pos = 0, 0
    fills = []  # (row, side +1 buy/-1 sell, price cents, qty)
    while pos < n:
        r = fair[pos:] - skew * inv
        b = np.minimum(np.floor(r - hb[pos:] + 1e-9), pa[pos:] - 1)
        a = np.maximum(np.ceil(r + ha[pos:] - 1e-9), pb[pos:] + 1)
        L, H = lo[pos:], hi[pos:]
        if fill == "strict":
            cb, ca = L < b, H > a
        elif fill == "base":
            cb = (L < b) | ((L == b) & (b > pb[pos:]))
            ca = (H > a) | ((H == a) & (a < pa[pos:]))
        elif fill == "lenient":
            cb, ca = L <= b, H >= a
        else:
            raise ValueError(fill)
        cb &= (b >= 1) & (inv < max_inv)
        ca &= (a <= 99) & (inv > -max_inv)
        hit = np.flatnonzero(cb | ca)
        if len(hit) == 0:
            break
        k = hit[0]
        j = pos + k
        if cb[k]:
            q = int(min(size, max_inv - inv, vol[j]))
            if q > 0:
                inv += q
                fills.append((j, 1, b[k], q))
        if ca[k] and inv > -max_inv:
            q = int(min(size, inv + max_inv, vol[j]))
            if q > 0:
                inv -= q
                fills.append((j, -1, a[k], q))
        pos = j + 1
    return fills


def mid_asof(e, times):
    k = np.searchsorted(e["tm"], times, side="right") - 1
    return e["mm"][np.maximum(k, 0)]


def summarize(e, fills, y, detail=False):
    """Per-event PnL and its decomposition, all in dollars. Inventory is held to settlement."""
    out = dict(n_fills=len(fills), volume=0, final_inv=0, pnl=0.0, maker_fee=0.0, spread_cap=0.0,
               mk1=0.0, mk5=0.0, mk30=0.0, mk_end=0.0, settle_drift=0.0, pnl_mtm_end=0.0, pnl_liq_end=0.0,
               gross_buy=0, gross_sell=0)
    if not fills:
        return out, None
    f = np.array(fills, dtype=float)
    j, s, p, q = f[:, 0].astype(int), f[:, 1], f[:, 2], f[:, 3]
    m0 = 0.5 * (e["pb"][j] + e["pa"][j])
    tf = e["t"][j]
    one = np.timedelta64(1, "m")
    m1, m5, m30 = (mid_asof(e, np.minimum(tf + h * one, e["end_t"] + 0 * one)) for h in (1, 5, 30))
    # markouts are capped at the window end so they never look past the quoting window
    mend = e["end_mid"]
    w = q * s / 100.0
    inv = int((q * s).sum())
    out.update(
        volume=int(q.sum()), final_inv=inv,
        pnl=float((w * (100 * y - p)).sum()),
        maker_fee=float((q * fee(p / 100, MAKER)).sum()),
        spread_cap=float((w * (m0 - p)).sum()),
        mk1=float((w * (m1 - m0)).sum()), mk5=float((w * (m5 - m0)).sum()), mk30=float((w * (m30 - m0)).sum()),
        mk_end=float((w * (mend - m0)).sum()),
        settle_drift=float((w * (100 * y - m0)).sum()),
        gross_buy=int(q[s > 0].sum()), gross_sell=int(q[s < 0].sum()),
    )
    out["pnl_mtm_end"] = out["spread_cap"] + out["mk_end"]
    # flatten at the window-end book as a taker (sell at bid if long, buy at ask if short), with taker fee
    if inv > 0:
        px = e["end_bid"] / 100
    else:
        px = e["end_ask"] / 100
    cash = float((-w * p).sum())
    out["pnl_liq_end"] = cash + inv * px - abs(inv) * fee(px, TAKER)
    det = None
    if detail:
        det = pd.DataFrame(dict(t=tf, side=s.astype(int), price=p, qty=q, m0=m0, m1=m1, m5=m5, m30=m30,
                                m_end=mend, kal_bid=e["pb"][j], kal_ask=e["pa"][j],
                                mins_to_T=(e["T"] - tf) / one))
    return out, det


# ------------------------------------------------------------------ grid
def strategy_grid():
    S = []
    # (a)+(d) mid-centered with inventory skew / limits
    for h in (1, 2, 3):
        for sk in (0.0, 0.05, 0.1, 0.2):
            for mi in (50, 100, 200):
                S.append(dict(family="mid", fair="mid", half=h, skew=sk, max_inv=mi))
    # (b) model-as-filter around the mid
    for h in (1, 2, 3):
        for d in (0.02, 0.04, 0.06, 0.08):
            for act in (1, 2, "pull"):
                S.append(dict(family="filter", fair="mid", half=h, skew=0.05, max_inv=100, filt_d=d, filt_act=act))
    # (c) blend-centered (rolling stack, earlier months only) and pure model-centered reference
    for h in (1, 2, 3):
        for sk in (0.0, 0.05, 0.1):
            S.append(dict(family="blend", fair="blend", half=h, skew=sk, max_inv=100))
    for h in (1, 2, 3):
        S.append(dict(family="model", fair="model", half=h, skew=0.05, max_inv=100))
    # (e) liquidity-aware widths
    for h in (1, 2):
        for al in (0.5, 1.0, 1.5):
            for thr in (0, 200, 1000):
                S.append(dict(family="liq", fair="mid", half=h, skew=0.05, max_inv=100, alpha=al,
                              lowvol_thr=thr, lowvol_add=1))
    for s in S:
        s["name"] = strat_name(s)
    return S


def strat_name(s):
    parts = [s["fair"], f"h{s['half']}", f"sk{s['skew']}", f"inv{s['max_inv']}"]
    if s.get("filt_d"):
        parts.append(f"d{s['filt_d']}-{s['filt_act']}")
    if s.get("alpha"):
        parts.append(f"a{s['alpha']}-v{s.get('lowvol_thr', 0)}")
    return "|".join(parts)
