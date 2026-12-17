"""WS21: forward test of the ws3 model filter (early window) on Kalshi ATP events after the freeze.
ws19's "already played at the event" coefficient (H1) is logged alongside as a secondary.

Everything is fixed in PROTOCOL.md (frozen 2026-12-09). Only events settling on or after FREEZE
count. Re-run after every data refresh (README.md); each run appends to results/ledger.csv.

    python M3/ws21_forward/forward.py            # forward events only (the real test)
    python M3/ws21_forward/forward.py --dry-run  # same code on events before FREEZE (pipeline check + power)
"""
from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import importlib.util
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results"
sys.path.insert(0, str(ROOT / "M3/ws3_mm"))
import mmsim as M  # noqa: E402

sys.path.insert(0, str(ROOT / "M3"))
from kalshi_bench import kalshi  # noqa: E402


def _load(name, path):  # by path: several workstreams have an analyze.py
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S2 = _load("ws19_stage2", ROOT / "M3/ws19_screen/stage2.py")
A = S2.A

FREEZE = pd.Timestamp("2026-12-10")  # settlement (UTC) on or after this date
C_PLAYED = 0.095  # stage-1 coefficient, not refitted
B = 2000
CHECKPOINTS = [pd.Timestamp("2027-04-01"), pd.Timestamp("2027-08-01"), pd.Timestamp("2027-12-01")]
Z_INTERIM, Z_FINAL = 3.09, 1.96  # Haybittle-Peto: interim one-sided p < 0.001, final one-sided p < 0.025
PLAY_MONTHS = [3, 7, 10.5]  # months of tour play before each checkpoint (season starts ~2026-12-29)
# ws3's training-selected early-window strategies (M3/ws3_mm/results/selected_strategies.csv)
BASELINE = dict(fair="mid", half=3, skew=0.05, max_inv=100)
FILTER = dict(fair="mid", half=2, skew=0.05, max_inv=100, filt_d=0.04, filt_act="pull")
WINDOW = "early"
FROZEN_FILES = ["M3/ws21_forward/forward.py", "M3/ws3_mm/mmsim.py", "M3/ws19_screen/stage2.py",
                "M3/ws19_screen/analyze.py"]


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def frozen_hashes():
    """{file: hash} as recorded in PROTOCOL.md's 'Frozen code' table."""
    out, f = {}, HERE / "PROTOCOL.md"
    if not f.exists():
        return out
    for line in f.read_text(encoding="utf-8").splitlines():
        parts = [p.strip(" `") for p in line.split("|")]
        if len(parts) >= 4 and parts[1] in FROZEN_FILES:
            out[parts[1]] = parts[2]
    return out


# ------------------------------------------------------------------ samples
def edition(tourney, start):
    return "atp " + tourney.astype(str) + " " + start.astype(str)


def atp_events(L=None):
    """Kalshi ATP events with a valid book at T, x_played oriented YES - NO (TML features)."""
    p = pd.read_pickle(ROOT / "M3/cache/preds.pkl")
    ok = (p.bid >= 0.01) & (p.ask <= 0.99) & (p.spread > 0) & (p.spread <= 0.10) & (p.quote_age_min <= 120)
    p = p[ok].copy().reset_index(drop=True)
    L = S2.tml_long() if L is None else L
    need = set(zip(p.match_key, p.p1)) | set(zip(p.match_key, p.p2))
    F = S2.tml_features(L, need)
    yes = np.where(p.yes_is_p1, p.p1, p.p2)
    no = np.where(p.yes_is_p1, p.p2, p.p1)
    fy = [F.get((k, a), (np.nan,) * 3)[0] for k, a in zip(p.match_key, yes)]
    fn = [F.get((k, b), (np.nan,) * 3)[0] for k, b in zip(p.match_key, no)]
    p["x_played"] = np.array(fy) - np.array(fn)
    p["sample"], p["p"], p["edition"] = "kalshi_atp", p.mid, edition(p.tourney, p.tourney_start)
    return p.dropna(subset=["x_played"])


def wta_events():
    """Kalshi WTA events with a valid book at start - 15 min (ws19 stage-2 definition)."""
    w = pd.read_pickle(ROOT / "M3/ws16_edges/cache/wta_events.pkl").sort_values("start").reset_index(drop=True)
    d = S2.kalshi_wta()  # keeps the index of the start-sorted frame above
    assert d.index.isin(w.index).all()
    d["settle"] = w.loc[d.index, "settle"]
    d["event_ticker"] = w.loc[d.index, "event_ticker"]
    return d


def split(d, dry):
    return d[d.settle < FREEZE] if dry else d[d.settle >= FREEZE]


# ------------------------------------------------------------------ maker replay
def maker(atp, candles):
    """Per-event early-window PnL for baseline, ws3 filter and filter + H1 (base fill)."""
    ev, coef = M.load_events()
    ev = ev.merge(atp[["event_ticker", "x_played", "edition"]], on="event_ticker", how="inner")
    rows = []
    for r in ev.itertuples(index=False):
        g = candles.get(r.ticker)
        if g is None:
            continue
        e = M.prep_event(g, r.T, WINDOW)
        if e is None:
            continue
        row = dict(p_ensemble=r.p_ensemble)
        row_h1 = dict(p_ensemble=A.sigmoid(A.logit(np.array([r.p_ensemble])) + C_PLAYED * r.x_played)[0])
        out = dict(event_ticker=r.event_ticker, settle=r.settle, edition=r.edition, x_played=r.x_played)
        for lab, s, rw in (("baseline", BASELINE, row), ("filter", FILTER, row), ("filter_h1", FILTER, row_h1)):
            if e["n"] == 0:
                res = M.summarize(e, [], r.y)[0]
            else:
                fair, hb, ha = M.quote_params(e, rw, s)
                res = M.summarize(e, M.simulate(e, fair, hb, ha, skew=s["skew"], max_inv=s["max_inv"]), r.y)[0]
            out[f"{lab}_pnl"] = res["pnl"]
            out[f"{lab}_pnl_maker"] = res["pnl"] - res["maker_fee"]
            out[f"{lab}_pnl_liq"] = res["pnl_liq_end"]
            out[f"{lab}_volume"] = res["volume"]
        rows.append(out)
    return pd.DataFrame(rows)


def paired(d, a, b, B=B):
    """mean(a - b) per event with an edition-cluster bootstrap; n_active = events where a != b."""
    x = (d[a] - d[b]).to_numpy()
    est = x.mean()
    cl = A.Clusters(d.edition.to_numpy())
    bs = np.array([x[ii].mean() for ii in (cl.sample() for _ in range(B))])
    se = bs.std()
    return dict(n=len(d), n_active=int((x != 0).sum()), est=est, se=se,
                ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), z=est / se if se > 0 else np.nan)


def h1_test(d, B=B):
    r = S2.pooled_test(d, "x_played", B=B)
    return dict(n=r["n"], n_active=r["n_active"], est=r["c"], se=r["se"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"],
                z=r["c"] / r["se"])


# ------------------------------------------------------------------ main
def formal_cutoff(data_through):
    """latest checkpoint the data has passed (formal look uses events settled before it), else None."""
    past = [c for c in CHECKPOINTS if data_through >= c]
    return past[-1] if past else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="run on events before FREEZE (not the test)")
    args = ap.parse_args()
    dry = args.dry_run
    OUT.mkdir(exist_ok=True)
    tag = "dryrun" if dry else "forward"
    log = open(OUT / f"{tag}_log.txt", "w", encoding="utf-8")

    def say(*a):
        print(*a)
        print(*a, file=log, flush=True)

    rec = frozen_hashes()
    changed = [f for f in FROZEN_FILES if rec.get(f) != sha(f)]
    if changed and not dry:
        say(f"WARNING: frozen code changed since PROTOCOL.md: {changed}. Results below are not the pre-registered test.")

    atp = split(atp_events(), dry)
    wta = split(wta_events(), dry)
    kal = pd.concat([atp[["sample", "edition", "p", "y", "x_played", "settle"]],
                     wta[["sample", "edition", "p", "y", "x_played", "settle"]]], ignore_index=True)
    kal["y"] = kal.y.astype(float)
    candles = kalshi.load_candles(atp.ticker)
    mk = maker(atp, candles) if len(atp) else pd.DataFrame(columns=["settle"])
    mk = split(mk, dry)
    say(f"{tag}: {len(atp)} ATP + {len(wta)} WTA events; {len(mk)} ATP events with an early-window replay")
    if len(mk) < 30:
        say("fewer than 30 replayed ATP events: nothing to test yet")
        return
    mk.to_csv(OUT / f"{tag}_maker_per_event.csv", index=False)
    data_through = mk.settle.max()
    say(f"settled {mk.settle.min()} .. {data_through}")

    # primary: one test, one-sided. Formal decisions only at checkpoints, on events settled before them.
    cut = None if dry else formal_cutoff(data_through)
    look = mk if cut is None else mk[mk.settle < cut]
    p1 = dict(test="P1 maker: ws3 filter - baseline, $/event (ATP early window, base fill, no fee)",
              **paired(look, "filter_pnl", "baseline_pnl"))
    p1["p_one_sided"] = norm.sf(p1["z"])
    if cut is None:
        p1["look"], p1["decision"] = "monitoring (no checkpoint passed)", "none"
    else:
        last = cut == CHECKPOINTS[-1]
        thr = Z_FINAL if last else Z_INTERIM
        p1["look"] = f"checkpoint {cut.date()} ({'final' if last else 'interim'}, z >= {thr})"
        p1["decision"] = "reject H0: filter beats baseline" if p1["z"] >= thr else ("fail to reject (final)" if last else "continue")
    prim = pd.DataFrame([p1])
    say(f"\n== PRIMARY (one-sided; interim z >= {Z_INTERIM}, final z >= {Z_FINAL})")
    say(prim.round(4).to_string(index=False))

    sec = [dict(test="S1 maker: filter - baseline, all events to date", **paired(mk, "filter_pnl", "baseline_pnl")),
           dict(test="S2 maker: filter - baseline, with maker fee", **paired(mk, "filter_pnl_maker", "baseline_pnl_maker")),
           dict(test="S3 maker: filter - baseline, flattened at T-6h", **paired(mk, "filter_pnl_liq", "baseline_pnl_liq")),
           dict(test="S4 maker: filter alone, $/event", **paired(mk.assign(zero=0.0), "filter_pnl", "zero")),
           dict(test="S5 maker: filter+H1 - filter (descriptive)", **paired(mk, "filter_h1_pnl", "filter_pnl"))]
    if kal.x_played.ne(0).sum() >= 20:
        sec.append(dict(test="S6 H1 coefficient (Kalshi ATP + WTA)", **h1_test(kal, B=1000)))
        for s in ("kalshi_atp", "kalshi_wta"):
            g = kal[kal["sample"] == s]
            if g.x_played.ne(0).sum() >= 20:
                sec.append(dict(test=f"S6 H1 coefficient, {s} only", **h1_test(g, B=1000)))
    if not dry:  # pooled with the stage-2 sample (already seen; descriptive only)
        s2 = pd.read_pickle(ROOT / "M3/ws19_screen/cache/stage2_sample.pkl")
        s2 = s2[s2["sample"].str.startswith("kalshi")][["sample", "edition", "p", "y", "x_played"]]
        sec.append(dict(test="S7 H1 coefficient, stage 2 + forward (descriptive)",
                        **h1_test(pd.concat([s2, kal.drop(columns="settle")], ignore_index=True), B=1000)))
    sec = pd.DataFrame(sec)
    sec["p_one_sided"] = norm.sf(sec.z)
    say("\n== SECONDARY (uncorrected)")
    say(sec.round(4).to_string(index=False))

    if dry:  # power at each checkpoint: dry-run SE scaled to the forward event count
        say("\n== POWER (dry run only; events per month of play from the dry run)")
        per_month = len(mk) / max((mk.settle.max() - mk.settle.min()).days / 30.4, 1)
        for eff, lab in ((p1["est"], "dry-run effect"), (p1["est"] / 2, "half the dry-run effect")):
            for c, months in zip(CHECKPOINTS, PLAY_MONTHS):
                se = p1["se"] * np.sqrt(len(mk) / (per_month * months))
                thr = Z_FINAL if c == CHECKPOINTS[-1] else Z_INTERIM
                say(f"  {lab} {eff:+.3f}: {c.date()} (~{per_month * months:.0f} events) SE {se:.3f}, "
                    f"P(z >= {thr}) = {norm.sf(thr - eff / se):.2f}")
    else:
        run = pd.concat([prim.assign(kind="primary"), sec.assign(kind="secondary")], ignore_index=True)
        run.insert(0, "data_through", data_through)
        run.insert(0, "run_date", pd.Timestamp.now().normalize())
        run["code_matches_protocol"] = not changed
        led = OUT / "ledger.csv"
        run.to_csv(led, mode="a", header=not led.exists(), index=False)
        say(f"\nappended {len(run)} rows to {led.relative_to(ROOT)}")
    log.close()


if __name__ == "__main__":
    main()
