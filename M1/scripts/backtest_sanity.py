"""Milestone-1 sanity backtest for the domain-specific model.

Not the official evaluation (that is Milestone 2/3 with Lucy's baselines and metrics);
this only checks that the model is sane and tunes its few hyper-parameters on a
validation year before touching the test period.

  validation : hard-court, tour-level charted matches in 2024 (tuning)
  test       : hard-court, tour-level charted matches 2025-01-01 .. latest (out of sample)
Ratings are refit at the start of every month using only points from before that date
(walk-forward, no look-ahead).

Usage:
  python scripts/backtest_sanity.py --mcp ../data/tennis_MatchChartingProject --out results/
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import warnings
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*failed to converge.*")

from paris_forecast.data import load_all  # noqa: E402
from paris_forecast.markov import MatchFormat, match_win_prob  # noqa: E402
from paris_forecast.model import ForecasterConfig, ParisForecaster, inplay_probs  # noqa: E402
from paris_forecast.ratings import RatingConfig  # noqa: E402


# ------------------------------------------------------------------ metrics
def brier(p, y):
    return float(np.mean((p - y) ** 2))


def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def accuracy(p, y):
    return float(np.mean((p > 0.5) == (y == 1)))


def calib_table(p, y, bins=(0, .2, .35, .5, .65, .8, 1.0)):
    # fold to the favourite's perspective for a compact table
    q = np.where(p >= 0.5, p, 1 - p)
    z = np.where(p >= 0.5, y, 1 - y)
    cut = pd.cut(q, [0.5, .6, .7, .8, .9, 1.0], include_lowest=True)
    t = pd.DataFrame({"bin": cut, "pred": q, "fav_won": z}).groupby("bin", observed=True).agg(
        n=("pred", "size"), mean_pred=("pred", "mean"), win_rate=("fav_won", "mean"))
    return t.reset_index().astype({"bin": str})


# -------------------------------------------------------------- utilities
def eval_matches(matches, start, end, surface="Hard"):
    e = matches[(matches["date"] >= start) & (matches["date"] < end)
                & matches["tour_level"] & matches["p1_wins"].notna()
                & (matches["surface"] == surface)].copy()
    if "evaluation_eligible" in e:
        e = e[e["evaluation_eligible"]].copy()
    e["month"] = e["date"].dt.to_period("M").dt.to_timestamp()
    return e


def walk_forward_serve_probs(serve, ev, rcfg: RatingConfig, refit="MS"):
    """pA/pB (raw, uncalibrated) for every eval match with monthly refits."""
    rows = []
    key = "month" if refit == "MS" else "quarter"
    if key == "quarter":
        ev = ev.assign(quarter=ev["date"].dt.to_period("Q").dt.to_timestamp())
    for asof, grp in ev.groupby(key):
        f = ParisForecaster(ForecasterConfig(rating=rcfg, k_gap=1.0)).fit(serve, asof)
        for r in grp.itertuples(index=False):
            pA, pB = f.serve_probs(r.p1, r.p2, r.surface, bool(r.indoor))
            rows.append((r.match_id, pA, pB))
    return pd.DataFrame(rows, columns=["match_id", "pA_raw", "pB_raw"])


def apply_k(pA, pB, k):
    m = 0.5 * (pA + pB)
    h = 0.5 * (pA - pB) * k
    return np.clip(m + h, 1e-4, 1 - 1e-4), np.clip(m - h, 1e-4, 1 - 1e-4)


def match_probs(df, k):
    pA, pB = apply_k(df["pA_raw"].values, df["pB_raw"].values, k)
    out = np.empty(len(df))
    for i, (a, b, bo, rule) in enumerate(zip(pA, pB, df["best_of"].values,
                                             df["final_set_rule"].values)):
        out[i] = match_win_prob(a, b, MatchFormat(int(bo), rule), A_serves_first=True)
    return out


def best_k(df, grid=np.round(np.arange(0.3, 1.31, 0.05), 2)):
    y = df["p1_wins"].values
    scores = [(logloss(match_probs(df, k), y), k) for k in grid]
    return min(scores)


# ------------------------------------------------------------------- Elo ref
def elo_reference(matches, ev, k_base=250, offset=5, shape=0.4):
    """FiveThirtyEight-style Elo on charted match outcomes (reference only)."""
    hist = matches[matches["p1_wins"].notna()].sort_values("date")
    rating, count = {}, {}
    preds = {}
    ev_ids = set(ev["match_id"])
    for r in hist.itertuples(index=False):
        a, b = r.p1, r.p2
        ra, rb = rating.get(a, 1500.0), rating.get(b, 1500.0)
        pa = 1 / (1 + 10 ** ((rb - ra) / 400))
        if r.match_id in ev_ids:
            preds[r.match_id] = pa
        y = float(r.p1_wins)
        ka = k_base / (count.get(a, 0) + offset) ** shape
        kb = k_base / (count.get(b, 0) + offset) ** shape
        rating[a] = ra + ka * (y - pa)
        rating[b] = rb - kb * (y - pa)
        count[a] = count.get(a, 0) + 1
        count[b] = count.get(b, 0) + 1
    return ev["match_id"].map(preds).values


def summarize(name, p, y):
    return {"model": name, "n": int(len(y)), "brier": brier(p, y), "log_loss": logloss(p, y),
            "accuracy": accuracy(p, y)}


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcp", nargs="+", default=["../data/tennis_MatchChartingProject"],
                    help="one or more data directories, e.g. data/processed data/web2026")
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="smaller tuning grid")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    matches, points, serve = load_all(*args.mcp)
    print(f"loaded {len(matches)} matches, {len(points)} points in {time.time()-t0:.0f}s")

    val = eval_matches(matches, "2024-01-01", "2025-01-01")
    test = eval_matches(matches, "2025-01-01", "2027-01-01")
    print(f"validation matches: {len(val)}  test matches: {len(test)} "
          f"(indoor {int(test['indoor'].sum())})")

    # ---------------- stage 1: tune ratings (quarterly refits on validation)
    base = RatingConfig()
    grid = {
        "half_life_days": [60, 90, 180, 365],
        "C": [0.005, 0.01, 0.03, 0.1],
        "indoor_effects": [False, True],
    }
    if args.quick:
        grid = {"half_life_days": [365], "C": [0.03, 0.1], "indoor_effects": [False, True]}
    results = []
    for hl, C, ind in itertools.product(*grid.values()):
        cfg = replace(base, half_life_days=hl, C=C, indoor_effects=ind)
        sp = walk_forward_serve_probs(serve, val, cfg, refit="QS")
        df = val.merge(sp, on="match_id")
        ll, k = best_k(df)
        results.append({"half_life_days": hl, "C": C, "indoor_effects": ind, "k": k,
                        "val_log_loss": ll})
        print(f"  hl={hl:4d} C={C:<5} indoor={ind!s:5} -> k={k:.2f} logloss={ll:.4f}")
    tune = pd.DataFrame(results).sort_values("val_log_loss")
    best = tune.iloc[0]
    cfg = replace(base, half_life_days=int(best.half_life_days), C=float(best.C),
                  indoor_effects=bool(best.indoor_effects))

    # surface weights (stage 2)
    sw_res = []
    for w_oh, w_c in itertools.product([0.6, 0.8, 1.0], [0.2, 0.4, 0.7]):
        c2 = replace(cfg, w_outdoor_hard=w_oh, w_clay=w_c)
        sp = walk_forward_serve_probs(serve, val, c2, refit="QS")
        ll, k = best_k(val.merge(sp, on="match_id"))
        sw_res.append({"w_outdoor_hard": w_oh, "w_clay": w_c, "k": k, "val_log_loss": ll})
        print(f"  w_outdoor_hard={w_oh} w_clay={w_c} -> k={k:.2f} logloss={ll:.4f}")
    sw = pd.DataFrame(sw_res).sort_values("val_log_loss").iloc[0]
    cfg = replace(cfg, w_outdoor_hard=float(sw.w_outdoor_hard), w_clay=float(sw.w_clay))

    # final k on validation with monthly refits (same protocol as test)
    sp_val = walk_forward_serve_probs(serve, val, cfg)
    dval = val.merge(sp_val, on="match_id")
    _, k_star = best_k(dval)
    print(f"chosen rating config: {cfg}  k={k_star}")

    # ---------------- in-play prior strength n0 (validation, indoor+outdoor hard)
    rng = np.random.default_rng(0)
    vsub = dval.sample(min(250, len(dval)), random_state=1)
    n0_res = []
    pts_by_match = {k: g for k, g in points[points["state_ok"]].groupby("match_id")}
    for n0 in [None, 25, 50, 100, 200, 400, 800]:
        ll_list, br_list = [], []
        for r in vsub.itertuples(index=False):
            g = pts_by_match.get(r.match_id)
            if g is None or len(g) < 20:
                continue
            pA, pB = apply_k(np.array([r.pA_raw]), np.array([r.pB_raw]), k_star)
            fmt = MatchFormat(int(r.best_of), r.final_set_rule)
            pr = inplay_probs(pA[0], pB[0], g, fmt, n0)
            y = float(r.p1_wins)
            ok = ~np.isnan(pr)
            ll_list.append(logloss(pr[ok], np.full(ok.sum(), y)))
            br_list.append(brier(pr[ok], np.full(ok.sum(), y)))
        n0_res.append({"n0": "static" if n0 is None else n0,
                       "val_inplay_log_loss": float(np.mean(ll_list)),
                       "val_inplay_brier": float(np.mean(br_list))})
        print(f"  n0={n0}: in-play logloss={np.mean(ll_list):.4f} brier={np.mean(br_list):.4f}")
    n0_df = pd.DataFrame(n0_res)
    numeric = n0_df[n0_df["n0"] != "static"]
    n0_star = int(numeric.sort_values("val_inplay_log_loss").iloc[0]["n0"])
    _ = rng

    # ---------------- test: walk-forward, monthly refits
    sp_test = walk_forward_serve_probs(serve, test, cfg)
    dtest = test.merge(sp_test, on="match_id")
    dtest["p_model"] = match_probs(dtest, k_star)
    dtest["p_model_uncal"] = match_probs(dtest, 1.0)
    dtest["p_elo_ref"] = elo_reference(matches, dtest)
    y = dtest["p1_wins"].values.astype(float)

    rows = []
    for sub_name, mask in [("all hard", np.ones(len(dtest), bool)),
                           ("indoor hard", dtest["indoor"].values),
                           ("Paris Masters 2025", (dtest["tournament"] == "Paris Masters").values)]:
        if mask.sum() == 0:
            continue
        for name, col in [("domain model (calibrated)", "p_model"),
                          ("domain model (k=1, uncalibrated)", "p_model_uncal"),
                          ("Elo on charted outcomes (reference)", "p_elo_ref"),
                          ("coin flip", None)]:
            p = np.full(mask.sum(), 0.5) if col is None else dtest.loc[mask, col].values
            r = summarize(name, p, y[mask])
            r["subset"] = sub_name
            rows.append(r)
    pre = pd.DataFrame(rows)[["subset", "model", "n", "brier", "log_loss", "accuracy"]]
    print(pre.to_string(index=False))

    # ---------------- test in-play (all charted test matches, by phase of match)
    inplay_rows = []
    for r in dtest.itertuples(index=False):
        g = pts_by_match.get(r.match_id)
        if g is None or len(g) < 20:
            continue
        pA, pB = apply_k(np.array([r.pA_raw]), np.array([r.pB_raw]), k_star)
        fmt = MatchFormat(int(r.best_of), r.final_set_rule)
        dyn = inplay_probs(pA[0], pB[0], g, fmt, n0_star)
        stat = inplay_probs(pA[0], pB[0], g, fmt, None)
        frac = np.arange(len(g)) / len(g)
        for f_, a_, b_ in zip(frac, dyn, stat):
            inplay_rows.append((r.match_id, bool(r.indoor), f_, a_, b_, float(r.p1_wins),
                                r.p_model))
    ip = pd.DataFrame(inplay_rows, columns=["match_id", "indoor", "frac", "p_dyn", "p_static",
                                            "y", "p_pre"]).dropna()
    ip["phase"] = pd.cut(ip["frac"], [0, .25, .5, .75, 1.0], include_lowest=True,
                         labels=["0-25%", "25-50%", "50-75%", "75-100%"])
    ipt = []
    for ph, g in ip.groupby("phase", observed=True):
        ipt.append({"phase": str(ph), "points": len(g),
                    "brier_inplay_updated": brier(g.p_dyn, g.y),
                    "brier_inplay_static_p": brier(g.p_static, g.y),
                    "brier_prematch_only": brier(g.p_pre, g.y)})
    ipt = pd.DataFrame(ipt)
    print(ipt.to_string(index=False))

    calib = calib_table(dtest["p_model"].values, y)
    print(calib.to_string(index=False))

    # ---------------- save
    tune.to_csv(out / "tuning_ratings.csv", index=False)
    pd.DataFrame(sw_res).to_csv(out / "tuning_surface_weights.csv", index=False)
    n0_df.to_csv(out / "tuning_inplay_n0.csv", index=False)
    pre.to_csv(out / "test_prematch_metrics.csv", index=False)
    ipt.to_csv(out / "test_inplay_metrics_by_phase.csv", index=False)
    calib.to_csv(out / "test_calibration.csv", index=False)
    dtest[["match_id", "date", "tournament", "round", "indoor", "p1", "p2", "p1_wins",
           "pA_raw", "pB_raw", "p_model", "p_elo_ref"]].to_csv(
        out / "test_predictions.csv", index=False)
    chosen = {"rating": asdict(cfg), "k_gap": k_star, "n0": n0_star,
              "data_through": str(matches["date"].max().date())}
    (out / "chosen_config.json").write_text(json.dumps(chosen, indent=2))
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
