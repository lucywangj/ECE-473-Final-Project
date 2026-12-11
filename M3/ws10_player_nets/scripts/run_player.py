"""Josh's fair test (exp_rg2026_history.py) for one ATP player: tune on his charted Kalshi matches before
2026-03-01, score the untuned / "speed and sharpness" / "all beliefs" settings on his charted matches from
2026-03-01 on (in play) and on all his Kalshi matches from then (pre-match).

    python -I M3/ws10_player_nets/scripts/run_player.py --player "Jannik Sinner" [--smoke] [--rebuild-cases]

Writes ONLY to results/players/<slug>/ (or results/smoke/<slug>/ with --smoke): cases.pkl, cases.json, run.log,
beliefs_from_data.csv, time_of_day.csv, beliefs_table.csv, tuning_log.csv, configs.json, checkpoints.csv,
prematch.csv, summary.csv. Every shared artifact (serve rows, results stream, point table, pretrained networks,
per-player pressure models, Kalshi bundles) is read-only here, so several players can run at once.
Resumable: cases are cached in the player's folder, and a finished player (summary.csv present) is skipped.
--smoke: build cases, the data-says table, the untuned model and stage A only (one pass), then stop.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tennis_kalshi.config import INTERIM, OUTPUTS, PROCESSED, TEST_SPLIT, TUNE_START  # noqa: E402
from tennis_kalshi.data.results import results_stream  # noqa: E402
from tennis_kalshi.experiments import player_vs_kalshi as PVK  # noqa: E402
from tennis_kalshi.experiments.beliefs_data import temperament_estimates, time_of_day  # noqa: E402
from tennis_kalshi.features.build import serve_table, with_target_context  # noqa: E402
from tennis_kalshi.names import norm_name  # noqa: E402
from tennis_kalshi.pipeline import pressure_model  # noqa: E402
from exp_rg2026 import FREE_GRID, LEARN_GRID, NET_GRID, Tuner, scores  # noqa: E402

warnings.filterwarnings("ignore")
MIN_TUNE, MIN_TEST = 8, 5


def build_cases(key, rows, rs, rebuild, folder):
    path = folder / "cases.pkl"
    if path.exists() and not rebuild:
        return pickle.loads(path.read_bytes())
    pts = pd.read_parquet(INTERIM / "mcp_points.parquet")
    out = {"tune": [], "test": [], "tune_prematch": [], "test_prematch": [], "skipped": []}
    for grp, lo, hi in (("tune", TUNE_START, TEST_SPLIT), ("test", TEST_SPLIT, None)):
        for e in PVK.target_events(after=lo, before=hi):
            try:
                c = PVK.build_case(e, rows, pts, rs)
            except (ValueError, KeyError) as err:
                out["skipped"].append((e, str(err)[:120]))
                c = None
            if c is not None:
                c.aligned.cm.bundle = None
                out[grp].append(c)
            try:
                pc = PVK.build_precase(e, rows, rs)
            except (ValueError, KeyError) as err:
                out["skipped"].append((e, "pre: " + str(err)[:120]))
                pc = None
            if pc is not None:
                out[f"{grp}_prematch"].append(pc)
    path.write_bytes(pickle.dumps(out))
    return out


def data_says(est: pd.DataFrame, tod: pd.DataFrame, rows: pd.DataFrame) -> dict:
    """Josh's export_rg2026_page.py: what his record says about every free belief (estimate, se)."""
    surf = rows.groupby("canon")["surface"].agg(lambda x: x.mode().iloc[0])
    tod = tod.copy()
    tod["surface"] = tod["canon"].map(surf)

    def wmean(x, w):
        x, w = np.asarray(x, float), np.asarray(w, float)
        if w.sum() == 0:
            return np.nan, np.nan
        m = np.average(x, weights=w)
        return m, math.sqrt(np.sum(w ** 2 * (x - m) ** 2)) / w.sum()

    data = {k: (float(est.loc[k, "estimate"]), float(est.loc[k, "se"])) for k in est.index}
    if len(tod):
        data["srv_shift"] = wmean(tod["srv_resid"], tod["srv_n"])
        data["ret_shift"] = wmean(tod["ret_resid"], tod["ret_n"])
        both = (tod["srv_resid"] * tod["srv_n"] + tod["ret_resid"] * tod["ret_n"]) / (tod["srv_n"] + tod["ret_n"])
        n = tod["srv_n"] + tod["ret_n"]
        for k, mask in (("surface_shift", tod["surface"] == "Clay"), ("morning_shift", tod["local_hour"] < 13)):
            a, sa = wmean(both[mask], n[mask])
            b, sb = wmean(both[~mask], n[~mask])
            data[k] = (a - b, math.hypot(sa, sb))
    return data


class _Tee:
    def __init__(self, *s):
        self.s = s

    def write(self, x):
        for f in self.s:
            f.write(x)
            f.flush()

    def flush(self):
        for f in self.s:
            f.flush()


def main(name: str, rebuild: bool, smoke: bool = False) -> None:
    torch.set_num_threads(2)
    key = norm_name(name)
    out = OUTPUTS / ("smoke" if smoke else "players") / key.replace(" ", "_")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.csv").exists() and not rebuild:
        print(f"{name}: done already", flush=True)
        return
    sys.stdout = _Tee(sys.__stdout__, open(out / "run.log", "a"))
    if not (PROCESSED / f"pressure_model_{key.replace(' ', '_')}.pkl").exists():
        raise SystemExit("shared pressure model missing: run scripts/build_shared.py first")
    t0 = time.time()
    PVK.set_target(key)
    rows = with_target_context(serve_table(), key)
    rs = results_stream()
    pm = pressure_model(target_key=key)
    cache = OUTPUTS / "players" / key.replace(" ", "_")         # the smoke run fills the real run's case cache
    cache.mkdir(parents=True, exist_ok=True)
    cases = build_cases(key, rows, rs, rebuild, cache)
    n = {k: len(v) for k, v in cases.items()}
    print(name, n, f"{time.time() - t0:.0f}s", flush=True)
    (out / "cases.json").write_text(json.dumps({"counts": n, "skipped": cases["skipped"]}, indent=1))

    # ---- what the data says (before the test period) --------------------------------------------
    pts = pd.read_parquet(INTERIM / "mcp_points.parquet")
    est = temperament_estimates(pts, pm, key, TEST_SPLIT, reps=20)
    est.to_csv(out / "beliefs_from_data.csv")
    tod = time_of_day(PVK.Ours(PVK.NetSpec(cutoff="pre_event"), rows, pm),
                      PVK.target_events(after=TUNE_START, before=TEST_SPLIT), rows, rs, key)
    tod.to_csv(out / "time_of_day.csv", index=False)
    data = data_says(est, tod, rows)

    # ---- the search (exp_rg2026_history.py) ------------------------------------------------------
    tu = Tuner(rows, pm, cases["tune"])
    blind = (PVK.NetSpec(), PVK.Beliefs())
    configs = {"untuned": blind}
    if len(cases["tune"]) >= MIN_TUNE:
        tu.eval(*blind, "blind", "main pipeline settings")
        spec, b, _ = tu.descend(*blind, NET_GRID, "A: data inputs and network", "net", max_passes=1)
        print(f"A done in {time.time() - t0:.0f}s: {spec}", flush=True)
    if smoke:
        pd.DataFrame(tu.log).to_csv(out / "tuning_log.csv", index=False)
        print(f"smoke run finished in {time.time() - t0:.0f}s (stage A only)", flush=True)
        return
    if len(cases["tune"]) >= MIN_TUNE:
        spec, b, _ = tu.descend(spec, b, LEARN_GRID, "B: learning speed and sharpness", "beliefs", max_passes=3)
        spec, b, _ = tu.refine(spec, b, LEARN_GRID, "B: learning speed and sharpness", rounds=1)
        configs["speed_sharpness"] = (spec, b)
        print("speed and sharpness ->", spec, b, flush=True)
        spec, b, _ = tu.descend(spec, b, {**LEARN_GRID, **FREE_GRID}, "C: free beliefs", "beliefs", max_passes=2)
        configs["all_beliefs"] = (spec, b)
        print("all beliefs ->", spec, b, flush=True)
        pd.DataFrame(tu.log).to_csv(out / "tuning_log.csv", index=False)
    json.dump({k: {"net": asdict(v[0]), "beliefs": asdict(v[1])} for k, v in configs.items()},
              open(out / "configs.json", "w"), indent=1, default=float)

    # ---- belief table: data says vs search chose ----------------------------------------------------
    brows = []
    for k in ["srv_shift", "ret_shift", "surface_shift", "morning_shift", "lead_boost", "trail_boost",
              "set_lead_boost", "bp_serve", "bp_return"]:
        est_k, se_k = data.get(k, (np.nan, np.nan))
        r = {"belief": k, "data_estimate": est_k, "data_se": se_k}
        for c, (_, bb) in configs.items():
            if c != "untuned":
                r[f"chosen_{c}"] = getattr(bb, k)
        brows.append(r)
    pd.DataFrame(brows).to_csv(out / "beliefs_table.csv", index=False)

    # ---- the settings on every set ---------------------------------------------------------------------
    cp_rows, pre_rows, summ = [], [], []
    for cname, (sp, bb) in configs.items():
        ours = tu.model(sp)
        for grp in ("tune", "test"):
            for c in cases[grp]:
                df, _ = PVK.run_config(ours, bb, [c])
                cp_rows.append(df.assign(config=cname, group=grp))
        for grp in ("tune_prematch", "test_prematch"):
            for c in cases[grp]:
                pre_rows.append({"config": cname, "group": grp, "event": c.event, "opponent": c.opponent,
                                 "date": c.date, "canon": c.canon, "y": c.y, "kind": "pre",
                                 "p_kalshi": c.p_kalshi, "p_ours": PVK.prematch_forecast(ours, c, bb)})
        print(f"evaluated {cname} ({time.time() - t0:.0f}s)", flush=True)
    cp = pd.concat(cp_rows, ignore_index=True) if cp_rows else pd.DataFrame()
    pre = pd.DataFrame(pre_rows)
    cp.to_csv(out / "checkpoints.csv", index=False)
    pre.to_csv(out / "prematch.csv", index=False)
    for cname in configs:
        for grp in ("tune", "test"):
            d = cp[(cp.config == cname) & (cp.group == grp)] if len(cp) else cp
            for part, dd in (("all", d), ("in-play", d[d.kind == "game"] if len(d) else d)):
                if len(dd):
                    summ.append({"player": name, "config": cname, "set": f"{grp} charted", "checkpoints": part,
                                 **scores(dd)})
        for grp in ("tune_prematch", "test_prematch"):
            d = pre[(pre.config == cname) & (pre.group == grp)]
            if len(d):
                summ.append({"player": name, "config": cname, "set": grp.replace("_", " "),
                             "checkpoints": "pre-match", **scores(d)})
    s = pd.DataFrame(summ)
    s.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(s[["config", "set", "checkpoints", "matches", "wins", "brier_ours", "brier_kalshi",
             "ours_minus_kalshi_diff", "ours_minus_kalshi_lo", "ours_minus_kalshi_hi"]].round(4).to_string(),
          flush=True)
    print(f"{name} finished in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rebuild-cases", action="store_true")
    a = ap.parse_args()
    main(a.player, a.rebuild_cases, a.smoke)
