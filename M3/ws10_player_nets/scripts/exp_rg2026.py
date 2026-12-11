"""Experiment: Swiatek's own fine-tuned model against Kalshi, game by game, at Roland Garros 2026.

    python -I scripts/exp_rg2026.py [--rebuild-cases]

Only two forecasts: ours (serve network fine-tuned on her + our beliefs + Markov
chain, updated after every game) and Kalshi's price after the same game.

1. Cases. Her four Roland Garros 2026 matches (Jones, Bejlek, Linette, Kostyuk),
   every one charted point by point and lined up with Kalshi's trades. Held out:
   her charted Kalshi matches after Roland Garros (7) and from the pretraining
   cutoff (18 Jun 2025) up to it, plus every Kalshi match in both periods scored
   before the start only.
2. What her history says about the beliefs (momentum, temperament, time of day).
3. The blind model: the main pipeline's settings, untouched.
4. Tuning on Roland Garros, every configuration logged:
   A. data inputs and architecture (which matches, how recent, clay weight,
      fine-tune strength, network size);
   B. how fast we learn in the match and how sharp the pre-match view is
      (n0, rho, forgetting, kappa, the fitted pressure effects' scale) -> "tuned: inputs";
   C. plus free beliefs: level shifts (serve, return, clay, mornings), momentum,
      temperament (lead, trail, set lead, break points) -> "tuned: all".
5. The three configurations on the held-out matches.

Writes outputs/exp_rg2026/: beliefs_from_data.csv, time_of_day.csv, tuning_log.csv,
checkpoints.csv, prematch.csv, summary.csv, trajectories.json.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
import warnings
from dataclasses import asdict, replace

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import torch

from tennis_kalshi.config import INTERIM, OUTPUTS
from tennis_kalshi.data.results import results_stream
from tennis_kalshi.experiments.beliefs_data import temperament_estimates, time_of_day
from tennis_kalshi.experiments.player_vs_kalshi import (TARGET, Beliefs, NetSpec, Ours, build_case, build_precase,
                                                        prematch_forecast, run_config, swiatek_events)
from tennis_kalshi.features.build import serve_table
from tennis_kalshi.pipeline import pressure_model

warnings.filterwarnings("ignore")
OUT = OUTPUTS / "exp_rg2026"
RG = ["KXWTAMATCH-26MAY25JONSWI", "KXWTAMATCH-26MAY27BEJSWI", "KXWTAMATCH-26MAY29LINSWI", "KXWTAMATCH-26MAY31KOSSWI"]
RG_START = pd.Timestamp("2026-05-24", tz="UTC")
AFTER_RG = pd.Timestamp("2026-06-01", tz="UTC")
HELD_START = pd.Timestamp("2025-06-18", tz="UTC")


# ---- 1. cases ----------------------------------------------------------------------------------
def load_cases(rows, rs, rebuild: bool) -> dict:
    path = OUT / "cases.pkl"
    if path.exists() and not rebuild:
        return pickle.loads(path.read_bytes())
    pts = pd.read_parquet(INTERIM / "mcp_points.parquet")
    out = {"rg": [], "post": [], "pre": [], "post_prematch": [], "pre_prematch": []}
    t0 = time.time()
    for e in RG:
        c = build_case(e, rows, pts, rs)
        assert c is not None, e
        out["rg"].append(c)
    for grp, lo, hi in (("post", AFTER_RG, None), ("pre", HELD_START, RG_START)):
        for e in swiatek_events(after=lo, before=hi):
            try:
                c = build_case(e, rows, pts, rs)
            except ValueError as err:                  # e.g. no feasible alignment
                print(f"  {e}: skipped ({err})", flush=True)
                c = None
            if c is not None:
                out[grp].append(c)
            pc = build_precase(e, rows, rs)
            if pc is not None:
                out[f"{grp}_prematch"].append(pc)
    for grp in ("rg", "post", "pre"):
        for c in out[grp]:
            c.aligned.cm.bundle = None                 # the prices we need are kept in aligned.obs
    path.write_bytes(pickle.dumps(out))
    print(f"built cases in {time.time() - t0:.0f}s:", {k: len(v) for k, v in out.items()}, flush=True)
    return out


# ---- 4. tuning -----------------------------------------------------------------------------------
class Tuner:
    def __init__(self, rows, pm, cases):
        self.rows, self.pm, self.cases = rows, pm, cases
        self.ours: dict[str, Ours] = {}
        self.log: list[dict] = []
        self.seen: dict[tuple, tuple] = {}

    def model(self, spec: NetSpec) -> Ours:
        if spec.key() not in self.ours:
            self.ours[spec.key()] = Ours(spec, self.rows, self.pm)
        return self.ours[spec.key()]

    def eval(self, spec: NetSpec, b: Beliefs, stage: str, note: str) -> float:
        k = (spec.key(), b.key())
        if k in self.seen:
            return self.seen[k][0]
        t = time.time()
        _, s = run_config(self.model(spec), b, self.cases)
        rec = {"i": len(self.log), "stage": stage, "changed": note, "seconds": round(time.time() - t, 1), **s,
               "beats_kalshi": s["brier_ours_all"] <= s["brier_kalshi_all"]}
        rec.update({f"net.{a}": v for a, v in asdict(spec).items()})
        rec.update({f"b.{a}": v for a, v in asdict(b).items()})
        self.log.append(rec)
        self.seen[k] = (s["brier_ours_all"], s["logloss_ours_all"])
        return s["brier_ours_all"]

    def descend(self, spec: NetSpec, b: Beliefs, grids: dict, stage: str, on: str, max_passes: int = 4):
        """Coordinate descent: try each value of each knob in turn, keep any improvement."""
        best = self.eval(spec, b, stage, "start")
        for p in range(max_passes):
            improved = False
            for name, values in grids.items():
                for v in values:
                    cs, cb = (replace(spec, **{name: v}), b) if on == "net" else (spec, replace(b, **{name: v}))
                    if (cs, cb) == (spec, b):
                        continue
                    sc = self.eval(cs, cb, stage, f"{name}={v}")
                    if sc < best - 1e-7:
                        best, spec, b, improved = sc, cs, cb, True
            print(f"  {stage} pass {p + 1}: Brier {best:.5f}", flush=True)
            if not improved:
                break
        return spec, b, best

    def refine(self, spec, b, grids, stage, rounds: int = 2):
        """Finer steps around the current value of every numeric belief."""
        for _ in range(rounds):
            fine = {}
            for name, values in grids.items():
                vals = sorted(v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool))
                cur = getattr(b, name)
                if len(vals) < 2:
                    continue
                step = min(np.diff(vals)) / 2
                fine[name] = [round(cur - step, 4), round(cur + step, 4)]
                if name == "forget":
                    fine[name] = [min(1.0, x) for x in fine[name]]
                if name == "n0":
                    fine[name] = [max(5.0, x) for x in fine[name]]
                if name == "rho":
                    fine[name] = [float(np.clip(x, -0.95, 0.95)) for x in fine[name]]
                if name == "kappa":
                    fine[name] = [max(0.3, x) for x in fine[name]]
            spec, b, best = self.descend(spec, b, fine, stage, "beliefs", max_passes=2)
            grids = {k: sorted(set(grids[k]) | set(fine.get(k, []))) for k in grids}
        return spec, b, best


NET_GRID = {
    "cutoff": ["monthly", "pre_event", "pre_match"],
    "half_life": [60.0, 120.0, 365.0, 730.0],
    "surface_weight": [1.0, 2.0, 4.0],
    "lam_head": [1e-3, 1e-2, 1e-1],
    "arch": ["small", "medium", "large", "xlarge"],
    "train_last_layer": [False, True],
    "steps": [None, 100, 400, 1000],
}
LEARN_GRID = {
    "n0": [15.0, 25.0, 40.0, 55.0, 70.85, 100.0, 150.0, 250.0],
    "rho": [-0.76, -0.5, -0.25, 0.0, 0.25],
    "forget": [1.0, 0.97, 0.93, 0.85, 0.7],
    "kappa": [0.8, 1.0, 1.15, 1.3, 1.5, 1.8],
    "tour_pressure": [0.0, 0.5, 1.0, 1.5],
    "her_pressure": [0.0, 0.5, 1.0, 2.0],
}
FREE_GRID = {
    "srv_shift": [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2],
    "ret_shift": [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2],
    "surface_shift": [-0.2, -0.1, 0.0, 0.1, 0.2],
    "morning_shift": [-0.2, -0.1, 0.0, 0.1, 0.2],
    "lead_boost": [-0.1, -0.05, 0.0, 0.05, 0.1, 0.2],
    "trail_boost": [-0.2, -0.1, -0.05, 0.0, 0.05, 0.1],
    "set_lead_boost": [-0.2, -0.1, 0.0, 0.1, 0.2],
    "bp_serve": [-0.3, -0.15, 0.0, 0.15, 0.3],
    "bp_return": [-0.3, -0.15, 0.0, 0.15, 0.3],
}


# ---- 5. evaluation helpers ------------------------------------------------------------------------
def match_boot(d: pd.DataFrame, B: int = 4000, seed: int = 0) -> dict:
    """Ours minus Kalshi, Brier: per match (mean over its checkpoints), then mean over matches;
    95% interval from resampling matches."""
    g = d.assign(diff=(d["p_ours"] - d["y"]) ** 2 - (d["p_kalshi"] - d["y"]) ** 2).groupby("event")["diff"].mean()
    rng = np.random.default_rng(seed)
    boots = g.to_numpy()[rng.integers(0, len(g), (B, len(g)))].mean(1)
    return {"diff": float(g.mean()), "lo": float(np.quantile(boots, .025)), "hi": float(np.quantile(boots, .975)),
            "p_ours_better": float(np.mean(boots < 0))}


def scores(d: pd.DataFrame) -> dict:
    out = {"matches": d["event"].nunique(), "wins": int(d.groupby("event")["y"].first().sum())}
    for s in ("ours", "kalshi"):
        p = d[f"p_{s}"].clip(1e-4, 1 - 1e-4)
        b = ((p - d["y"]) ** 2).groupby(d["event"]).mean()
        l = (-(d["y"] * np.log(p) + (1 - d["y"]) * np.log(1 - p))).groupby(d["event"]).mean()
        out[f"brier_{s}"], out[f"logloss_{s}"] = b.mean(), l.mean()
    out.update({f"ours_minus_kalshi_{k}": v for k, v in match_boot(d).items()})
    return out


def write_time_of_day(rows, rs, pm) -> pd.DataFrame:
    tod = time_of_day(Ours(NetSpec(cutoff="pre_event"), rows, pm),
                      swiatek_events(after=HELD_START, before=RG_START), rows, rs, TARGET)
    tod.to_csv(OUT / "time_of_day.csv", index=False)
    return tod


def main(rebuild: bool, time_of_day_only: bool = False) -> None:
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, rs, pm = serve_table(), results_stream(), pressure_model()
    if time_of_day_only:                       # after the local start-hour fix: nothing else uses the hour
        tod = write_time_of_day(rows, rs, pm)
        print(tod.groupby("session", observed=True)[["srv_n", "ret_n"]].agg(["size", "sum"]).to_string())
        return
    cases = load_cases(rows, rs, rebuild)
    print({k: len(v) for k, v in cases.items()}, flush=True)

    # ---- 2. what the data says -------------------------------------------------------------------
    pts = pd.read_parquet(INTERIM / "mcp_points.parquet")
    est = temperament_estimates(pts, pm, TARGET, RG_START, reps=20)
    est.to_csv(OUT / "beliefs_from_data.csv")
    print("\nmomentum and temperament from her charted points before Roland Garros:\n", est.round(4).to_string())
    write_time_of_day(rows, rs, pm)

    # ---- 3-4. blind, then tuning on Roland Garros --------------------------------------------------
    tu = Tuner(rows, pm, cases["rg"])
    blind = (NetSpec(), Beliefs())
    tu.eval(*blind, "blind", "main pipeline settings")
    t0 = time.time()
    spec, b, _ = tu.descend(*blind, NET_GRID, "A: data inputs and network", "net", max_passes=2)
    print(f"A done in {time.time() - t0:.0f}s: {spec}", flush=True)
    spec, b, _ = tu.descend(spec, b, LEARN_GRID, "B: learning speed and sharpness", "beliefs")
    spec, b, _ = tu.refine(spec, b, LEARN_GRID, "B: learning speed and sharpness")
    tuned_inputs = (spec, b)
    print("tuned: inputs ->", spec, b, flush=True)
    spec, b, _ = tu.descend(spec, b, {**LEARN_GRID, **FREE_GRID}, "C: free beliefs", "beliefs")
    spec, b, _ = tu.refine(spec, b, {**LEARN_GRID, **FREE_GRID}, "C: free beliefs")
    spec, b, _ = tu.descend(spec, b, NET_GRID, "C: free beliefs", "net", max_passes=1)
    tuned_all = (spec, b)
    print("tuned: all ->", spec, b, flush=True)
    log = pd.DataFrame(tu.log)
    log.to_csv(OUT / "tuning_log.csv", index=False)
    print(f"{len(log)} configurations in {time.time() - t0:.0f}s", flush=True)

    # ---- 5. the three configurations everywhere ----------------------------------------------------
    configs = {"blind": blind, "tuned_inputs": tuned_inputs, "tuned_all": tuned_all}
    json.dump({k: {"net": asdict(v[0]), "beliefs": asdict(v[1])} for k, v in configs.items()},
              open(OUT / "configs.json", "w"), indent=1)
    cp_rows, pre_rows, summ = [], [], []
    for name, (sp, bb) in configs.items():
        ours = tu.model(sp)
        for grp in ("rg", "post", "pre"):
            for c in cases[grp]:
                df, _ = run_config(ours, bb, [c])
                cp_rows.append(df.assign(config=name, group=grp))
        for grp in ("post_prematch", "pre_prematch"):
            for c in cases[grp]:
                pre_rows.append({"config": name, "group": grp, "event": c.event, "opponent": c.opponent,
                                 "date": c.date, "canon": c.canon, "y": c.y, "kind": "pre",
                                 "p_kalshi": c.p_kalshi, "p_ours": prematch_forecast(ours, c, bb)})
        print(f"evaluated {name}", flush=True)
    cp = pd.concat(cp_rows, ignore_index=True)
    pre = pd.DataFrame(pre_rows)
    cp.to_csv(OUT / "checkpoints.csv", index=False)
    pre.to_csv(OUT / "prematch.csv", index=False)
    for name in configs:
        for grp, lab in (("rg", "Roland Garros 2026 (tuned on)"), ("post", "after RG, charted"),
                         ("pre", "Jun 2025 to RG, charted")):
            d = cp[(cp.config == name) & (cp.group == grp)]
            for part, dd in (("all", d), ("pre-match", d[d.kind == "pre"]), ("in-play", d[d.kind == "game"])):
                if len(dd):
                    summ.append({"config": name, "matches_set": lab, "checkpoints": part, **scores(dd)})
        for grp, lab in (("post_prematch", "after RG, all Kalshi matches"),
                         ("pre_prematch", "Jun 2025 to RG, all Kalshi matches")):
            d = pre[(pre.config == name) & (pre.group == grp)]
            summ.append({"config": name, "matches_set": lab, "checkpoints": "pre-match", **scores(d)})
    summary = pd.DataFrame(summ)
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary[["config", "matches_set", "checkpoints", "matches", "wins", "brier_ours", "brier_kalshi",
                   "ours_minus_kalshi_diff", "ours_minus_kalshi_lo", "ours_minus_kalshi_hi"]].round(4).to_string())

    # ---- trajectories for the charts ---------------------------------------------------------------
    traj = []
    for grp in ("rg", "post", "pre"):
        for c in cases[grp]:
            al = c.aligned
            t0c = float(al.t_point_end[0] - 40)
            obs = al.obs[(al.obs["w"] > 0) & (al.obs["t"] >= t0c - 600) & (al.obs["t"] <= al.t_point_end[-1] + 60)]
            item = {"group": grp, "event": c.event, "opponent": c.opponent, "round": c.round, "canon": c.canon,
                    "date": str(c.date.date()), "y": c.y, "t0": t0c,
                    "kalshi_path": [[round((t - t0c) / 60, 2), round(p, 4)] for t, p in zip(obs["t"], obs["p"])],
                    "points": [{"pt": int(r.pt), "m": round((al.t_point_end[i] - t0c) / 60, 2),
                                "score": f"{r.after.sets[0]}-{r.after.sets[1]} {r.after.games[0]}-{r.after.games[1]}",
                                "game_end": bool(r.game_end), "set_end": bool(r.set_end)}
                               for i, r in enumerate(c.points.itertuples(index=False))],
                    "checkpoints": c.cps[["kind", "pt", "game_no", "set_no", "label", "p_kalshi"]].assign(
                        m=lambda x: ((x["pt"].map(lambda k: al.t_point_end[k - 1] if k > 0 else al.t_pre)) - t0c) / 60
                    ).round(4).to_dict("records")}
            for name, (sp, bb) in configs.items():
                ours = tu.model(sp)
                item[f"ours_{name}"] = [round(float(x), 4) for x in ours.forecast(c, bb)]
                item[f"ours_points_{name}"] = [round(float(x), 4) for x in ours.forecast_points(c, bb)]
            traj.append(item)
    (OUT / "trajectories.json").write_text(json.dumps(traj))
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-cases", action="store_true")
    ap.add_argument("--time-of-day-only", action="store_true",
                    help="recompute time_of_day.csv only (the one output the local start hour feeds when the "
                         "tuned settings keep the morning knob at 0) and stop")
    a = ap.parse_args()
    main(a.rebuild_cases, a.time_of_day_only)
