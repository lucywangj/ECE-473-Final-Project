"""Second test: tune on her earlier matches, then score Roland Garros 2026 without touching it.

    python -I scripts/exp_rg2026_history.py [--resume-c]   (after scripts/exp_rg2026.py, which builds the cases)

Tuning on the four Roland Garros matches (exp_rg2026.py) beats Kalshi there easily, and the
settings that do it fall apart on other matches. Here the same search runs on her 32 charted
Kalshi matches from 18 Jun 2025 to just before Roland Garros:

  A. data inputs and network (one pass over the same grid),
  B. learning speed and sharpness                       -> "history: inputs",
  C. plus the free beliefs (two passes, no refinement)   -> "history: all",

and both are then scored on Roland Garros 2026 and on the matches after it, which the search
never saw.

Writes outputs/exp_rg2026/: tuning_log_history.csv, configs_history.json, checkpoints_history.csv,
prematch_history.csv, summary_history.csv, trajectories_history.json.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from dataclasses import asdict, fields
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_rg2026 import FREE_GRID, LEARN_GRID, NET_GRID, OUT, Tuner, load_cases, scores  # noqa: E402

from tennis_kalshi.data.results import results_stream  # noqa: E402
from tennis_kalshi.experiments.player_vs_kalshi import (Beliefs, NetSpec, prematch_forecast,  # noqa: E402
                                                        run_config)
from tennis_kalshi.features.build import serve_table  # noqa: E402
from tennis_kalshi.pipeline import pressure_model  # noqa: E402

warnings.filterwarnings("ignore")


def resume_after_b(tu: Tuner) -> tuple:
    """Pick up the logged stages blind, A and B and the "history: inputs" setting, so only stage C
    runs again. Used after the local start-hour fix: blind, A and B keep the morning knob at 0, so
    their scores do not depend on the hour, while C searches it. Every stage-B setting goes back
    into the cache, so stage C skips the same settings it skipped the first time."""
    old = json.load(open(OUT / "configs_history.json"))["history_inputs"]
    spec, b = NetSpec(**old["net"]), Beliefs(**old["beliefs"])
    log = pd.read_csv(OUT / "tuning_log_history.csv")
    log = log[~log["stage"].str.startswith("C:")]
    names = [f.name for f in fields(Beliefs)]
    for r in log[log["stage"].str.startswith("B:")].to_dict("records"):
        bb = Beliefs(**{a: float(r[f"b.{a}"]) for a in names})
        tu.seen[(spec.key(), bb.key())] = (r["brier_ours_all"], r["logloss_ours_all"])
    if (spec.key(), b.key()) not in tu.seen:
        raise SystemExit("history: inputs is not among the logged stage-B settings")
    tu.log = log.to_dict("records")
    print(f"resumed after stage B: {len(log)} logged settings kept, {len(tu.seen)} cached", flush=True)
    return spec, b


def main(resume_c: bool) -> None:
    torch.set_num_threads(4)
    rows, rs, pm = serve_table(), results_stream(), pressure_model()
    cases = load_cases(rows, rs, rebuild=False)
    print({k: len(v) for k, v in cases.items()}, flush=True)

    tu = Tuner(rows, pm, cases["pre"])
    t0 = time.time()
    if resume_c:
        spec, b = resume_after_b(tu)
    else:
        blind = (NetSpec(), Beliefs())
        tu.eval(*blind, "blind", "main pipeline settings")
        spec, b, _ = tu.descend(*blind, NET_GRID, "A: data inputs and network", "net", max_passes=1)
        print(f"A done in {time.time() - t0:.0f}s: {spec}", flush=True)
        spec, b, _ = tu.descend(spec, b, LEARN_GRID, "B: learning speed and sharpness", "beliefs", max_passes=3)
        spec, b, _ = tu.refine(spec, b, LEARN_GRID, "B: learning speed and sharpness", rounds=1)
    history_inputs = (spec, b)
    print("history: inputs ->", spec, b, flush=True)
    spec, b, _ = tu.descend(spec, b, {**LEARN_GRID, **FREE_GRID}, "C: free beliefs", "beliefs", max_passes=2)
    history_all = (spec, b)
    print("history: all ->", spec, b, flush=True)
    log = pd.DataFrame(tu.log)
    log.to_csv(OUT / "tuning_log_history.csv", index=False)
    print(f"{len(log)} configurations in {time.time() - t0:.0f}s", flush=True)

    configs = {"history_inputs": history_inputs, "history_all": history_all}
    json.dump({k: {"net": asdict(v[0]), "beliefs": asdict(v[1])} for k, v in configs.items()},
              open(OUT / "configs_history.json", "w"), indent=1, default=float)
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
    cp.to_csv(OUT / "checkpoints_history.csv", index=False)
    pre.to_csv(OUT / "prematch_history.csv", index=False)
    for name in configs:
        for grp, lab in (("rg", "Roland Garros 2026 (not tuned on)"), ("post", "after RG, charted"),
                         ("pre", "Jun 2025 to RG, charted (tuned on)")):
            d = cp[(cp.config == name) & (cp.group == grp)]
            for part, dd in (("all", d), ("pre-match", d[d.kind == "pre"]), ("in-play", d[d.kind == "game"])):
                if len(dd):
                    summ.append({"config": name, "matches_set": lab, "checkpoints": part, **scores(dd)})
        for grp, lab in (("post_prematch", "after RG, all Kalshi matches"),
                         ("pre_prematch", "Jun 2025 to RG, all Kalshi matches")):
            d = pre[(pre.config == name) & (pre.group == grp)]
            summ.append({"config": name, "matches_set": lab, "checkpoints": "pre-match", **scores(d)})
    summary = pd.DataFrame(summ)
    summary.to_csv(OUT / "summary_history.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary[["config", "matches_set", "checkpoints", "matches", "wins", "brier_ours", "brier_kalshi",
                   "ours_minus_kalshi_diff", "ours_minus_kalshi_lo", "ours_minus_kalshi_hi"]].round(4).to_string())

    traj = []
    for grp in ("rg", "post", "pre"):
        for c in cases[grp]:
            item = {"event": c.event}
            for name, (sp, bb) in configs.items():
                ours = tu.model(sp)
                item[f"ours_{name}"] = [round(float(x), 4) for x in ours.forecast(c, bb)]
                item[f"ours_points_{name}"] = [round(float(x), 4) for x in ours.forecast_points(c, bb)]
            traj.append(item)
    (OUT / "trajectories_history.json").write_text(json.dumps(traj))
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume-c", action="store_true",
                    help="keep the logged stages blind, A and B and run stage C again")
    main(ap.parse_args().resume_c)
