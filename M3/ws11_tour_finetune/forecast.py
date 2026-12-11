"""ws11 forecasts: Josh's serve network (A) and the same network fine-tuned per player (B), pre-match.

Every player in the linked events is a target in turn; each event is forecast from both players'
perspectives and the two P(YES wins) are averaged. See README.md for the plan.

    .venv/bin/python -I M3/ws11_tour_finetune/forecast.py [--limit N] [--procs 8]
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
M3 = HERE.parent
W10 = M3 / "ws10_player_nets"
sys.path.insert(0, str(W10 / "src"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from tennis_kalshi.config import TRAIN_END  # noqa: E402
from tennis_kalshi.data.mcp import point_table  # noqa: E402
from tennis_kalshi.experiments import player_vs_kalshi as PVK  # noqa: E402
from tennis_kalshi.features.build import serve_table, with_target_context  # noqa: E402
from tennis_kalshi.forecasts.model import fmt_for_canon  # noqa: E402
from tennis_kalshi.models.pressure import fit_pressure  # noqa: E402
from tennis_kalshi.names import norm_name  # noqa: E402

CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)
EVENTS = CACHE / "events.csv"
OUT = CACHE / "forecasts.csv"
FT_LOG = CACHE / "finetune_log.csv"

_BASE = _PTS = None


def link_events() -> pd.DataFrame:
    """ws3's events, each linked to its match's two serve rows by Josh's link_pair rule."""
    with open(M3 / "ws3_mm/cache/events.pkl", "rb") as f:
        df = pickle.load(f)[0]
    df = df[["event_ticker", "ticker", "player", "opponent", "y", "T", "settle", "mid", "period"]].copy()
    df["key_a"], df["key_b"] = df.player.map(norm_name), df.opponent.map(norm_name)
    df["sched_start"] = pd.to_datetime(df["T"]).dt.tz_localize("UTC")
    rows = serve_table()
    mids = []
    for r in df.itertuples(index=False):
        pair = PVK.link_pair({"event_ticker": r.event_ticker, "key_a": r.key_a, "key_b": r.key_b,
                              "sched_start": r.sched_start}, rows)
        mids.append(pair["match_id"].iloc[0] if len(pair) == 2 else None)
    df["match_id"] = mids
    print(f"events {len(df)}, linked {df.match_id.notna().sum()}", flush=True)
    df = df[df.match_id.notna()].reset_index(drop=True)
    df.to_csv(EVENTS, index=False)
    return df


def _init():
    global _BASE, _PTS
    torch.set_num_threads(1)
    _BASE = serve_table()
    _PTS = point_table()


def _run_player(args):
    """Forecasts A and B for every event of one target player, from his perspective."""
    key, evs = args
    t0 = time.time()
    PVK.set_target(key)
    rows = with_target_context(_BASE, key)
    pm = fit_pressure(_PTS, key, before=TRAIN_END)
    B = PVK.Ours(PVK.NetSpec(), rows, pm)
    A = PVK.Ours(PVK.NetSpec(), rows, pm)
    A.net = lambda case: A.prep.model            # the tour network, no fine-tuning
    b = PVK.Beliefs()
    out = []
    for e in evs:
        pair = rows[rows.match_id == e["match_id"]]
        canon = pair["canon"].iloc[0]
        c = PVK.PreCase(e["event_ticker"], e["opp"], canon, pair["surface"].iloc[0], e["sched_start"], 0,
                        fmt_for_canon(canon, int(pair["best_of"].iloc[0])), 12.0, pair, e["mid"])
        pa, pb = PVK.prematch_forecast(A, c, b), PVK.prematch_forecast(B, c, b)
        flip = key != e["key_a"]                  # forecasts are P(target wins); store P(YES player wins)
        out.append(dict(event_ticker=e["event_ticker"], target=key,
                        pA=1 - pa if flip else pa, pB=1 - pb if flip else pb))
    log = [dict(target=key, cutoff=str(k[1]), **{kk: v for kk, v in info.items() if kk in ("steps", "n_rows")})
           for k, (_, info) in B._nets.items()]
    return out, log, key, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the N players with most events (smoke test)")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    df = link_events()
    tasks = {}
    for r in df.to_dict("records"):
        for me, opp in ((r["key_a"], r["key_b"]), (r["key_b"], r["key_a"])):
            tasks.setdefault(me, []).append({**r, "opp": opp})
    order = sorted(tasks, key=lambda k: -len(tasks[k]))
    if a.limit:
        order = order[: a.limit]
    print(f"players {len(order)}", flush=True)
    t0, res, logs = time.time(), [], []
    with Pool(a.procs, initializer=_init) as pool:
        for i, (out, log, key, dt) in enumerate(pool.imap_unordered(_run_player, [(k, tasks[k]) for k in order])):
            res += out
            logs += log
            if i % 20 == 0 or i == len(order) - 1:
                print(f"{i + 1}/{len(order)} {key} ({len(out)} events, {dt:.0f}s) elapsed {time.time() - t0:.0f}s",
                      flush=True)
    sfx = "_smoke" if a.limit else ""
    pd.DataFrame(res).to_csv(OUT.with_name(f"forecasts{sfx}.csv"), index=False)
    pd.DataFrame(logs).to_csv(FT_LOG.with_name(f"finetune_log{sfx}.csv"), index=False)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
