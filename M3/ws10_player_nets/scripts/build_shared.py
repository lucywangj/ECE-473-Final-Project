"""Build every shared (read-only for the per-player runs) artifact once.

    python -I M3/ws10_player_nets/scripts/build_shared.py [--rebuild]

cache/interim:   results_stream, match_states, serve_rows, mcp_points (parquet)
cache/processed: serve networks (small, medium, large, xlarge), pressure_model_<player>.pkl for the 8 players,
                 inmatch_config.json (ATP empirical-Bayes prior: tau2, rho, n0; documentation only, the plan's
                 "untuned" setting keeps Josh's defaults)
Kalshi bundles (data/kalshi_atp_events) and the charting files (data/mcp_refresh) are downloaded separately
(scripts/pull_kalshi.py; README).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: E402

from tennis_kalshi.config import PLAYERS, PROCESSED  # noqa: E402
from tennis_kalshi.data.mcp import point_table  # noqa: E402
from tennis_kalshi.data.results import results_stream  # noqa: E402
from tennis_kalshi.experiments.nets import ARCHS, load_arch, path_for, pretrain_arch, save_arch  # noqa: E402
from tennis_kalshi.features.build import serve_table  # noqa: E402
from tennis_kalshi.features.ratings import match_states  # noqa: E402
from tennis_kalshi.names import norm_name  # noqa: E402
from tennis_kalshi.pipeline import pressure_model, pretrained, prior_spread, save_inmatch_config  # noqa: E402
from tennis_kalshi.config import TRAIN_END  # noqa: E402


def main(rebuild: bool) -> None:
    torch.set_num_threads(4)
    t0 = time.time()
    results_stream(rebuild=rebuild)
    match_states(rebuild=rebuild)
    rows = serve_table(rebuild=rebuild)
    point_table(rebuild=rebuild)
    print(f"tables ready ({time.time() - t0:.0f}s)", flush=True)
    for arch in ARCHS:
        if rebuild or not path_for(arch).exists():
            if arch == "small":
                pretrained(rebuild=True)
            else:
                save_arch(pretrain_arch(rows, arch), arch)
    print(f"networks ready ({time.time() - t0:.0f}s)", flush=True)
    for name in PLAYERS:
        pm = pressure_model(rebuild=rebuild, target_key=norm_name(name))
        print(f"pressure model {name}: {pm.n_target_points} of his points", flush=True)
    r = rows[rows["date"] <= TRAIN_END].copy()
    r["z_net"] = load_arch("small").predict_logit(r)
    cfg = prior_spread(r, "z_net")
    save_inmatch_config(cfg)
    print("ATP in-match prior (network z):", cfg, flush=True)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    main(ap.parse_args().rebuild)
