"""Where does "tuned on earlier matches: all beliefs" get its edge at Roland Garros?

Rescores that setting (configs_history.json) with one belief changed at a time, on Roland Garros
2026 and on the charted matches after it, so the gain can be pinned on a belief. Clay is tried at
0 and at what her own Kalshi record since June 2025 says (beliefs_from_data / time_of_day).

    ./.venv/Scripts/python.exe -I -X utf8 scripts/ablate_history_all.py

Writes outputs/exp_rg2026/ablate_history_all.csv.
"""
from __future__ import annotations

import json
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_rg2026 import OUT, load_cases, scores  # noqa: E402

from tennis_kalshi.data.results import results_stream  # noqa: E402
from tennis_kalshi.experiments.player_vs_kalshi import Beliefs, NetSpec, Ours, run_config  # noqa: E402
from tennis_kalshi.features.build import serve_table  # noqa: E402
from tennis_kalshi.pipeline import pressure_model  # noqa: E402

warnings.filterwarnings("ignore")


def main() -> None:
    torch.set_num_threads(4)
    rows, rs, pm = serve_table(), results_stream(), pressure_model()
    cases = load_cases(rows, rs, rebuild=False)
    cfg = json.loads((OUT / "configs_history.json").read_text())["history_all"]
    spec, b = NetSpec(**cfg["net"]), Beliefs(**cfg["beliefs"])
    ours = Ours(spec, rows, pm)
    variants = {
        "as tuned": b,
        "clay 0": replace(b, surface_shift=0.0),
        "clay +0.144 (her record)": replace(b, surface_shift=0.144),
        "serve 0": replace(b, srv_shift=0.0),
        "clay 0, serve 0": replace(b, surface_shift=0.0, srv_shift=0.0),
        "momentum 0": replace(b, lead_boost=0.0, set_lead_boost=0.0),
    }
    out = []
    for name, bb in variants.items():
        for grp in ("rg", "post"):
            df = pd.concat([run_config(ours, bb, [c])[0] for c in cases[grp]], ignore_index=True)
            s = scores(df)
            pre = df[df.kind == "pre"].set_index("opponent")["p_ours"].round(3).to_dict()
            out.append({"variant": name, "group": grp, "brier_ours": s["brier_ours"],
                        "brier_kalshi": s["brier_kalshi"], "diff": s["ours_minus_kalshi_diff"],
                        "lo": s["ours_minus_kalshi_lo"], "hi": s["ours_minus_kalshi_hi"],
                        "prematch": pre if grp == "rg" else ""})
        print(name, "done", flush=True)
    d = pd.DataFrame(out)
    d.to_csv(OUT / "ablate_history_all.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 140)
    print(d.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
