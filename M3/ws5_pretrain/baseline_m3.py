"""M3 baselines on the ws5 validation year, fit once on the same training years as the transformer.

Fits the tuned M3 models (logistic, GBM, MLP; ensemble = their mean) on TML matches from 2016 up to
2023-12-24 and predicts every 2024 match. Also keeps M3's serve/return ratings (pA_serve, pB_serve) and the
Markov probability they imply, for the charted-match comparison.

    python M3/ws5_pretrain/baseline_m3.py   ->  M3/cache/ws5_corpus/m3_val_preds.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M3"))
from kalshi_bench.models import _augment, _prep, _swap, make_models  # noqa: E402

TRAIN_START, TRAIN_END = pd.Timestamp("2016-01-01"), pd.Timestamp("2023-12-25")
VAL = (pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01"))


def main():
    f = pd.read_pickle(ROOT / "M3/cache/features_tuned.pkl")
    hp = json.loads((ROOT / "M3/results/tuning/tuned_params.json").read_text())["model_params"]
    tr = f[(f.date >= TRAIN_START) & (f.date < TRAIN_END)]
    va = f[(f.date >= VAL[0]) & (f.date < VAL[1])].copy()
    for name, (cols, mk) in make_models(hp=hp).items():
        X, y = _augment(_prep(tr, cols), tr.y.values.astype(int))
        mdl = mk().fit(X, y)
        Xv = _prep(va, cols)
        va[f"p_{name}"] = 0.5 * (mdl.predict_proba(Xv)[:, 1] + 1 - mdl.predict_proba(_swap(Xv))[:, 1])
        print(name, "done", flush=True)
    va["p_m3"] = va[["p_logistic_full", "p_gbm", "p_mlp"]].mean(axis=1)
    out = ROOT / "M3/cache/ws5_corpus/m3_val_preds.csv"
    cols = ["match_key", "date", "level", "y", "p_m3", "p_elo", "p_markov", "pA_serve", "pB_serve",
            "p_logistic_full", "p_gbm", "p_mlp"]
    va[cols].to_csv(out, index=False)
    lv = va.level.isin({"G", "M", "500", "250", "F", "Q"})
    p, y = va.p_m3.clip(1e-6, 1 - 1e-6), va.y
    lossv = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    print(f"M3 ensemble 2024 log-loss: Kalshi-like levels {lossv[lv].mean():.4f} (n={lv.sum()}), all {lossv.mean():.4f}")


if __name__ == "__main__":
    main()
