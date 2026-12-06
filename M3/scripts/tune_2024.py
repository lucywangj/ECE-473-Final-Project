"""Tune rating and model hyperparameters on a 2024 validation year, before any Kalshi data.

Split (by match date; Kalshi test matches start 2025-06):
  train       2016-01-01 .. 2023-12-24   (7-day guard before validation)
  validation  2024-01-01 .. 2024-12-31, levels like Kalshi's (Slam, Masters, 500, 250, Finals, qualifying)
  test        the Kalshi-matched 2025-06 .. 2026-11 events -- untouched here

Stage 1: random search over the rating hyperparameters (features rebuilt for each config),
         scored by validation log-loss of the average of the logistic and GBM models (default settings).
Stage 2: grid over logistic / GBM / MLP settings on the best features.
The best settings go to M3/results/tuning/tuned_params.json; run_tuned.py then re-runs the
Kalshi test once with them.

    python M3/scripts/tune_2024.py
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M3"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kalshi_bench.features import DEFAULT_PARAMS, add_model_columns, build_features, load_tml  # noqa: E402
from kalshi_bench.models import DEFAULT_MODEL_HP, _augment, _prep, _swap, make_models  # noqa: E402
from kalshi_bench.evaluate import boot_ci, logloss  # noqa: E402

OUT = ROOT / "M3/results/tuning"
OUT.mkdir(parents=True, exist_ok=True)
TRAIN_END = pd.Timestamp("2023-12-25")
VAL = (pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01"))
VAL_LEVELS = {"G", "M", "500", "250", "F", "Q"}
N_FEATURE_CONFIGS = 24
_D = None


def _data():
    global _D
    if _D is None:
        d = load_tml()
        _D = d[d.est_date < VAL[1]].reset_index(drop=True)
    return _D


def split(f):
    tr = f[(f.date >= "2016-01-01") & (f.date < TRAIN_END)]
    va = f[(f.date >= VAL[0]) & (f.date < VAL[1]) & f.level.isin(VAL_LEVELS)]
    return tr, va


def fit_predict(tr, va, name, hp=None):
    cols, mk = make_models(hp=hp)[name]
    X, y = _augment(_prep(tr, cols), tr.y.values.astype(int))
    m = mk().fit(X, y)
    Xv = _prep(va, cols)
    return 0.5 * (m.predict_proba(Xv)[:, 1] + 1 - m.predict_proba(_swap(Xv))[:, 1])


def eval_feature_config(params):
    f = add_model_columns(build_features(_data(), params=params))
    tr, va = split(f)
    p = 0.5 * (fit_predict(tr, va, "logistic_full") + fit_predict(tr, va, "gbm"))
    out = dict(params, val_logloss=float(logloss(p, va.y.values).mean()), n_val=len(va))
    for name in ("elo", "logistic_full", "gbm"):
        out[f"ll_{name}"] = float(logloss(fit_predict(tr, va, name), va.y.values).mean())
    return out


def eval_model_config(args):
    name, hp, fpath = args
    f = pd.read_pickle(fpath)
    tr, va = split(f)
    p = fit_predict(tr, va, name, hp)
    return dict(model=name, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in hp.items()},
                val_logloss=float(logloss(p, va.y.values).mean())), p


def main():
    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:5.0f}s] {s}", flush=True)
    rng = np.random.default_rng(2024)
    configs = [dict(DEFAULT_PARAMS)]
    for _ in range(N_FEATURE_CONFIGS):
        configs.append(dict(
            k_scale=float(rng.uniform(150, 400)), k_exp=float(rng.uniform(0.25, 0.6)),
            surf_blend=float(rng.uniform(5, 40)), sr_blend=float(rng.uniform(10, 80)),
            mu_serve=float(rng.choice([0.62, 0.64])), eta=float(rng.uniform(0.04, 0.25)),
            eta_pts=70.0, surf_eta=float(rng.uniform(0.2, 1.0)), form_w=float(rng.uniform(0.05, 0.3))))
    log(f"stage 1: {len(configs)} rating configs (first = original defaults)")
    with ProcessPoolExecutor(max_workers=10) as ex:
        res = list(ex.map(eval_feature_config, configs))
    s1 = pd.DataFrame(res)
    s1["is_default"] = [i == 0 for i in range(len(s1))]
    s1 = s1.sort_values("val_logloss")
    s1.to_csv(OUT / "stage1_rating_params.csv", index=False)
    log("stage 1 done\n" + s1.head(8).round(4).to_string(index=False))
    best_feat = {k: s1.iloc[0][k] for k in DEFAULT_PARAMS}
    best_feat = {k: float(v) for k, v in best_feat.items()}

    f = add_model_columns(build_features(_data(), params=best_feat))
    fpath = ROOT / "M3/cache/features_tune_best_2024.pkl"
    f.to_pickle(fpath)
    tasks = []
    for C in (0.03, 0.1, 0.3, 1.0, 3.0):
        tasks.append(("logistic_full", dict(lr_C=C), fpath))
    for lr, leaves, mleaf in itertools.product((0.02, 0.04, 0.08), (7, 15, 31), (100, 200, 500)):
        tasks.append(("gbm", dict(gbm_lr=lr, gbm_leaves=leaves, gbm_min_leaf=mleaf), fpath))
    for hid, alpha in itertools.product(((32,), (64, 32), (128, 64)), (1e-3, 1e-2, 1e-1)):
        tasks.append(("mlp", dict(mlp_hidden=hid, mlp_alpha=alpha), fpath))
    log(f"stage 2: {len(tasks)} model configs")
    with ProcessPoolExecutor(max_workers=10) as ex:
        out = list(ex.map(eval_model_config, tasks))
    s2 = pd.DataFrame([o for o, _ in out]).sort_values(["model", "val_logloss"])
    s2.to_csv(OUT / "stage2_model_params.csv", index=False)
    best_model_hp = {}
    preds = {}
    for name in ("logistic_full", "gbm", "mlp"):
        i = min((k for k, (o, _) in enumerate(out) if o["model"] == name), key=lambda k: out[k][0]["val_logloss"])
        best_model_hp.update({k: v for k, v in tasks[i][1].items()})
        preds[name] = out[i][1]
    tr, va = split(f)
    yv = va.y.values
    ens = np.mean([preds[n] for n in preds], axis=0)
    log("stage 2 best per model:\n" + s2.groupby("model").head(1).round(4).to_string(index=False))

    # original (untuned) vs tuned on the validation year, paired bootstrap
    f0 = add_model_columns(build_features(_data()))
    tr0, va0 = split(f0)
    assert (va0.match_key.values == va.match_key.values).all()
    ens0 = np.mean([fit_predict(tr0, va0, n) for n in ("logistic_full", "gbm", "mlp")], axis=0)
    elo0 = fit_predict(tr0, va0, "elo")
    d = logloss(ens, yv) - logloss(ens0, yv)
    m, lo, hi = boot_ci(d)
    summary = dict(n_val=len(va), val_ll_elo=float(logloss(elo0, yv).mean()),
                   val_ll_ensemble_original=float(logloss(ens0, yv).mean()),
                   val_ll_ensemble_tuned=float(logloss(ens, yv).mean()),
                   tuned_minus_original=m, ci_lo=lo, ci_hi=hi)
    log("validation summary: " + json.dumps({k: round(v, 4) for k, v in summary.items()}))
    best_model_hp = {k: (list(v) if isinstance(v, tuple) else v) for k, v in best_model_hp.items()}
    json.dump(dict(rating_params=best_feat, model_params={**DEFAULT_MODEL_HP, **best_model_hp},
                   validation=summary), open(OUT / "tuned_params.json", "w"), indent=2, default=list)
    log(f"wrote {OUT / 'tuned_params.json'}")


if __name__ == "__main__":
    main()
