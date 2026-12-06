"""Walk-forward pre-match models trained on TML (2016 onward), predicting each test block
with models fit only on matches before the block starts.

Every model is made exactly antisymmetric: training data are augmented with the swapped
copy of each match, and predictions average p(A,B) and 1 - p(B,A).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import ANTI, FEATURES, SYM

ELO_ONLY = ["logit_elo"]
ELO_RANK = ["logit_elo", "logit_markov", "d_lrank", "d_lpts"]


def _swap(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns:
        if c in ANTI:
            X[c] = -X[c]
    return X


def _augment(X, y):
    return pd.concat([X, _swap(X)], ignore_index=True), np.concatenate([y, 1 - y])


DEFAULT_MODEL_HP = dict(lr_C=0.3, gbm_iter=400, gbm_lr=0.04, gbm_leaves=15, gbm_min_leaf=200, gbm_l2=1.0,
                        mlp_hidden=(64, 32), mlp_alpha=1e-2)


def make_models(seed=0, hp=None):
    """Defaults = the original hand-set values; tuned values come from M3/scripts/tune_2024.py."""
    h = {**DEFAULT_MODEL_HP, **(hp or {})}
    return {
        "elo": (ELO_ONLY, lambda: LogisticRegression(C=1.0, fit_intercept=False)),
        "elo_rank_markov": (ELO_RANK, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0))),
        "logistic_full": (FEATURES, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=h["lr_C"], max_iter=2000))),
        "gbm": (FEATURES, lambda: HistGradientBoostingClassifier(
            max_iter=h["gbm_iter"], learning_rate=h["gbm_lr"], max_leaf_nodes=h["gbm_leaves"],
            min_samples_leaf=h["gbm_min_leaf"], l2_regularization=h["gbm_l2"], random_state=seed)),
        "mlp": (FEATURES, lambda: make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=tuple(h["mlp_hidden"]), alpha=h["mlp_alpha"], learning_rate_init=1e-3, batch_size=512,
            max_iter=60, early_stopping=True, n_iter_no_change=6, random_state=seed))),
    }


def _prep(f, cols):
    return f[cols].astype(float).fillna(0.0)


def walk_forward(feat: pd.DataFrame, test: pd.DataFrame, blocks, train_start="2016-01-01",
                 models=None, log=print) -> pd.DataFrame:
    """`test` carries feature columns + a `date`; blocks = list of (start, end) dates."""
    models = models or make_models()
    out = pd.DataFrame(index=test.index)
    for name in models:
        out[name] = np.nan
    for b0, b1 in blocks:
        # 7-day guard: TML match dates are estimates, so stay clear of the block start;
        # also never train on a test match itself
        tr = feat[(feat.date >= train_start) & (feat.date < b0 - pd.Timedelta(days=7))]
        tr = tr[~tr.match_key.isin(test.match_key[test.date >= b0])]
        te_idx = test.index[(test.date >= b0) & (test.date < b1)]
        if len(te_idx) == 0:
            continue
        te = test.loc[te_idx]
        for name, (cols, mk) in models.items():
            X, y = _augment(_prep(tr, cols), tr.y.values.astype(int))
            mdl = mk().fit(X, y)
            Xt = _prep(te, cols)
            p = 0.5 * (mdl.predict_proba(Xt)[:, 1] + 1 - mdl.predict_proba(_swap(Xt))[:, 1])
            out.loc[te_idx, name] = p
        log(f"block {b0}..{b1}: train {len(tr)}, test {len(te_idx)}")
    out["ensemble"] = out[["logistic_full", "gbm", "mlp"]].mean(axis=1)
    return out
