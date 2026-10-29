from __future__ import annotations

import numpy as np
import pandas as pd

from ..schema import KEY, check_predictions

_EPS = 1e-12


def _arrays(p, y, w):
    p, y = np.asarray(p, float), np.asarray(y, float)
    w = np.ones(len(p)) if w is None else np.asarray(w, float)
    return p, y, w


def brier_score(p, y, w=None) -> float:
    p, y, w = _arrays(p, y, w)
    return float(np.sum(w * (p - y) ** 2) / np.sum(w))


def log_loss(p, y, w=None, eps: float = _EPS) -> float:
    p, y, w = _arrays(p, y, w)
    p = np.clip(p, eps, 1 - eps)
    return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w))


def accuracy(p, y, w=None) -> float:
    p, y, w = _arrays(p, y, w)
    return float(np.sum(w * ((p > 0.5) == (y == 1))) / np.sum(w))


def calibration_table(p, y, n_bins: int = 10, strategy: str = "uniform", w=None) -> pd.DataFrame:
    p, y, w = _arrays(p, y, w)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    df = pd.DataFrame({"bin": idx, "n": 1, "w": w, "wp": w * p, "wy": w * y})
    g = df.groupby("bin").sum()
    return pd.DataFrame({
        "bin_lo": edges[g.index], "bin_hi": edges[g.index + 1],
        "mean_pred": g.wp / g.w, "frac_pos": g.wy / g.w,
        "n": g.n, "weight": g.w / g.w.sum(),
    }).reset_index(drop=True)


def expected_calibration_error(p, y, n_bins: int = 10, strategy: str = "uniform", w=None) -> float:
    t = calibration_table(p, y, n_bins, strategy, w)
    return float(np.sum(t.weight * np.abs(t.mean_pred - t.frac_pos)))


def attach_outcomes(preds: pd.DataFrame, points: pd.DataFrame, weighting: str = "match") -> pd.DataFrame:
    check_predictions(preds, points)
    df = preds[KEY + ["p1_win"]].merge(points[KEY + ["match_winner"]], on=KEY)
    df["y"] = (df["match_winner"] == 1).astype(float)
    if weighting == "match":
        df["w"] = 1.0 / df.groupby("match_id")["pt"].transform("size")
    elif weighting == "point":
        df["w"] = 1.0
    else:
        raise ValueError("weighting must be 'match' or 'point'")
    return df.sort_values(KEY).reset_index(drop=True)


def evaluate_forecasts(preds: pd.DataFrame, points: pd.DataFrame, weighting: str = "match",
                       n_bins: int = 10) -> dict:
    df = attach_outcomes(preds, points, weighting)
    pre = df[df["pt"] == 0]
    return {
        "brier": brier_score(df.p1_win, df.y, df.w),
        "log_loss": log_loss(df.p1_win, df.y, df.w),
        "ece": expected_calibration_error(df.p1_win, df.y, n_bins, w=df.w),
        "accuracy": accuracy(df.p1_win, df.y, df.w),
        "prematch_brier": brier_score(pre.p1_win, pre.y),
        "prematch_log_loss": log_loss(pre.p1_win, pre.y),
        "n_matches": int(df["match_id"].nunique()),
        "n_points": int(len(df)),
    }


def compare_models(preds_by_model: dict[str, pd.DataFrame], points: pd.DataFrame,
                   weighting: str = "match") -> pd.DataFrame:
    return pd.DataFrame({name: evaluate_forecasts(p, points, weighting)
                         for name, p in preds_by_model.items()}).T


def metrics_by_phase(preds: pd.DataFrame, points: pd.DataFrame, n_phases: int = 4,
                     weighting: str = "match") -> pd.DataFrame:
    df = attach_outcomes(preds, points, weighting)
    frac = df["pt"] / df.groupby("match_id")["pt"].transform("size")
    df["phase"] = np.minimum((frac * n_phases).astype(int), n_phases - 1)
    rows = {ph: {"brier": brier_score(g.p1_win, g.y, g.w), "log_loss": log_loss(g.p1_win, g.y, g.w),
                 "n_points": len(g)} for ph, g in df.groupby("phase")}
    return pd.DataFrame(rows).T.rename_axis("phase")


def bootstrap_diff(preds_a: pd.DataFrame, preds_b: pd.DataFrame, points: pd.DataFrame,
                   metric: str = "brier", n_boot: int = 2000, weighting: str = "match",
                   seed: int = 0, ci: float = 0.95) -> dict:
    losses = {
        "brier": lambda p, y: (p - y) ** 2,
        "log_loss": lambda p, y: -(y * np.log(np.clip(p, _EPS, 1)) + (1 - y) * np.log(np.clip(1 - p, _EPS, 1))),
    }
    loss = losses[metric]
    a = attach_outcomes(preds_a, points, weighting)
    b = attach_outcomes(preds_b, points, weighting)
    a["d"] = a.w * (loss(a.p1_win.to_numpy(), a.y.to_numpy()) - loss(b.p1_win.to_numpy(), b.y.to_numpy()))
    per = a.groupby("match_id").agg(d=("d", "sum"), w=("w", "sum"))
    d, w = per.d.to_numpy(), per.w.to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].sum(1) / w[idx].sum(1)
    lo, hi = np.quantile(boots, [(1 - ci) / 2, (1 + ci) / 2])
    return {"diff": float(d.sum() / w.sum()), "ci_lo": float(lo), "ci_hi": float(hi),
            "frac_boot_a_not_better": float(np.mean(boots >= 0))}
