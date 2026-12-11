"""Shared, cached steps of the pipeline (each saved under data/processed)."""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import torch

from .config import PROCESSED, TRAIN_END
from .features.build import TARGET_KEY, serve_table
from .models import serve_net
from .models.pressure import PressureModel, fit_pressure
from .tennis.inmatch import estimate_prior_strength

PRETRAINED = PROCESSED / "serve_net_pretrained.pt"
PRESSURE = PROCESSED / "pressure_model.pkl"
PRESSURE_DB = PROCESSED / "pressure_debiased.pkl"
INMATCH = PROCESSED / "inmatch_config.json"


def pretrained(rebuild: bool = False) -> serve_net.Prepared:
    if PRETRAINED.exists() and not rebuild:
        return serve_net.load(PRETRAINED)
    torch.set_num_threads(4)
    prep = serve_net.pretrain(serve_table())
    serve_net.save(prep, PRETRAINED)
    return prep


def pressure_model(rebuild: bool = False, target_key: str = TARGET_KEY) -> PressureModel:
    """ATP port: one pressure model per target player (tour-wide effects + his own deviations)."""
    path = PROCESSED / f"pressure_model_{target_key.replace(' ', '_')}.pkl"
    if path.exists() and not rebuild:
        return pickle.loads(path.read_bytes())
    from .data.mcp import point_table
    pm = fit_pressure(point_table(), target_key, before=TRAIN_END)
    path.write_bytes(pickle.dumps(pm))
    return pm


def pressure_debiased(rebuild: bool = False):
    """(selection null, de-biased pressure model): see models/pressure_null.py."""
    if PRESSURE_DB.exists() and not rebuild:
        return pickle.loads(PRESSURE_DB.read_bytes())
    from .data.mcp import point_table
    from .models.pressure_null import fit_pressure_debiased, selection_null
    pts = point_table()
    null = selection_null(pts, TARGET_KEY, TRAIN_END)
    out = (null, fit_pressure_debiased(pts, TARGET_KEY, null, before=TRAIN_END))
    PRESSURE_DB.write_bytes(pickle.dumps(out))
    return out


def match_pairs(rows: pd.DataFrame, zcol: str) -> pd.DataFrame:
    """One row per match: winner-serving and loser-serving rows side by side."""
    w = rows[rows["server_won_match"]].set_index("match_id")
    l = rows[~rows["server_won_match"]].set_index("match_id")
    return w.join(l, lsuffix="_w", rsuffix="_l", how="inner")


def prior_spread(rows: pd.DataFrame, zcol: str) -> dict:
    """Empirical-Bayes prior for the in-match model, from matches with serve statistics.

    tau2: variance of a player's true match-day serve log-odds around the prediction;
    rho:  correlation of the two players' deviations in the same match;
    n0:   tau2 expressed as Beta-prior points."""
    j = match_pairs(rows[rows["svpt"].notna()], zcol)
    lg = lambda k, n: np.log((k + 0.5) / (n - k + 0.5))
    rng = np.random.default_rng(0)
    flip = rng.random(len(j)) < 0.5
    ew, el = lg(j.sv_won_w, j.svpt_w) - j[zcol + "_w"], lg(j.sv_won_l, j.svpt_l) - j[zcol + "_l"]
    ea, eb = np.where(flip, ew, el), np.where(flip, el, ew)
    za = np.where(flip, j[zcol + "_w"], j[zcol + "_l"])
    zb = np.where(flip, j[zcol + "_l"], j[zcol + "_w"])
    na, nb = np.where(flip, j.svpt_w, j.svpt_l), np.where(flip, j.svpt_l, j.svpt_w)
    pa, pb = 1 / (1 + np.exp(-za)), 1 / (1 + np.exp(-zb))
    ta = np.var(ea) - np.mean(1 / (na * pa * (1 - pa)))
    tb = np.var(eb) - np.mean(1 / (nb * pb * (1 - pb)))
    tau2 = (ta + tb) / 2
    rho = float(np.cov(ea, eb)[0, 1] / tau2)
    mu = np.r_[pa, pb]
    n0_logit = float(1 / (tau2 * np.mean(mu * (1 - mu))) - 1)
    n0_beta = estimate_prior_strength(np.r_[j.sv_won_w, j.sv_won_l], np.r_[j.svpt_w, j.svpt_l],
                                      1 / (1 + np.exp(-np.r_[j[zcol + "_w"], j[zcol + "_l"]])))
    return {"tau2": float(tau2), "rho": rho, "n0": n0_logit, "n0_beta": n0_beta, "n_matches": int(len(j))}


def save_inmatch_config(d: dict) -> None:
    INMATCH.write_text(json.dumps(d, indent=1))


def load_inmatch_config() -> dict:
    return json.loads(INMATCH.read_text()) if INMATCH.exists() else {}
