"""Our model's forecast for one match, before it and at each set break.

serve network (pretrained, or fine-tuned on Swiatek with data up to the month
before)  ->  each player's expected serve-point rate  ->  prior over the match's
true rates (n0, rho)  ->  Markov chain with the pressure model  ->  P(A wins),
updated by Bayes' rule as sets finish.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import TRAIN_END
from ..models.pressure import PressureModel
from ..models.serve_net import Prepared, fine_tune
from ..tennis.inmatch import InMatchForecaster
from ..tennis.scoring import A, B, MatchFormat, WTA_REGULAR, WTA_SLAM, format_for

SLAM_CANON = {"australian open", "roland garros", "wimbledon", "us open"}


@dataclass
class InMatchConfig:
    n0: float = 75.0           # prior worth of the pre-match serve rates, in points
    rho: float = 0.0           # correlation of the two players' match-day deviations (log-odds)
    kappa: float = 1.0         # sharpen (>1) or soften (<1) the predicted serve-rate gap
    k: int = 41                # grid points per axis


ATP_REGULAR = MatchFormat(3, 7, 7)
ATP_SLAM = MatchFormat(5, 7, 10)          # best of five, 10-point final-set tiebreak (since 2022)


def fmt_for_canon(canon: str, best_of: int | None = None) -> MatchFormat:
    """ATP port: Slams are best of five with a 10-point final-set tiebreak; a given best_of wins."""
    slam = canon in SLAM_CANON
    bo = int(best_of) if best_of in (3, 5) else (5 if slam else 3)
    return MatchFormat(bo, 7, 10 if slam else 7)


@dataclass
class OurModel:
    prep: Prepared
    pressure: PressureModel | None
    cfg: InMatchConfig
    target_key: str
    pressure_db: PressureModel | None = None          # the same, de-biased for selection (post hoc)
    finetuned: dict = field(default_factory=dict)     # cutoff Timestamp -> ServeNet
    ft_info: dict = field(default_factory=dict)

    # ---- serve rates -------------------------------------------------------------------
    def fit_walk_forward(self, rows: pd.DataFrame, cutoffs: list[pd.Timestamp]) -> None:
        for c in cutoffs:
            net, info = fine_tune(self.prep, rows, self.target_key, c)
            self.finetuned[c] = net
            self.ft_info[c] = {k: v for k, v in info.items() if k != "curve"}

    def net_for(self, date: pd.Timestamp, variant: str):
        if variant == "pretrained" or not self.finetuned:
            return None
        usable = [c for c in self.finetuned if c <= date]
        return self.finetuned[max(usable)] if usable else None

    def serve_logits(self, pair: pd.DataFrame, key_a: str, variant: str = "finetuned") -> tuple[float, float]:
        """(logit pA, logit pB) from the match's two serve rows (A serving, B serving)."""
        ra = pair[pair["server_key"] == key_a]
        rb = pair[pair["server_key"] != key_a]
        df = pd.concat([ra.iloc[:1], rb.iloc[:1]])
        if variant == "kalman":
            z = df["base_logit"].to_numpy(float)
        else:
            net = self.net_for(df["date"].iloc[0], variant)
            z = self.prep.predict_logit(df, net)
        zbar = z.mean()
        z = zbar + self.cfg.kappa * (z - zbar)
        return float(z[0]), float(z[1])

    # ---- the in-match forecaster -----------------------------------------------------------
    def forecaster(self, zA: float, zB: float, canon: str, target_side: int | None,
                   pressure: str = "full") -> InMatchForecaster:
        """pressure: 'none', 'tour' (tour-wide effects only) or 'full' (plus the target's own);
        'tour_db' and 'full_db' use the selection-de-biased pressure model instead."""
        fn = None
        pm = self.pressure_db if pressure.endswith("_db") else self.pressure
        if pm is not None and pressure != "none":
            fn = pm.pressure_fn(target_side if pressure.startswith("full") else None)
        muA, muB = 1 / (1 + np.exp(-zA)), 1 / (1 + np.exp(-zB))
        return InMatchForecaster(muA, muB, n0A=self.cfg.n0, fmt=fmt_for_canon(canon), pressure=fn,
                                 k=self.cfg.k, prior="logitnormal", rho=self.cfg.rho)


def monthly_cutoffs(start: pd.Timestamp = TRAIN_END, end: pd.Timestamp | None = None) -> list[pd.Timestamp]:
    end = end or pd.Timestamp("2026-12-01", tz="UTC")
    months = pd.date_range(start.normalize() + pd.offsets.MonthBegin(1), end, freq="MS", tz="UTC")
    return [start] + list(months)
