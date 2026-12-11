"""What the data says about the beliefs we tune: momentum, temperament, time of day.

Momentum and temperament, from every charted point of hers before a date: does
she win more (or fewer) points than the model expects

* per game she leads by in the set (front-running, capped at 3),
* per game she trails by (fighting back, or wilting),
* per set she leads by,
* on her serve facing a break point, and on return holding one?

Each point is measured against the model as it stands (the server's serve rate
in that match, plus the pressure model's shifts), so the numbers are what these
beliefs would add. Leading is itself a sign of a good day, and measuring points
against the match's own serve rate makes that look like a negative "lead"
effect even when every point is independent. So each match is also replayed
many times with points drawn from the model (no momentum), the same regression
is fitted to the replays, and that selection effect is subtracted.

Time of day: her serve and return points against the network's prediction, by
the local hour her matches were scheduled to start (Kalshi's start times).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.kalshi_parse import load_bundle
from ..data.mcp import match_format
from ..models.pressure import PressureModel, features_from_ctx, features_from_frame, fit_logistic, match_offsets
from ..tennis.markov import context_for
from ..tennis.scoring import A, B, Score, advance

NAMES = ["lead_boost", "trail_boost", "set_lead_boost", "bp_serve", "bp_return"]


def _features(her_serves: np.ndarray, her_lead: np.ndarray, her_sets: np.ndarray, bp: np.ndarray) -> np.ndarray:
    """Columns in the server's log-odds: + when she serves, - when she returns."""
    sgn = np.where(her_serves, 1.0, -1.0)
    return np.column_stack([np.clip(her_lead, 0, 3) * sgn, np.clip(-her_lead, 0, 3) * sgn, her_sets * sgn,
                            (bp & her_serves).astype(float), -(bp & ~her_serves).astype(float)])


def _model_shift(pm: PressureModel, X: np.ndarray, her_serves: np.ndarray) -> np.ndarray:
    tour = X @ pm.beta.to_numpy() - pm.center_all
    hers = np.where(her_serves, X @ pm.delta.to_numpy() - pm.center_srv, X @ pm.gamma.to_numpy() - pm.center_ret)
    return tour + hers


def her_points(points: pd.DataFrame, target: str, before: pd.Timestamp) -> pd.DataFrame:
    d = points[((points["p1_key"] == target) | (points["p2_key"] == target)) & (points["date"] < before)].copy()
    she_p1 = (d["p1_key"] == target).to_numpy()
    d["her_side"] = np.where(she_p1, A, B)
    d["her_serves"] = (d["server"].to_numpy() == d["her_side"].to_numpy())
    ga, gb = d["games_a"].to_numpy(), d["games_b"].to_numpy()
    sa, sb = d["sets_a"].to_numpy(), d["sets_b"].to_numpy()
    d["her_lead"] = np.where(she_p1, ga - gb, gb - ga)
    d["her_sets"] = np.where(she_p1, sa - sb, sb - sa)
    d["bp"] = d["kind"].eq("break_point").to_numpy()
    return d


def _fit(df: pd.DataFrame, X_p: np.ndarray, pm: PressureModel, ridge: float = 1.0):
    F = _features(df["her_serves"].to_numpy(), df["her_lead"].to_numpy(), df["her_sets"].to_numpy(),
                  df["bp"].to_numpy())
    off = match_offsets(df) + _model_shift(pm, X_p, df["her_serves"].to_numpy())
    w, cov = fit_logistic(F, df["server_won"].to_numpy(float), off, np.full(F.shape[1], ridge))
    return w, np.sqrt(np.diag(cov))


def _simulate(d: pd.DataFrame, pm: PressureModel, reps: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Her matches replayed with points drawn from the model (match serve rates + pressure shifts)."""
    rng = np.random.default_rng(seed)
    recs, xs = [], []
    for mid, g in d.groupby("match_id", sort=False):
        fmt = match_format(g["final_tb"].iloc[0], int(g["best_of"].iloc[0]))   # ATP port: was 3
        if fmt is None:
            continue
        her = int(g["her_side"].iloc[0])
        rate = g.groupby("server")["server_won"].mean()
        if len(rate) < 2:
            continue
        lg = {k: np.log(np.clip(v, 0.2, 0.9) / (1 - np.clip(v, 0.2, 0.9))) for k, v in rate.items()}
        first = int(g.sort_values("pt")["server"].iloc[0])
        fn = pm.pressure_fn(her)
        for k in range(reps):
            s = Score(server=first)
            n = 0
            while not s.is_over(fmt) and n < 400:
                ctx = context_for(s, fmt)
                srv = ctx.server
                p = 1 / (1 + np.exp(-(lg[srv] + fn(ctx))))
                won = rng.random() < p
                her_lead = s.games[her] - s.games[1 - her] if not s.in_tiebreak else 0
                recs.append((f"{mid}#{k}", srv, int(won), srv == her, her_lead, s.sets[her] - s.sets[1 - her],
                             ctx.kind == "break_point"))
                xs.append(features_from_ctx(ctx))
                s = advance(s, srv if won else 1 - srv, fmt)
                n += 1
    sim = pd.DataFrame(recs, columns=["match_id", "server", "server_won", "her_serves", "her_lead", "her_sets", "bp"])
    return sim, np.vstack(xs)


def temperament_estimates(points: pd.DataFrame, pm: PressureModel, target: str, before: pd.Timestamp,
                          reps: int = 20, seed: int = 0) -> pd.DataFrame:
    d = her_points(points, target, before)
    # in a tiebreak the games are 6-6: no lead
    d.loc[(d["games_a"] == 6) & (d["games_b"] == 6), "her_lead"] = 0
    raw, se = _fit(d, features_from_frame(d), pm)
    sim, Xs = _simulate(d, pm, reps, seed)
    null, _ = _fit(sim, Xs, pm)
    return pd.DataFrame({"raw": raw, "selection_null": null, "estimate": raw - null, "se": se}, index=NAMES).assign(
        n_points=len(d), n_matches=d["match_id"].nunique())


def time_of_day(ours, events: list[str], rows: pd.DataFrame, rs: pd.DataFrame, target: str) -> pd.DataFrame:
    """Her serve and return points against the fine-tuned network's prediction, by local start hour."""
    from .player_vs_kalshi import EVENTS, link_pair
    from .player_vs_kalshi import _local_hour
    out = []
    for e in events:
        m = load_bundle(EVENTS / f"{e}.json")["match"]
        pair = link_pair(m, rows)
        if len(pair) != 2 or pair["svpt"].isna().any() or pair["retired"].any():
            continue

        class _C:                       # the minimum Ours.serve_logits needs
            pass
        c = _C()
        c.event, c.pair, c.date, c.canon, c.surface = e, pair, m["sched_start"], pair["canon"].iloc[0], pair["surface"].iloc[0]
        zh, zo = ours.serve_logits(c)
        her, opp = pair[pair["server_key"] == target].iloc[0], pair[pair["server_key"] != target].iloc[0]
        lg = lambda k, n: np.log((k + 0.5) / (n - k + 0.5))
        hour = _local_hour(e, m["sched_start"].timestamp(), rs, c.canon, m.get("tournament") or "")
        out.append({"event": e, "date": m["sched_start"], "canon": c.canon, "local_hour": hour,
                    "srv_resid": lg(her["sv_won"], her["svpt"]) - zh, "srv_n": her["svpt"],
                    "ret_resid": -(lg(opp["sv_won"], opp["svpt"]) - zo), "ret_n": opp["svpt"]})
    d = pd.DataFrame(out)
    if d.empty:
        return d
    d["session"] = pd.cut(d["local_hour"], [0, 13, 17, 24.01], right=False, labels=["before 13:00", "13-17", "17:00 on"])
    return d
