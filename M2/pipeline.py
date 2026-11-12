from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "M1"), str(Path(__file__).resolve().parent)]
warnings.filterwarnings("ignore", category=UserWarning)

from evaluation.baselines import BASELINES  # noqa: E402
from evaluation.schema import KEY, from_paris_tables  # noqa: E402
from paris_forecast.data import load_all  # noqa: E402
from paris_forecast.markov import MatchFormat, ScoreState, win_prob_at_state  # noqa: E402
from paris_forecast.model import ForecasterConfig, ParisForecaster  # noqa: E402
from paris_forecast.ratings import RatingConfig  # noqa: E402

from mm.scoring import next_state  # noqa: E402

PROCESSED = ROOT / "data" / "processed"                 # cleaned data (preferred)
RAW_DATA = ROOT / "data" / "tennis_MatchChartingProject"
DATA = PROCESSED if (PROCESSED / "quality_report.json").exists() else RAW_DATA
CONFIG = ROOT / "M1" / "results" / "chosen_config.json"


def data_fingerprint(data=DATA) -> dict:
    data = Path(data)
    report = data / "quality_report.json"
    if report.exists():
        r = json.loads(report.read_text(encoding="utf-8"))
        return {"source": "processed", "schema": r.get("schema_version"),
                "source_commit": r.get("source", {}).get("commit"),
                "rows": {k: v.get("rows") for k, v in r.get("outputs", {}).items()},
                "date_range": r.get("date_range")}
    return {"source": "raw", "path": str(data)}


def load(data=DATA):
    matches, points, serve = load_all(data)
    pts = from_paris_tables(matches, points)
    extra = matches[["match_id", "tournament", "indoor", "tour_level", "best_of", "final_set_rule"]]
    pts = pts.merge(extra, on="match_id", how="left")
    return matches, pts, serve


def eval_mask(pts: pd.DataFrame, start, end=None, surface="Hard") -> pd.Series:
    m = (pts["date"] >= start) & pts["tour_level"] & (pts["surface"] == surface)
    if end is not None:
        m &= pts["date"] < end
    return m


def forecaster_config(path=CONFIG) -> ForecasterConfig:
    c = json.loads(Path(path).read_text())
    return ForecasterConfig(rating=RatingConfig(**c["rating"]), k_gap=c["k_gap"], n0=c["n0"])


# ------------------------------------------------------------------ baselines
def baseline_predictions(pts: pd.DataFrame, train_end, test_mask: pd.Series) -> dict[str, pd.DataFrame]:
    train = pts[pts["date"] < train_end]
    later = pts[pts["date"] >= train_end]
    test_ids = set(pts.loc[test_mask, "match_id"])
    out = {}
    for name, cls in BASELINES.items():
        p = cls().fit(train).predict(later)
        out[name] = p[p["match_id"].isin(test_ids)].reset_index(drop=True)
    return out


# --------------------------------------------------------------- domain model
def _state(r) -> ScoreState:
    return ScoreState(int(r.set1), int(r.set2), int(r.games1), int(r.games2),
                      max(int(r.pts1), 0), max(int(r.pts2), 0), r.server == 1, bool(r.in_tb))


def _price(pA, pB, st, fmt):
    if st is None:
        return np.nan
    try:
        return win_prob_at_state(pA, pB, st, fmt)
    except RecursionError:
        return np.nan


def domain_match_path(pA0, pB0, g: pd.DataFrame, fmt: MatchFormat, n0: float) -> pd.DataFrame:
    dyn, stat, up, down = (np.empty(len(g)) for _ in range(4))
    prior, served, won = np.array([pA0, pB0]), np.zeros(2), np.zeros(2)   # index 0 = player 1

    def serve_probs(served, won):   # posterior mean of each player's serve-win probability
        return (n0 * prior + won) / (n0 + served)

    for i, r in enumerate(g.itertuples(index=False)):
        st, k = _state(r), 0 if r.server == 1 else 1
        dyn[i] = _price(*serve_probs(served, won), st, fmt)
        stat[i] = _price(pA0, pB0, st, fmt)
        for p1_won, arr in ((True, up), (False, down)):
            nxt = next_state(st, p1_won, fmt)
            s, w = served.copy(), won.copy()
            s[k] += 1
            w[k] += p1_won == (k == 0)          # did the server win this hypothetical point?
            arr[i] = float(p1_won) if nxt is None else _price(*serve_probs(s, w), nxt, fmt)
        served[k] += 1
        won[k] += r.point_winner == r.server
    out = g[KEY].copy()
    out["p1_win"], out["p_static"], out["p_up"], out["p_down"] = dyn, stat, up, down
    # a handful of malformed score states: carry the last good price forward
    return out.ffill().bfill()


def domain_predictions(pts: pd.DataFrame, serve: pd.DataFrame, test_mask: pd.Series,
                       cfg: ForecasterConfig | None = None, log=print) -> pd.DataFrame:
    cfg = cfg or forecaster_config()
    test = pts[test_mask].copy()
    test["in_tb"] = in_tiebreak(test)
    test["month"] = test["date"].dt.to_period("M").dt.to_timestamp()
    frames = []
    for month, gm in test.groupby("month"):
        f = ParisForecaster(cfg).fit(serve, month)
        for mid, g in gm.groupby("match_id", sort=False):
            r0 = g.iloc[0]
            pA0, pB0 = f.serve_probs(r0.player1, r0.player2, r0.surface, bool(r0.indoor))
            fmt = MatchFormat(int(r0.best_of), r0.final_set_rule)
            path = domain_match_path(pA0, pB0, g.sort_values("pt"), fmt, cfg.n0)
            path["pA0"], path["pB0"] = pA0, pB0
            frames.append(path)
        log(f"  domain model {month:%Y-%m}: {gm['match_id'].nunique()} matches")
    out = pd.concat(frames, ignore_index=True)
    out["p_prematch"] = out.groupby("match_id")["p1_win"].transform("first")
    return out


def in_tiebreak(pts: pd.DataFrame) -> pd.Series:
    final = (pts["set1"] + pts["set2"]) == (pts["best_of"] - 1)
    adv_final = final & (pts["final_set_rule"] == "adv")
    return (pts["games1"] == 6) & (pts["games2"] == 6) & ~adv_final


def as_model(preds: pd.DataFrame, col: str) -> pd.DataFrame:
    out = preds[KEY].copy()
    out["p1_win"] = preds[col].clip(0, 1).to_numpy()
    return out
