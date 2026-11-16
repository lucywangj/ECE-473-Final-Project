"""Reproducible five-model forecasting and leakage-safe replay handoff."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from .baselines import BASELINES
from .metrics.forecast import (attach_outcomes, bootstrap_diff, calibration_table,
                              compare_models, metrics_by_phase)
from .schema import KEY, SCORE_COLS, check_predictions, from_paris_tables, match_table
from paris_forecast.markov import MatchFormat
from paris_forecast.model import ForecasterConfig, ParisForecaster
from paris_forecast.ratings import RatingConfig
from paris_forecast.tml import drop_mcp_overlap

MODELS = ["domain", "constant", "elo", "point_share", "logistic"]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return ForecasterConfig(rating=RatingConfig(**raw["rating"]),
                            k_gap=raw["k_gap"], n0=raw["n0"])


def fit_models(matches, evaluation, serve, asof, config, supplement=None, results=None):
    """All five models see identical eligible completed match IDs before cutoff.

    Optional TennisMyLife history, dated before the cutoff with MCP-covered matches
    dropped: `supplement` serve rows feed the domain ratings and `results` feed the
    Elo ratings inside every Elo-based baseline. Baselines cannot use serve totals
    and TML has no point paths, so this is the closest to equal information.
    """
    asof = pd.Timestamp(asof)
    lo = asof - pd.Timedelta(days=365.25 * config.rating.lookback_years)
    selected = matches[matches.evaluation_eligible & matches.tour_level &
                       matches.date.lt(asof) & matches.date.ge(lo)].copy()
    ids = set(selected.match_id)
    train = evaluation[evaluation.match_id.isin(ids)].copy()
    srv = serve[serve.match_id.isin(ids)].copy()
    if train.empty or srv.empty:
        raise ValueError("Empty training history at cutoff")
    if not train.date.lt(asof).all() or not srv.date.lt(asof).all():
        raise ValueError("Training rows cross forecast cutoff")
    if set(train.match_id) != ids or set(srv.match_id) != ids:
        raise ValueError("The five models do not share exactly the same training matches")
    history = None
    if results is not None:
        history = results[results.date.lt(asof) & results.date.ge(lo)]
        history = drop_mcp_overlap(history, match_table(train))
    fitted = {}
    for name, cls in BASELINES.items():
        baseline = cls().fit(train, history=history)
        # During each held-out fold, no outcome updates. In-match updates still
        # consume only the current match's earlier points.
        if name == "elo":
            baseline.update_on_predict = False
        elif hasattr(baseline, "elo"):
            baseline.elo.update_on_predict = False
        fitted[name] = baseline
    domain_serve, n_extra = srv, 0
    if supplement is not None:
        extra = supplement[supplement.date.lt(asof) & supplement.date.ge(lo)]
        extra = drop_mcp_overlap(extra, srv)
        n_extra = extra.match_id.nunique()
        domain_serve = pd.concat([srv, extra[srv.columns.intersection(extra.columns)]], ignore_index=True)
    fitted["domain"] = ParisForecaster(config).fit(domain_serve, asof=asof)
    fitted["domain"].supplement_matches_ = n_extra
    fitted["domain"].history_matches_ = 0 if history is None else len(history)
    return fitted, selected


def predict_models(fitted, matches, points, evaluation):
    """Return one probability before each point, using existing model equations."""
    predictions = {name: fitted[name].predict(evaluation) for name in BASELINES}
    paths = {mid: g.sort_values("pt") for mid, g in points.groupby("match_id", sort=False)}
    keys = {mid: g[KEY].sort_values("pt") for mid, g in evaluation.groupby("match_id", sort=False)}
    domain, diagnostics = [], []
    for m in matches.sort_values(["date", "match_id"]).itertuples(index=False):
        model = fitted["domain"]
        pred = keys[m.match_id].copy()
        pred["p1_win"] = model.inplay_path(
            m.p1, m.p2, paths[m.match_id], fmt=MatchFormat(int(m.best_of), m.final_set_rule),
            surface=m.surface, indoor=bool(m.indoor))
        domain.append(pred)
        diagnostics.append({"match_id": m.match_id,
                            "p1_known_to_domain": m.p1 in model.ratings.players_,
                            "p2_known_to_domain": m.p2 in model.ratings.players_})
    predictions["domain"] = pd.concat(domain, ignore_index=True)
    for pred in predictions.values():
        check_predictions(pred, evaluation)
        if not np.isfinite(pred.p1_win).all():
            raise ValueError("A model returned nonfinite probabilities")
    return predictions, pd.DataFrame(diagnostics)


def write_bundle(out_dir, matches, points, evaluation, predictions, folds, membership,
                 diagnostics, manifest):
    """Features and quotes are separate from current point/final outcome labels."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_manifest.json").unlink(missing_ok=True)
    pd.DataFrame(folds).to_csv(out / "folds.csv", index=False)
    pd.DataFrame(membership).to_csv(out / "fold_membership.csv", index=False)
    matches.to_csv(out / "matches.csv", index=False)
    diagnostics.to_csv(out / "player_coverage.csv", index=False)
    write_csv = lambda df, p: df.to_csv(p, index=False, compression={"method": "gzip", "mtime": 0})
    write_csv(evaluation, out / "evaluation_points.csv.gz")
    features = evaluation.drop(columns=["point_winner", "match_winner"])
    flags = points[KEY + ["in_tiebreak"]].copy()
    flags["pt"] -= 1
    features = features.merge(flags, on=KEY, validate="one_to_one")
    features = features.merge(matches[["match_id", "indoor", "best_of", "final_set_rule"]],
                              on="match_id", validate="many_to_one")
    write_csv(features, out / "features.csv.gz")
    write_csv(evaluation[KEY + ["point_winner"]], out / "point_outcomes.csv.gz")
    match_table(evaluation)[["match_id", "date", "match_winner"]].to_csv(out / "settlements.csv", index=False)
    panel = features[KEY].copy()
    for name in MODELS:
        pred = predictions[name].sort_values(KEY)
        check_predictions(pred, evaluation)
        write_csv(pred, out / f"predictions_{name}.csv.gz")
        panel = panel.merge(pred.rename(columns={"p1_win": name}), on=KEY, validate="one_to_one")
    write_csv(panel, out / "forecast_panel.csv.gz")
    metric_rows, phases, calibrations, comparisons = [], [], [], []
    subsets = {"all_hard": matches.match_id,
               "indoor_hard": matches.loc[matches.indoor, "match_id"]}
    if matches.date.dt.year.eq(2025).any():
        subsets["paris_2025"] = matches.loc[
            matches.date.dt.year.eq(2025) & matches.tournament.str.fullmatch("Paris(?: Masters)?"), "match_id"]
    for subset, ids in subsets.items():
        ev = evaluation[evaluation.match_id.isin(ids)]
        if ev.empty:
            continue
        pred = {name: p[p.match_id.isin(ids)] for name, p in predictions.items()}
        metrics = compare_models(pred, ev).reset_index(names="model")
        metric_rows.append(metrics.assign(subset=subset))
        for name, p in pred.items():
            phase = metrics_by_phase(p, ev).reset_index()
            phases.append(phase.assign(model=name, subset=subset))
            labeled = attach_outcomes(p, ev)
            calibration = calibration_table(labeled.p1_win, labeled.y, w=labeled.w)
            calibrations.append(calibration.assign(model=name, subset=subset))
        for baseline in BASELINES:
            for metric in ("brier", "log_loss"):
                ci = bootstrap_diff(pred["domain"], pred[baseline], ev,
                                    metric=metric, n_boot=2000, seed=473)
                comparisons.append({"subset": subset, "baseline": baseline, "metric": metric, **ci})
    pd.concat(metric_rows, ignore_index=True).to_csv(out / "forecast_metrics.csv", index=False)
    pd.concat(phases, ignore_index=True).to_csv(out / "metrics_by_phase.csv", index=False)
    pd.concat(calibrations, ignore_index=True).to_csv(out / "calibration.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / "bootstrap_domain_minus_baseline.csv", index=False)
    manifest.update({"models": MODELS, "n_test_matches": len(matches), "n_test_points": len(evaluation),
                     "test_min_date": str(matches.date.min().date()),
                     "test_max_date": str(matches.date.max().date()),
                     "probability_timing": "before current point; pt=0 is before first point",
                     "label_contract": "point_outcomes after quote/trade; settlements only after match",
                     "point_time_basis": "ordinal; no point timestamp or latency claims",
                     "metric_weighting": "equal weight per match, including bootstrap resampling unit",
                     "phase_note": "phases use final path length for retrospective reporting only",
                     "versions": {p: version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn"]},
                     "python": platform.python_version(),
                     "outputs": {p.name: file_hash(p) for p in sorted(out.iterdir())
                                 if p.is_file() and p.name != "run_manifest.json"}})
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    return pd.concat(metric_rows, ignore_index=True)


def run_backtest(history, event, out_dir, config, *, start="2025-01-01", end="2026-06-01",
                 event_asof="2026-11-02", smoke=False, provenance=None, supplement=None,
                 results=None, refit="monthly"):
    """Expanding-window backtest on held-out historical matches or the Paris event.

    History = (matches, points, serve); event=None selects held-out historical
    hard-court matches. Evaluation is a retrospective score-state replay: source
    publication timestamps are unknown, so this is not an as-published/live test.

    refit="monthly": historical folds refit on the 1st of each month; Paris is
    frozen before the event. refit="daily": every model refits before each test
    day on all results from earlier days (a live market maker updating after
    finished matches); for Paris, earlier rounds join the training history.
    Matches on the same day never see each other.
    """
    if refit not in ("monthly", "daily"):
        raise ValueError("refit must be 'monthly' or 'daily'")
    hm, hp, hs = history
    if event is not None and refit == "daily":
        em, ep, es = event
        hm = pd.concat([hm, em[hm.columns]], ignore_index=True)
        hp = pd.concat([hp, ep[hp.columns]], ignore_index=True)
        hs = pd.concat([hs, es[hs.columns]], ignore_index=True)
    historical_eval = from_paris_tables(hm[hm.tour_level], hp)
    if event is None:
        candidates = hm[hm.evaluation_eligible & hm.tour_level & hm.surface.eq("Hard") &
                        hm.date.ge(pd.Timestamp(start)) & hm.date.lt(pd.Timestamp(end))].copy()
        if smoke:
            candidates = candidates.sort_values(["date", "match_id"]).head(3)
        if refit == "daily":
            candidates["fold"] = candidates.date.dt.strftime("%Y-%m-%d")
            folds_to_run = [(label, pd.Timestamp(label), group)
                            for label, group in candidates.groupby("fold", sort=True)]
        else:
            candidates["fold"] = candidates.date.dt.to_period("M").astype(str)
            folds_to_run = [(label, pd.Timestamp(label + "-01"), group)
                            for label, group in candidates.groupby("fold", sort=True)]
        target_points = hp[hp.match_id.isin(candidates.match_id)]
        target_eval = historical_eval[historical_eval.match_id.isin(candidates.match_id)]
        protocol = "daily_refit_walk_forward" if refit == "daily" else "monthly_refit_frozen_within_month"
    else:
        em, ep, _ = event
        candidates = em[em.evaluation_eligible & em.surface.eq("Hard")].copy()
        if smoke:
            candidates = candidates.sort_values(["date", "match_id"]).head(3)
        if not candidates.date.ge(pd.Timestamp(event_asof)).all():
            raise ValueError("Event training cutoff is after an evaluation match")
        target_points = ep[ep.match_id.isin(candidates.match_id)]
        target_eval = from_paris_tables(candidates, target_points)
        if refit == "daily":
            folds_to_run = [(f"paris_{day:%Y-%m-%d}", day, group)
                            for day, group in candidates.groupby("date", sort=True)]
            protocol = "daily_refit_walk_forward_event"
        else:
            folds_to_run = [("paris_2026", pd.Timestamp(event_asof), candidates)]
            protocol = "frozen_pre_event_no_cross_match_updates"
    if candidates.empty:
        raise ValueError("No evaluation matches for requested interval")
    combined, folds, membership, diagnostics = {name: [] for name in MODELS}, [], [], []
    for label, cutoff, test_matches in folds_to_run:
        fitted, training = fit_models(hm, historical_eval, hs, cutoff, config, supplement, results)
        if set(training.match_id) & set(test_matches.match_id):
            raise ValueError("Training/test overlap")
        test_eval = target_eval[target_eval.match_id.isin(test_matches.match_id)]
        test_points = target_points[target_points.match_id.isin(test_matches.match_id)]
        predictions, known = predict_models(fitted, test_matches, test_points, test_eval)
        for name, p in predictions.items():
            combined[name].append(p)
        diagnostics.append(known.assign(fold=label))
        fold = {"fold": label, "asof_exclusive": str(cutoff.date()),
                "n_train_matches": len(training),
                "n_domain_supplement_matches": fitted["domain"].supplement_matches_,
                "n_baseline_history_matches": fitted["domain"].history_matches_,
                "n_test_matches": len(test_matches),
                "n_test_points": len(test_eval), "max_train_date": str(training.date.max().date()),
                "min_test_date": str(test_matches.date.min().date()),
                "max_test_date": str(test_matches.date.max().date()),
                "data_age_days": int((cutoff - training.date.max()).days),
                "training_id_sha256": hashlib.sha256("\n".join(sorted(training.match_id)).encode()).hexdigest()}
        folds.append(fold)
        # Daily folds record only test membership; training_id_sha256 identifies the train set.
        roles = [("test", test_matches)] if refit == "daily" else [("train", training), ("test", test_matches)]
        for role, frame in roles:
            membership.extend({"fold": label, "role": role, "match_id": m.match_id,
                               "date": str(m.date.date())} for m in frame.itertuples())
        print(f"{label}: trained on {len(training)} matches (+{fitted['domain'].supplement_matches_} TML serve, +{fitted['domain'].history_matches_} TML results); predicted {len(test_matches)} matches / {len(test_eval)} points", flush=True)
    pred = {name: pd.concat(parts, ignore_index=True) for name, parts in combined.items()}
    manifest = {"protocol": protocol, "smoke_only": smoke, "config": asdict(config),
                "settings_provenance": "existing M1 chosen_config.json; no tuning on these holdouts",
                "history_policy": f"same strict eligible tour matches, all surfaces, {config.rating.lookback_years:g}-year lookback, date < cutoff",
                "baseline_policy": ("Elo updates batched by date in training; frozen within each fold"
                                    + ("; every model refits before each test day" if refit == "daily" else "")),
                "domain_supplement": ("none" if supplement is None else
                                      "TennisMyLife serve totals; dated at tournament start + conservative "
                                      "length, date < cutoff, MCP-covered matches dropped; "
                                      f"levels={sorted(supplement.level.unique())}"),
                "baseline_history": ("none" if results is None else
                                     "TennisMyLife match results feed every Elo rating (elo, point_share, "
                                     "logistic); same dating, cutoff and MCP-overlap rules; "
                                     f"levels={sorted(results.level.unique())}"),
                "availability_caveat": "retrospective source snapshot; historical publication time unavailable",
                "input_provenance": provenance or {}}
    return write_bundle(out_dir, candidates, target_points, target_eval, pred, folds, membership,
                        pd.concat(diagnostics, ignore_index=True), manifest)


def replay_events(features, forecasts, point_outcomes, settlements):
    """Generator for Lucy: quote -> point reveal, then a separate settlement.

    Do not pass outcome tables into quote logic. Index order is match-local;
    simultaneous-match portfolio timing cannot be inferred from these data.
    """
    if {"point_winner", "match_winner"} & set(features.columns):
        raise ValueError("Feature stream must not contain outcome labels")
    if set(forecasts.columns) != set(KEY + MODELS):
        raise ValueError("Forecast panel must contain only keys and five model probabilities")
    if not np.isfinite(forecasts[MODELS].to_numpy()).all() or not forecasts[MODELS].ge(0).all().all() or not forecasts[MODELS].le(1).all().all():
        raise ValueError("Invalid probabilities in forecast panel")
    if features.duplicated(KEY).any() or forecasts.duplicated(KEY).any():
        raise ValueError("Duplicate replay keys")
    if point_outcomes.duplicated(KEY).any() or settlements.duplicated("match_id").any():
        raise ValueError("Duplicate outcome/settlement keys")
    merged = features.merge(forecasts, on=KEY, validate="one_to_one", how="outer", indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError("Forecast and feature keys differ")
    revealed = point_outcomes.set_index(KEY).point_winner
    if set(revealed.index) != set(map(tuple, features[KEY].to_numpy())):
        raise ValueError("Point-outcome keys differ")
    if set(settlements.match_id) != set(features.match_id):
        raise ValueError("Settlement matches differ")
    if not point_outcomes.point_winner.isin([1, 2]).all() or not settlements.match_winner.isin([1, 2]).all():
        raise ValueError("Invalid outcome labels")
    labels = settlements.set_index("match_id").match_winner
    for match_id, frame in merged.drop(columns="_merge").groupby("match_id", sort=False):
        frame = frame.sort_values("pt")
        if frame.pt.tolist() != list(range(len(frame))):
            raise ValueError("Replay point indices must be contiguous and zero based")
        for row in frame.to_dict("records"):
            yield {"type": "quote", **row}
            yield {"type": "point_result", "match_id": match_id, "pt": row["pt"],
                   "point_winner": int(revealed.loc[(match_id, row["pt"])])}
        yield {"type": "settlement", "match_id": match_id, "match_winner": int(labels.loc[match_id])}
