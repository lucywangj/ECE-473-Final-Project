"""Data files for the results page: one JSON file {rows, meta} per dataset, each carrying the code
that made its numbers.

    python -I scripts/export_rg2026_page.py

Reads outputs/exp_rg2026/ (written by scripts/exp_rg2026.py, scripts/exp_rg2026_history.py and
scripts/set_close_lag.py) and writes outputs/exp_rg2026/page/*.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "exp_rg2026"
PAGE = OUT / "page"
EXP = ROOT / "src" / "tennis_kalshi" / "experiments"
SCRIPTS = ROOT / "scripts"

CONFIGS = {   # id: (label, matches it was tuned on)
    "blind": ("Untuned (main pipeline settings)", None),
    "tuned_inputs": ("Tuned at Roland Garros: speed and sharpness", "rg"),
    "tuned_all": ("Tuned at Roland Garros: all beliefs", "rg"),
    "history_inputs": ("Tuned on earlier matches: speed and sharpness", "pre"),
    "history_all": ("Tuned on earlier matches: all beliefs", "pre"),
}
SETS = {      # summary label: (id, label); summary_history.csv says which set its search was tuned on
    "Roland Garros 2026 (tuned on)": ("rg", "Roland Garros 2026, charted"),
    "Roland Garros 2026 (not tuned on)": ("rg", "Roland Garros 2026, charted"),
    "after RG, charted": ("post", "After Roland Garros, charted"),
    "Jun 2025 to RG, charted": ("pre", "Jun 2025 to Roland Garros, charted"),
    "Jun 2025 to RG, charted (tuned on)": ("pre", "Jun 2025 to Roland Garros, charted"),
    "after RG, all Kalshi matches": ("post_all", "After Roland Garros, every Kalshi match"),
    "Jun 2025 to RG, all Kalshi matches": ("pre_all", "Jun 2025 to Roland Garros, every Kalshi match"),
}
GROUP_LABEL = {"rg": "Roland Garros 2026", "post": "After Roland Garros", "pre": "Jun 2025 to Roland Garros"}


def code(*paths: Path) -> list[dict]:
    return [{"label": p.name, "value": p.read_text(encoding="utf-8"), "type": "code", "lang": "python"} for p in paths]


def clean(v):
    if isinstance(v, (np.floating, float)):
        return None if not math.isfinite(float(v)) else round(float(v), 6)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def write(name: str, rows: list[dict], meta: list[dict]) -> None:
    rows = [{k: clean(v) for k, v in r.items()} for r in rows]
    PAGE.mkdir(parents=True, exist_ok=True)
    (PAGE / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, allow_nan=False), encoding="utf-8")
    print(f"{name}: {len(rows)} rows, {(PAGE / f'{name}.json').stat().st_size / 1e3:.0f} kB")


def read_both(main: str, hist: str) -> pd.DataFrame:
    a = pd.read_csv(OUT / main)
    b = OUT / hist
    return pd.concat([a, pd.read_csv(b)], ignore_index=True) if b.exists() else a


def match_label(t: dict) -> str:
    d = pd.Timestamp(t["date"])
    return f"{t['round']} · {t['opponent'].title()} · {d.day} {d:%b %Y}"


THIS = Path(__file__).resolve()
RUNS = [SCRIPTS / "exp_rg2026.py", SCRIPTS / "exp_rg2026_history.py"]


def main() -> None:
    have_hist = (OUT / "summary_history.csv").exists()
    configs = {k: v for k, v in CONFIGS.items() if have_hist or not k.startswith("history")}

    # ---- scores: ours minus Kalshi, every setting on every set of matches ------------------------
    s = read_both("summary.csv", "summary_history.csv")
    rows = []
    for r in s.itertuples(index=False):
        sid, slab = SETS[r.matches_set]
        lab, tuned_on = configs[r.config]
        on = "yes" if tuned_on == sid else ("partly" if tuned_on and sid == f"{tuned_on}_all" else "no")
        rows.append({"key": f"{r.config}|{sid}|{r.checkpoints}", "config": r.config, "setting": lab,
                     "matches_set": sid, "matches_label": slab, "checkpoints": r.checkpoints, "tuned_on_these": on,
                     "matches": r.matches, "wins": r.wins, "brier_ours": r.brier_ours, "brier_kalshi": r.brier_kalshi,
                     "logloss_ours": r.logloss_ours, "logloss_kalshi": r.logloss_kalshi,
                     "diff": r.ours_minus_kalshi_diff, "diff_lo": r.ours_minus_kalshi_lo,
                     "diff_hi": r.ours_minus_kalshi_hi, "p_ours_better": r.ours_minus_kalshi_p_ours_better})
    write("scores", rows, code(THIS, *RUNS, EXP / "player_vs_kalshi.py") + [
        {"label": "Brier score", "value": "Per match, the mean of (forecast - result)^2 over its checkpoints "
         "(before the first point, then after every game but the last); then the mean over matches."},
        {"label": "Interval", "value": "95% interval of ours minus Kalshi from 4,000 resamples of the matches."}])

    # ---- games: every checkpoint of every charted match, Kalshi and each setting -----------------
    traj = json.loads((OUT / "trajectories.json").read_text())
    hist = {t["event"]: t for t in json.loads((OUT / "trajectories_history.json").read_text())} if have_hist else {}
    rows, points, kpath = [], [], []
    for t in traj:
        h = hist.get(t["event"], {})
        lab = match_label(t)
        for j, cp in enumerate(t["checkpoints"]):
            r = {"event": t["event"], "match": lab, "group": t["group"], "group_label": GROUP_LABEL[t["group"]],
                 "opponent": t["opponent"].title(), "round": t["round"], "date": t["date"], "won": t["y"],
                 "idx": j, "kind": cp["kind"], "set_no": cp["set_no"] if cp["kind"] == "game" else 0,
                 "game_no": cp["game_no"], "score": cp["label"], "minute": round(cp["m"], 2),
                 "p_kalshi": cp["p_kalshi"]}
            for c in configs:
                src = h if c.startswith("history") else t
                r[f"p_{c}"] = src[f"ours_{c}"][j]
            rows.append(r)
        ptab = t["points"]
        for i in range(len(ptab) + 1):
            p = ptab[i - 1] if i else None
            r = {"event": t["event"], "pt": i, "minute": p["m"] if p else 0.0, "score": p["score"] if p else "0-0 0-0",
                 "game_end": bool(p and p["game_end"]), "set_end": bool(p and p["set_end"])}
            for c in configs:
                src = h if c.startswith("history") else t
                r[f"p_{c}"] = src[f"ours_points_{c}"][i]
            points.append(r)
        kp = pd.DataFrame(t["kalshi_path"], columns=["m", "p"])
        kp = kp.groupby((kp["m"] // 0.5)).last()              # one price per half minute
        kpath += [{"event": t["event"], "minute": round(float(m), 2), "p_kalshi": round(float(p), 3)}
                  for m, p in zip(kp["m"], kp["p"])]
    align_code = code(THIS, SCRIPTS / "exp_rg2026.py", EXP / "player_vs_kalshi.py", EXP / "timeline.py")
    write("games", rows, align_code + [
        {"label": "Kalshi's price", "value": "Median price of her match market's trades 5-35 s after the game's last "
         "point (before the next point ended); with no trades, the quote mid at the next minute. Point times come "
         "from lining up the charted points with Kalshi's trades (timeline.py)."}])
    write("points", points, align_code + [
        {"label": "Minutes", "value": "From the start of the first point, as estimated by the alignment."}])
    write("kalshi_path", kpath, align_code + [
        {"label": "Price", "value": "Her match market: trade prices and quote mids, the last in each half minute."}])

    # ---- the search: every configuration tried ---------------------------------------------------
    rows = []
    for run, f in (("Roland Garros 2026", "tuning_log.csv"), ("earlier matches", "tuning_log_history.csv")):
        if not (OUT / f).exists():
            continue
        tl = pd.read_csv(OUT / f)
        best = tl["brier_ours_all"].cummin()
        for (i, r), bst in zip(tl.iterrows(), best):
            rows.append({"run": run, "i": int(r["i"]), "stage": r["stage"].split(":")[0],
                         "stage_label": r["stage"], "changed": r["changed"], "brier_ours": r["brier_ours_all"],
                         "brier_kalshi": r["brier_kalshi_all"], "best_so_far": bst,
                         "beats_kalshi": bool(r["beats_kalshi"])})
    write("tuning", rows, code(THIS, *RUNS, EXP / "nets.py"))

    # ---- settings: every knob under each setting, and what her history says ----------------------
    cfg = json.loads((OUT / "configs.json").read_text())
    if have_hist:
        cfg.update(json.loads((OUT / "configs_history.json").read_text()))
    est = pd.read_csv(OUT / "beliefs_from_data.csv", index_col=0)
    tod = pd.read_csv(OUT / "time_of_day.csv")
    from tennis_kalshi.features.build import serve_table
    surf = serve_table().groupby("canon")["surface"].agg(lambda x: x.mode().iloc[0])
    tod["surface"] = tod["canon"].map(surf)

    def wmean(x, w):
        x, w = np.asarray(x, float), np.asarray(w, float)
        m = np.average(x, weights=w)
        se = math.sqrt(np.sum(w ** 2 * (x - m) ** 2)) / w.sum()
        return m, se

    data = {k: (float(est.loc[k, "estimate"]), float(est.loc[k, "se"])) for k in est.index}
    data["srv_shift"] = wmean(tod["srv_resid"], tod["srv_n"])
    data["ret_shift"] = wmean(tod["ret_resid"], tod["ret_n"])
    both = (tod["srv_resid"] * tod["srv_n"] + tod["ret_resid"] * tod["ret_n"]) / (tod["srv_n"] + tod["ret_n"])
    n = tod["srv_n"] + tod["ret_n"]
    for k, mask in (("surface_shift", tod["surface"] == "Clay"), ("morning_shift", tod["local_hour"] < 13)):
        a, sa = wmean(both[mask], n[mask])
        b, sb = wmean(both[~mask], n[~mask])
        data[k] = (a - b, math.hypot(sa, sb))
    KNOBS = [
        ("net", "arch", "Network size", "small 2x64, medium 3x128, large 3x256, xlarge 4x512"),
        ("net", "cutoff", "Her matches used to fine-tune", "monthly: before the month; pre_event: before the "
         "tournament; pre_match: also her earlier rounds"),
        ("net", "half_life", "Half-life of her matches' weight, days", ""),
        ("net", "surface_weight", "Weight on her matches on the same surface", "times"),
        ("net", "lam_head", "Pull toward the tour-wide network", "L2 strength on the output layer"),
        ("net", "train_last_layer", "Also fine-tune the last hidden layer", ""),
        ("net", "steps", "Fine-tuning steps", "blank: chosen on her last 10 matches"),
        ("learn", "kappa", "Stretch of the serve gap between the two", "1: as the network says"),
        ("learn", "n0", "Weight of the pre-match view, in points", "higher: slower to react in the match"),
        ("learn", "rho", "Link between her form and the opponent's", "prior correlation"),
        ("learn", "forget", "Forgetting per game", "1: every point counts the same"),
        ("learn", "tour_pressure", "Scale of tour-wide pressure effects", "1: as fitted"),
        ("learn", "her_pressure", "Scale of her own pressure effects", "1: as fitted"),
        ("free", "srv_shift", "Her serve", "log-odds added"),
        ("free", "ret_shift", "Her return", "log-odds added"),
        ("free", "surface_shift", "On clay, her serve and return", "log-odds added"),
        ("free", "morning_shift", "Before 1 pm local, her serve and return", "log-odds added"),
        ("free", "lead_boost", "Momentum: per game she leads by in the set", "log-odds, up to 3 games"),
        ("free", "trail_boost", "Momentum: per game she trails by", "log-odds, up to 3 games"),
        ("free", "set_lead_boost", "Momentum: per set she leads by", "log-odds"),
        ("free", "bp_serve", "Temperament: her serve, facing break point", "log-odds"),
        ("free", "bp_return", "Temperament: her return, holding break point", "log-odds"),
    ]
    GROUPS = {"net": "Data inputs and network", "learn": "Learning speed and sharpness", "free": "Free beliefs"}
    rows = []
    for grp, k, lab, unit in KNOBS:
        r = {"knob": k, "group": GROUPS[grp], "meaning": lab, "unit": unit}
        for c in configs:
            v = cfg[c]["net" if grp == "net" else "beliefs"][k]
            r[c] = "chosen" if v is None else (("yes" if v else "no") if isinstance(v, bool) else
                                                (v if isinstance(v, str) else round(float(v), 4)))
        r["data_estimate"], r["data_se"] = data.get(k, (None, None))
        rows.append(r)
    write("settings", rows, code(THIS, *RUNS, EXP / "beliefs_data.py") + [
        {"label": "What her history says", "value": "Momentum and break points: her charted points before Roland "
         "Garros against the model, minus the same fit on replays with no momentum. Serve, return, clay and "
         "mornings: her points in Kalshi matches from 18 Jun 2025 to Roland Garros against the fine-tuned network's "
         "prediction, weighted by points."}])

    # ---- what "Earlier: all beliefs" rests on: the same setting, one belief changed --------------
    ab_path = OUT / "ablate_history_all.csv"
    if have_hist and ab_path.exists():
        import ast
        ab = pd.read_csv(ab_path)
        base = cfg["history_all"]["beliefs"]
        cp = pd.read_csv(OUT / "checkpoints.csv")
        lost = cp[(cp["group"] == "rg") & (cp["y"] == 0)]
        loss_opp = lost["opponent"].iloc[0]
        p_kal_loss = float(lost[lost["kind"] == "pre"]["p_kalshi"].iloc[0])
        assert abs(data["surface_shift"][0] - 0.144) < 5e-4, data["surface_shift"]  # the value the rescoring used
        VAR = [("as tuned", "as_tuned", "None (as tuned)", {}),
               ("clay 0", "clay_0", "Clay at 0", {"surface_shift": 0.0}),
               ("clay +0.144 (her record)", "clay_record", "Clay at her wider record", {"surface_shift": 0.144}),
               ("serve 0", "serve_0", "Her serve at 0", {"srv_shift": 0.0}),
               ("clay 0, serve 0", "clay_serve_0", "Clay and her serve at 0", {"surface_shift": 0.0, "srv_shift": 0.0}),
               ("momentum 0", "momentum_0", "Momentum at 0 (game and set leads)", {"lead_boost": 0.0, "set_lead_boost": 0.0})]
        rows = []
        for name, vid, label, change in VAR:
            g = ab[ab["variant"] == name].set_index("group")
            b = {**base, **change}
            rows.append({"variant": vid, "label": label, "clay": b["surface_shift"], "serve": b["srv_shift"],
                         "game_lead": b["lead_boost"], "set_lead": b["set_lead_boost"],
                         "brier_rg": g.loc["rg", "brier_ours"], "kalshi_rg": g.loc["rg", "brier_kalshi"],
                         "diff_rg": g.loc["rg", "diff"], "lo_rg": g.loc["rg", "lo"], "hi_rg": g.loc["rg", "hi"],
                         "p_loss": ast.literal_eval(g.loc["rg", "prematch"])[loss_opp], "loss_opponent": loss_opp.title(),
                         "brier_post": g.loc["post", "brier_ours"], "kalshi_post": g.loc["post", "brier_kalshi"],
                         "diff_post": g.loc["post", "diff"], "lo_post": g.loc["post", "lo"], "hi_post": g.loc["post", "hi"],
                         "record_matches": len(tod)})
        k = rows[0]
        rows.append({"variant": "kalshi", "label": "Kalshi", "clay": None, "serve": None, "game_lead": None,
                     "set_lead": None, "brier_rg": k["kalshi_rg"], "kalshi_rg": k["kalshi_rg"], "diff_rg": None,
                     "lo_rg": None, "hi_rg": None, "p_loss": p_kal_loss, "loss_opponent": loss_opp.title(),
                     "brier_post": k["kalshi_post"], "kalshi_post": k["kalshi_post"], "diff_post": None,
                     "lo_post": None, "hi_post": None, "record_matches": len(tod)})
        write("ablation", rows, code(THIS, SCRIPTS / "ablate_history_all.py") + [
            {"label": "What it is", "value": "Tuned on earlier matches: all beliefs (configs_history.json), rescored at "
             "Roland Garros 2026 and on the charted matches after it with one belief changed and nothing else."},
            {"label": "Her wider record", "value": "Clay at her wider record uses the data estimate in the settings "
             "table: her points on clay minus her points elsewhere, against the network, in her Kalshi matches from "
             "18 Jun 2025 to Roland Garros."},
            {"label": "p_loss", "value": "Our chance of her winning before the first point of the one Roland Garros "
             "match she lost; for Kalshi, its price then."}])

    rows = [{"event": r.event, "date": str(r.date)[:10], "tournament": r.canon.title(), "surface": r.surface,
             "local_hour": r.local_hour, "session": r.session, "serve_resid": r.srv_resid, "serve_points": r.srv_n,
             "return_resid": r.ret_resid, "return_points": r.ret_n} for r in tod.itertuples(index=False)]
    write("time_of_day", rows, code(THIS, SCRIPTS / "exp_rg2026.py", EXP / "beliefs_data.py",
                                    EXP / "player_vs_kalshi.py", EXP.parent / "analysis" / "venues.py") + [
        {"label": "Residual", "value": "Log-odds of her points won minus the network's prediction for that match."},
        {"label": "Local start", "value": "Kalshi's scheduled start, in the venue's time zone with daylight saving "
         "(analysis/venues.py). Before 8 Dec 2026 most of these hours were left in UTC by mistake; see the notes."}])

    # ---- how late Kalshi's set markets close ----------------------------------------------------
    lag = pd.read_csv(OUT / "set_close_lag.csv")
    rows = [{"event": r.event, "opponent": r.opponent.title(), "date": str(r.date)[:10], "set": r.set,
             "last_set": bool(r.last_set), "won": r.y, "lag_min": r.lag_s / 60, "lag_min_no_anchor": r.lag_s_no_anchor / 60,
             "next_set_games_seen": r.next_set_games_before_cp, "next_set_points_seen": r.next_set_points_before_cp,
             "p_kalshi_set_end": r.p_kalshi_at_set_end, "p_kalshi_checkpoint": r.p_kalshi_at_cp}
            for r in lag.itertuples(index=False)]
    write("set_lag", rows, code(THIS, SCRIPTS / "set_close_lag.py", EXP / "timeline.py") + [
        {"label": "Checkpoint", "value": "The main pipeline's set-break checkpoint: the first minute candle 30-90 s "
         "after the set's market closed (forecasts/kalshi.py)."}])


if __name__ == "__main__":
    main()
