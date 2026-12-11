"""Swiatek's own fine-tuned model against Kalshi's price, game by game, on one tournament.

Two forecasts of "Swiatek wins the match", and nothing else (no blend, no Elo):

* ours: a serve network (pretrained on the tour, fine-tuned on her) gives each
  player's serve-point rate before the match; our beliefs adjust those rates
  and say how she plays the score (pressure, momentum, temperament); a Markov
  chain turns rates into a win probability, and after every game Bayes' rule
  revises the rates with the points played so far (charted, so exact).
* Kalshi: the market's price just after the same game (see experiments/timeline.py
  for how the charted points are placed on Kalshi's clock).

Both are scored at the same moments: before the match and after every game
that does not end it. A match's score is the mean over its moments, and a
tournament's the mean over its matches, so a long match does not count more.

Everything we may tune is in two dataclasses: ``NetSpec`` (which network and
how it is fine-tuned: the data inputs and architecture) and ``Beliefs`` (what we
believe about her beyond the data, as numbers).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd

from ..config import INTERIM, TRAIN_END
from ..data.results import results_stream
from ..data.sackmann import ROUND_ORDER
from ..forecasts.kalshi import checkpoints as kalshi_checkpoints, kalshi_prob
from ..models.pressure import PressureModel, features_from_ctx, FEATURES as PFEATURES
from ..tennis.inmatch import InMatchForecaster
from ..tennis.markov import PointContext
from ..tennis.scoring import A, B, Score
from .nets import fine_tune_x, load_arch
from .timeline import EVENTS, align_match, kalshi_at_game_ends, load_charted

TARGET = "iga swiatek"            # ATP port: set per player with set_target()


def set_target(key: str) -> None:
    """ATP port: every function here reads the module-level TARGET at call time."""
    global TARGET
    TARGET = key
BP = PFEATURES.index("break_point")
RANK = {r: i for i, r in enumerate(ROUND_ORDER)}


def link_pair(rec: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """The match's two serve rows: by Kalshi event id (from May 2026), else the same pair within 8 days
    (Sackmann's rows, whose dates are estimated from the round)."""
    k = "K" + rec["event_ticker"]
    pair = rows[rows["match_id"] == k]
    if len(pair) == 2:
        return pair
    pr = rows[(rows["server_key"].isin([rec["key_a"], rec["key_b"]]))
              & (rows["returner_key"].isin([rec["key_a"], rec["key_b"]]))]
    if pr.empty:
        return pr
    gap = (pr["date"] - rec["sched_start"]).abs()
    best = pr.loc[gap.idxmin(), "match_id"]
    if gap.min() > pd.Timedelta(days=8):
        return pr.iloc[0:0]
    return pr[pr["match_id"] == best]


@dataclass(frozen=True)
class NetSpec:
    arch: str = "small"               # small | medium | large | xlarge (experiments/nets.py)
    cutoff: str = "monthly"           # monthly (main pipeline) | pre_event | pre_match
    half_life: float = 365.0          # days; her older matches count less
    lam_head: float = 1e-2            # L2-SP strengths (pull toward the pretrained weights)
    lam_emb: float = 1e-3
    lam_ctx: float = 1e-3
    surface_weight: float = 1.0       # her rows on the event's surface count this many times
    train_last_layer: bool = False
    steps: int | None = None          # fixed step count (None: chosen on her last 10 matches)

    def key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


@dataclass(frozen=True)
class Beliefs:
    # ---- before the match: log-odds shifts to the serve-point rates ----
    kappa: float = 1.15               # stretch of the predicted serve-rate gap (main pipeline: 1.15)
    srv_shift: float = 0.0            # her serve points
    ret_shift: float = 0.0            # her return points (lowers the opponent's serve rate)
    surface_shift: float = 0.0        # extra on both, on the event's surface (clay at Roland Garros)
    morning_shift: float = 0.0        # extra on both when the match starts before 13:00 local time
    # ---- during the match: how fast we learn from the points ----
    n0: float = 70.85                 # prior worth of the pre-match rates, in points (main pipeline: 70.85)
    rho: float = 0.0                  # correlation of the two players' match-day deviations
    forget: float = 1.0               # a point g games ago counts forget**g (1: all points equal)
    # ---- how she plays the score: pressure, momentum, temperament (log-odds per point, hers) ----
    tour_pressure: float = 1.0        # scale on the tour-wide pressure effects
    her_pressure: float = 1.0         # scale on her own fitted pressure deviations
    lead_boost: float = 0.0           # per game she leads by in the set (capped at 3): front-running
    trail_boost: float = 0.0          # per game she trails by (capped at 3): >0 fights back, <0 wilts
    set_lead_boost: float = 0.0       # per set she leads by (after winning set 1: +1; after losing it: -1)
    bp_serve: float = 0.0             # on her serve, facing a break point
    bp_return: float = 0.0            # on her return, holding a break point

    def key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def pressure_fn(pm: PressureModel | None, b: Beliefs, target_side: int = A):
    """The Markov chain's point shift (server's log-odds) from the pressure model and our beliefs."""
    beta = pm.beta.to_numpy() if pm is not None else None
    delta = pm.delta.to_numpy() if pm is not None else None
    gamma = pm.gamma.to_numpy() if pm is not None else None

    def fn(ctx: PointContext) -> float:
        s = 0.0
        she_serves = ctx.server == target_side
        if pm is not None:
            x = features_from_ctx(ctx)
            s += b.tour_pressure * (float(x @ beta) - pm.center_all)
            if she_serves:
                s += b.her_pressure * (float(x @ delta) - pm.center_srv)
            else:
                s += b.her_pressure * (float(x @ gamma) - pm.center_ret)
        lead = ctx.server_games_diff if she_serves else -ctx.server_games_diff
        sets_lead = ctx.server_sets_diff if she_serves else -ctx.server_sets_diff
        hers = (b.lead_boost * min(max(lead, 0), 3) + b.trail_boost * min(max(-lead, 0), 3)
                + b.set_lead_boost * sets_lead)
        if ctx.kind == "break_point":
            hers += b.bp_serve if she_serves else b.bp_return
        return s + (hers if she_serves else -hers)
    return fn


# ---- the cases ---------------------------------------------------------------------------
@dataclass
class Case:
    event: str
    opponent: str
    round: str
    canon: str
    surface: str
    date: pd.Timestamp
    y: int
    fmt: object
    local_hour: float
    pair: pd.DataFrame               # her serve row and the opponent's (features known before the match)
    points: pd.DataFrame             # charted points, target = A, with game index
    cps: pd.DataFrame                # checkpoints: pre + game ends, with Kalshi's price
    aligned: object = None


def _local_hour(event: str, t_first: float, rs: pd.DataFrame, canon: str | None = None,
                tournament: str = "") -> float:
    """Clock hour at the venue when the match started: its IANA time zone (daylight saving included)
    where the venue table has it, else the tournament's fixed UTC offset. (This used to look the offset
    up by the Kalshi match id alone, which only Kalshi-sourced results carry, so most matches before
    May 2026 were left in UTC.)"""
    from zoneinfo import ZoneInfo
    from ..analysis.venues import venue_for
    from ..features.tournaments import utc_offset_for
    ts = pd.Timestamp(t_first, unit="s", tz="UTC")
    tournament = tournament if isinstance(tournament, str) else ""
    v = venue_for(canon, tournament) if canon else None
    if v is not None:
        t = ts.tz_convert(ZoneInfo(v[2]))
        return t.hour + t.minute / 60
    off = utc_offset_for(canon) if canon else None
    if off is None:
        r = rs[rs["match_id"] == "K" + event]
        off = float(r["utc_offset"].iloc[0]) if len(r) and pd.notna(r["utc_offset"].iloc[0]) else 0.0
    return (ts.hour + ts.minute / 60 + off) % 24


def build_case(event: str, rows: pd.DataFrame, points: pd.DataFrame, rs: pd.DataFrame) -> Case | None:
    try:
        cm = load_charted(event, TARGET, points)
    except ValueError:
        return None
    if cm is None:
        return None
    al = align_match(cm)
    k = kalshi_at_game_ends(al)
    pts = cm.points.copy().reset_index(drop=True)
    pts["game_idx"] = pts["game_end"].shift(1, fill_value=False).cumsum()      # games finished before the point
    cps = [{"kind": "pre", "pt": 0, "t": al.t_pre, "p_kalshi": al.p_pre, "set_no": 1, "game_no": 0,
            "label": "pre-match", "sets": (0, 0), "games": (0, 0)}]
    games_done = 0
    for _, r in k.iterrows():
        row = pts[pts["pt"] == r["pt"]].iloc[0]
        a = row["after"]
        games_done = int(row["game_idx"]) + 1
        cps.append({"kind": "game", "pt": int(r["pt"]), "t": r["t"], "p_kalshi": r["p_kalshi"],
                    "set_no": a.sets[A] + a.sets[B] + 1, "game_no": games_done,
                    "label": f"{a.sets[A]}-{a.sets[B]} sets, {a.games[A]}-{a.games[B]}",
                    "sets": a.sets, "games": a.games, "src": r["src"]})
    m = cm.bundle["match"]
    pair = link_pair(m, rows)
    if len(pair) != 2:
        return None
    t_first = al.t_point_end[0] - 40
    return Case(event, cm.opponent, m["round"], cm.canon, pair["surface"].iloc[0], cm.date, cm.y, cm.fmt,
                _local_hour(event, t_first, rs, cm.canon, m.get("tournament") or ""), pair, pts, pd.DataFrame(cps), al)


# ---- our forecasts ---------------------------------------------------------------------------
class Ours:
    """Our model with a given NetSpec; caches the fine-tuned networks and pre-match serve logits."""

    def __init__(self, spec: NetSpec, rows: pd.DataFrame, pm: PressureModel | None):
        self.spec, self.rows, self.pm = spec, rows, pm
        self.prep = load_arch(spec.arch)
        self._nets: dict = {}
        self._z: dict = {}

    @property
    def her_rows(self) -> pd.DataFrame:
        if not hasattr(self, "_her"):
            r = self.rows
            self._her = r[((r["server_key"] == TARGET) | (r["returner_key"] == TARGET)) & r["svpt"].notna()]
        return self._her

    def training_rows(self, case) -> tuple[tuple, pd.DataFrame, pd.Timestamp]:
        """Her rows the fine-tune may use for this match, a cache key, and the date ages count from.

        monthly:   before the first of the match's month (the main pipeline's walk-forward);
        pre_event: before the tournament starts;
        pre_match: before the tournament, plus her earlier rounds of this tournament (by round, since
                   Sackmann's dates are only estimates)."""
        d, h = case.date, self.her_rows
        mid = case.pair["match_id"].iloc[0]
        if self.spec.cutoff == "monthly":
            c = max(d.normalize().replace(day=1), TRAIN_END)
            return ("monthly", c), h[h["date"] < c], c
        ev = h[(h["canon"] == case.canon) & ((h["date"] - d).abs() <= pd.Timedelta(days=16))]
        start = min(ev["date"].min(), d).normalize() if len(ev) else d.normalize()
        before = h[h["date"] < start]
        if self.spec.cutoff == "pre_event":
            return ("pre_event", case.canon, start), before, start
        my_round = RANK.get(case.pair["round_code"].iloc[0], 99)
        earlier = ev[(ev["round_code"].map(RANK).fillna(99) < my_round) & (ev["match_id"] != mid)]
        return ("pre_match", mid), pd.concat([before, earlier]), d

    def net(self, case):
        key, mine, ref = self.training_rows(case)
        key = key + ((case.surface,) if self.spec.surface_weight != 1.0 else ())
        if key not in self._nets:
            sw = {case.surface: self.spec.surface_weight} if self.spec.surface_weight != 1.0 else None
            net, info = fine_tune_x(self.prep, self.rows, TARGET, ref, half_life_days=self.spec.half_life,
                                    lam_head=self.spec.lam_head, lam_emb=self.spec.lam_emb,
                                    lam_ctx=self.spec.lam_ctx, surface_weight=sw,
                                    train_last_layer=self.spec.train_last_layer, steps=self.spec.steps, mine=mine)
            self._nets[key] = (net, info)
        return self._nets[key][0]

    def serve_logits(self, case) -> tuple[float, float]:
        """(her serve log-odds, the opponent's) before beliefs; kappa is applied later."""
        if case.event not in self._z:
            p = case.pair
            her, opp = p[p["server_key"] == TARGET], p[p["server_key"] != TARGET]
            df = pd.concat([her.iloc[:1], opp.iloc[:1]])
            z = self.prep.predict_logit(df, self.net(case))
            self._z[case.event] = (float(z[0]), float(z[1]))
        return self._z[case.event]

    def forecast(self, case: Case, b: Beliefs) -> np.ndarray:
        zh, zo = self.serve_logits(case)
        zbar = (zh + zo) / 2
        zh, zo = zbar + b.kappa * (zh - zbar), zbar + b.kappa * (zo - zbar)
        lvl_h = b.srv_shift + (b.surface_shift if case.surface == "Clay" else 0.0) + \
            (b.morning_shift if case.local_hour < 13 else 0.0)
        lvl_o = b.ret_shift + (b.surface_shift if case.surface == "Clay" else 0.0) + \
            (b.morning_shift if case.local_hour < 13 else 0.0)
        zh, zo = zh + lvl_h, zo - lvl_o
        muh, muo = 1 / (1 + np.exp(-zh)), 1 / (1 + np.exp(-zo))
        f = InMatchForecaster(muh, muo, n0A=b.n0, fmt=case.fmt, pressure=pressure_fn(self.pm, b),
                              k=41, prior="logitnormal", rho=b.rho)
        out = []
        pts = case.points
        srv = pts["server"].to_numpy()
        won = (pts["winner"].to_numpy() == srv).astype(float)
        gidx = pts["game_idx"].to_numpy()
        for c in case.cps.itertuples(index=False):
            if c.kind == "pre":
                out.append(0.5 * (f.win_prob(Score(server=A)) + f.win_prob(Score(server=B))))
                continue
            i = int(c.pt)                                   # points 1..i have been played
            g_now = gidx[i - 1]                             # index of the game just finished
            w = b.forget ** (g_now - gidx[:i]) if b.forget != 1.0 else np.ones(i)
            sh, so = srv[:i] == A, srv[:i] == B
            score = pts["after"].iloc[i - 1]
            out.append(f.win_prob(score, float((w * won[:i])[sh].sum()), float(w[sh].sum()),
                                  float((w * won[:i])[so].sum()), float(w[so].sum())))
        return np.clip(np.array(out), 1e-4, 1 - 1e-4)

    def forecast_points(self, case: Case, b: Beliefs) -> np.ndarray:
        """P(she wins) before the first point and after every point (for the charts)."""
        zh, zo = self.serve_logits(case)
        zbar = (zh + zo) / 2
        zh, zo = zbar + b.kappa * (zh - zbar), zbar + b.kappa * (zo - zbar)
        lvl_h = b.srv_shift + (b.surface_shift if case.surface == "Clay" else 0.0) +             (b.morning_shift if case.local_hour < 13 else 0.0)
        lvl_o = b.ret_shift + (b.surface_shift if case.surface == "Clay" else 0.0) +             (b.morning_shift if case.local_hour < 13 else 0.0)
        zh, zo = zh + lvl_h, zo - lvl_o
        f = InMatchForecaster(1 / (1 + np.exp(-zh)), 1 / (1 + np.exp(-zo)), n0A=b.n0, fmt=case.fmt,
                              pressure=pressure_fn(self.pm, b), k=41, prior="logitnormal", rho=b.rho)
        pts = case.points
        srv = pts["server"].to_numpy()
        won = (pts["winner"].to_numpy() == srv).astype(float)
        gidx = pts["game_idx"].to_numpy()
        out = [0.5 * (f.win_prob(Score(server=A)) + f.win_prob(Score(server=B)))]
        for i in range(1, len(pts) + 1):
            w = b.forget ** (gidx[i - 1] - gidx[:i]) if b.forget != 1.0 else np.ones(i)
            sh, so = srv[:i] == A, srv[:i] == B
            out.append(f.win_prob(pts["after"].iloc[i - 1], float((w * won[:i])[sh].sum()), float(w[sh].sum()),
                                  float((w * won[:i])[so].sum()), float(w[so].sum())))
        return np.clip(np.array(out), 1e-4, 1 - 1e-4)


# ---- scoring ---------------------------------------------------------------------------------
def score_cases(cases: list[Case], preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """Long table: one row per (match, checkpoint) with our forecast and Kalshi's."""
    rows = []
    for c in cases:
        p = preds[c.event]
        for j, cp in enumerate(c.cps.itertuples(index=False)):
            rows.append({"event": c.event, "opponent": c.opponent, "round": c.round, "y": c.y, "kind": cp.kind,
                         "game_no": cp.game_no, "set_no": cp.set_no, "label": cp.label, "t": cp.t,
                         "p_ours": float(p[j]), "p_kalshi": float(cp.p_kalshi)})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    """Brier and log loss, ours and Kalshi's: per match (mean over its checkpoints), then over matches."""
    d = df.copy()
    for s in ("ours", "kalshi"):
        p = d[f"p_{s}"].clip(1e-4, 1 - 1e-4)
        d[f"b_{s}"] = (p - d["y"]) ** 2
        d[f"l_{s}"] = -(d["y"] * np.log(p) + (1 - d["y"]) * np.log(1 - p))
    out = {}
    for lab, sub in (("all", d), ("pre", d[d["kind"] == "pre"]), ("inplay", d[d["kind"] == "game"])):
        if sub.empty:
            continue
        g = sub.groupby("event")[["b_ours", "b_kalshi", "l_ours", "l_kalshi"]].mean()
        out.update({f"brier_ours_{lab}": g["b_ours"].mean(), f"brier_kalshi_{lab}": g["b_kalshi"].mean(),
                    f"logloss_ours_{lab}": g["l_ours"].mean(), f"logloss_kalshi_{lab}": g["l_kalshi"].mean()})
    per = d.groupby(["event", "opponent"])[["b_ours", "b_kalshi"]].mean()
    for (ev, opp), r in per.iterrows():
        out[f"brier_ours_{opp.split()[-1]}"] = r["b_ours"]
        out[f"brier_kalshi_{opp.split()[-1]}"] = r["b_kalshi"]
    return out


def run_config(ours: Ours, b: Beliefs, cases: list[Case]) -> tuple[pd.DataFrame, dict]:
    preds = {c.event: ours.forecast(c, b) for c in cases}
    df = score_cases(cases, preds)
    return df, summarize(df)


# ---- pre-match only, for matches without charted points ----------------------------------------
def prematch_kalshi(event: str) -> tuple[float, int] | None:
    """Kalshi's pre-match P(Swiatek wins) as the main pipeline takes it, and the result."""
    from ..data.kalshi_parse import load_bundle
    b = load_bundle(EVENTS / f"{event}.json")
    m = b["match"]
    if np.isnan(m["result_a"]) or m["round"] == "Q":
        return None
    ca, cb = b["candles"].get(m["ticker_a"]), b["candles"].get(m["ticker_b"])
    if ca is None or ca.empty:
        return None
    cps = kalshi_checkpoints(m, ca)
    if not cps:
        return None
    kp = kalshi_prob(ca, cb, cps[0]["t"])
    if np.isnan(kp["p"]):
        return None
    t_is_a = m["key_a"] == TARGET
    return (kp["p"] if t_is_a else 1 - kp["p"]), int(m["result_a"] == 1) if t_is_a else int(m["result_a"] == 0)


@dataclass
class PreCase:
    """A match scored before it starts only (no charted points)."""
    event: str
    opponent: str
    canon: str
    surface: str
    date: pd.Timestamp
    y: int
    fmt: object
    local_hour: float
    pair: pd.DataFrame
    p_kalshi: float
    cps: pd.DataFrame = field(default_factory=lambda: pd.DataFrame([{"kind": "pre", "pt": 0}]))
    points: pd.DataFrame = field(default_factory=pd.DataFrame)


def build_precase(event: str, rows: pd.DataFrame, rs: pd.DataFrame) -> PreCase | None:
    from ..data.kalshi_parse import load_bundle
    from ..forecasts.model import fmt_for_canon
    got = prematch_kalshi(event)
    if got is None:
        return None
    m = load_bundle(EVENTS / f"{event}.json")["match"]
    pair = link_pair(m, rows)
    if len(pair) != 2:
        return None
    opp = m["key_b"] if m["key_a"] == TARGET else m["key_a"]
    canon = pair["canon"].iloc[0]
    fmt = fmt_for_canon(canon, int(pair["best_of"].iloc[0]))         # ATP port: best of five at Slams
    return PreCase(event, opp, canon, pair["surface"].iloc[0], m["sched_start"], got[1], fmt,
                   _local_hour(event, m["sched_start"].timestamp(), rs, canon, m.get("tournament") or ""), pair, got[0])


def prematch_forecast(ours: Ours, c, b: Beliefs) -> float:
    """Our pre-match P(Swiatek wins) for a Case or PreCase."""
    zh, zo = ours.serve_logits(c)
    zbar = (zh + zo) / 2
    zh, zo = zbar + b.kappa * (zh - zbar), zbar + b.kappa * (zo - zbar)
    lvl_h = b.srv_shift + (b.surface_shift if c.surface == "Clay" else 0.0) + (b.morning_shift if c.local_hour < 13 else 0.0)
    lvl_o = b.ret_shift + (b.surface_shift if c.surface == "Clay" else 0.0) + (b.morning_shift if c.local_hour < 13 else 0.0)
    zh, zo = zh + lvl_h, zo - lvl_o
    f = InMatchForecaster(1 / (1 + np.exp(-zh)), 1 / (1 + np.exp(-zo)), n0A=b.n0, fmt=c.fmt,
                          pressure=pressure_fn(ours.pm, b), k=41, prior="logitnormal", rho=b.rho)
    return 0.5 * (f.win_prob(Score(server=A)) + f.win_prob(Score(server=B)))


def target_events(after: pd.Timestamp | None = None, before: pd.Timestamp | None = None) -> list[str]:
    """The target's Kalshi match events (by scheduled start) between the two dates (ATP port: any target)."""
    from ..config import KALSHI_MATCH_SERIES
    from ..data.kalshi_parse import load_bundle
    out = []
    for p in sorted(EVENTS.glob(f"{KALSHI_MATCH_SERIES}-*.json")):
        m = load_bundle(p)["match"]
        if TARGET not in (m["key_a"], m["key_b"]) or pd.isna(m["sched_start"]):
            continue
        if (after is None or m["sched_start"] >= after) and (before is None or m["sched_start"] < before):
            out.append((m["sched_start"], p.stem))
    return [e for _, e in sorted(out)]


swiatek_events = target_events
