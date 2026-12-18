"""One pass through the results stream, recording each player's state *before* every match.

Ratings
* Elo, overall and by surface (K = 250 / (n + 5)^0.4), and their 50/50 blend.
* Serve and return skill on the log-odds scale, tracked with a Kalman filter:
  logit P(i wins a point serving to j) = mu_surface + s_i + ds_i,surface - r_j - dr_j,surface.
  Skills drift a little every day (process noise), and each match's serve
  points pull them by an amount that depends on how uncertain they were.

Context recorded at the same time (all known before the match)
* fatigue: days since the last match, matches in the last 14 days, games in the last 7
* the head-to-head so far
* last year's result at this event and whether the player is defending the title
* whether she won the title at her previous event ("letdown" check)
* time zones crossed since her previous event
* court pace: the event's ace rate in earlier years, against its surface's
"""
from __future__ import annotations

import json
import math
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from ..config import INTERIM

SURFACES = ("Hard", "Clay", "Grass")
MU0 = {"Hard": math.log(0.565 / 0.435), "Clay": math.log(0.545 / 0.455), "Grass": math.log(0.585 / 0.415)}
P_SKILL0, P_DEV0 = 0.04, 0.01         # prior variances (log-odds^2) for a new player's skill / surface deviation
Q_SKILL, Q_DEV = 2e-5, 1e-5           # drift per day
TAU2 = 0.03                           # match-to-match variance beyond binomial noise
PACE_N0 = 3000                        # serve points of prior weight in an event's ace rate
FINAL_ROUNDS = {"F"}


def elo_k(n: int) -> float:
    return 250.0 / (n + 5) ** 0.4


def expected(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))


class _Player:
    __slots__ = ("elo", "n", "elo_s", "n_s", "s", "Ps", "r", "Pr", "ds", "Pds", "dr", "Pdr", "last_date",
                 "recent", "cur_event", "cur_won_final", "prev_title", "prev_offset", "cur_offset")

    def __init__(self):
        self.elo, self.n = 1500.0, 0
        self.elo_s = {s: 1500.0 for s in SURFACES}
        self.n_s = {s: 0 for s in SURFACES}
        self.s, self.Ps, self.r, self.Pr = 0.0, P_SKILL0, 0.0, P_SKILL0
        self.ds = {s: 0.0 for s in SURFACES}
        self.Pds = {s: P_DEV0 for s in SURFACES}
        self.dr = {s: 0.0 for s in SURFACES}
        self.Pdr = {s: P_DEV0 for s in SURFACES}
        self.last_date = None
        self.recent: deque = deque()       # (date, games played)
        self.cur_event = None
        self.cur_won_final = False
        self.prev_title = False
        self.prev_offset = None
        self.cur_offset = None

    def drift(self, date):
        if self.last_date is None:
            return
        days = max(0.0, (date - self.last_date).total_seconds() / 86400)
        self.Ps = min(P_SKILL0, self.Ps + Q_SKILL * days)
        self.Pr = min(P_SKILL0, self.Pr + Q_SKILL * days)
        for s in SURFACES:
            self.Pds[s] = min(P_DEV0, self.Pds[s] + Q_DEV * days)
            self.Pdr[s] = min(P_DEV0, self.Pdr[s] + Q_DEV * days)


def _serve_update(srv: _Player, ret: _Player, surf: str, mu: float, won: float, n: float):
    """Kalman step for one player's serve points against one returner."""
    pred = mu + srv.s + srv.ds[surf] - ret.r - ret.dr[surf]
    p = 1 / (1 + math.exp(-pred))
    y = math.log((won + 0.5) / (n - won + 0.5))
    R = 1.0 / (n * p * (1 - p)) + TAU2
    S = srv.Ps + srv.Pds[surf] + ret.Pr + ret.Pdr[surf] + R
    e = y - pred
    srv.s += srv.Ps / S * e
    srv.ds[surf] += srv.Pds[surf] / S * e
    ret.r -= ret.Pr / S * e
    ret.dr[surf] -= ret.Pdr[surf] / S * e
    srv.Ps -= srv.Ps ** 2 / S
    srv.Pds[surf] -= srv.Pds[surf] ** 2 / S
    ret.Pr -= ret.Pr ** 2 / S
    ret.Pdr[surf] -= ret.Pdr[surf] ** 2 / S
    return y


def compute_states(stream: pd.DataFrame) -> pd.DataFrame:
    """Pre-match state of both players for every match; columns prefixed w_ (winner) and l_ (loser)."""
    players: dict[str, _Player] = defaultdict(_Player)
    mu = dict(MU0)
    surf_ace = {s: [0.0, 0.0] for s in SURFACES}              # aces, svpt (running, by surface)
    event_ace: dict[str, dict[int, list]] = defaultdict(dict)   # canon -> year -> [aces, svpt]
    h2h: dict[tuple, int] = defaultdict(int)                     # (a, b) -> wins of a over b
    history: dict[tuple, dict[int, tuple]] = defaultdict(dict)   # (player, canon) -> year -> (best round idx, title)
    out = []
    for m in stream.itertuples(index=False):
        date = m.date
        surf = m.surface if m.surface in SURFACES else "Hard"
        yr = int(m.year)
        pw, pl = players[m.winner_key], players[m.loser_key]
        # ---- court pace from earlier editions of this event --------------------------------
        sa, sn = surf_ace[surf]
        base_rate = (sa + 50) / (sn + 1000)
        prev = [(y, v) for y, v in event_ace[m.canon].items() if y < yr]
        wa = sum(v[0] * 0.7 ** (yr - y) for y, v in prev)
        wn = sum(v[1] * 0.7 ** (yr - y) for y, v in prev)
        rate = (wa + PACE_N0 * base_rate) / (wn + PACE_N0)
        pace = math.log(rate / (1 - rate)) - math.log(base_rate / (1 - base_rate))
        row = {"match_id": m.match_id, "pace": pace, "mu": mu[surf]}
        for tag, me, opp, me_key, opp_key in (("w", pw, pl, m.winner_key, m.loser_key),
                                              ("l", pl, pw, m.loser_key, m.winner_key)):
            me.drift(date)
            while me.recent and (date - me.recent[0][0]).days > 14:
                me.recent.popleft()
            last14 = len(me.recent)
            games7 = sum(g for d, g in me.recent if (date - d).days <= 7)
            ev = (m.canon, yr)
            new_event = me.cur_event != ev
            prev_title = me.cur_won_final if new_event else me.prev_title
            prev_offset = me.cur_offset if new_event else me.prev_offset
            last_year = history[(me_key, m.canon)].get(yr - 1)
            row.update({
                f"{tag}_elo": me.elo, f"{tag}_elo_surf": me.elo_s[surf], f"{tag}_n": me.n, f"{tag}_n_surf": me.n_s[surf],
                f"{tag}_s": me.s + me.ds[surf], f"{tag}_r": me.r + me.dr[surf],
                f"{tag}_Ps": me.Ps + me.Pds[surf], f"{tag}_Pr": me.Pr + me.Pdr[surf],
                f"{tag}_days_since": (date - me.last_date).total_seconds() / 86400 if me.last_date is not None else np.nan,
                f"{tag}_n_last14": last14, f"{tag}_games_last7": games7,
                f"{tag}_h2h_w": h2h[(me_key, opp_key)], f"{tag}_h2h_l": h2h[(opp_key, me_key)],
                f"{tag}_defending": bool(last_year and last_year[1]),
                f"{tag}_last_year_round": last_year[0] if last_year else -1,
                f"{tag}_prev_title": bool(prev_title),
                f"{tag}_tz_shift": (abs(m.utc_offset - prev_offset) if (prev_offset is not None and
                                    not pd.isna(m.utc_offset)) else np.nan),
            })
            if new_event:
                me.prev_title, me.prev_offset = me.cur_won_final, me.cur_offset
                me.cur_event, me.cur_won_final = ev, False
                me.cur_offset = None if pd.isna(m.utc_offset) else float(m.utc_offset)
        # serve predictions from the ratings (log-odds), before the match
        row["w_serve_pred"] = mu[surf] + row["w_s"] - row["l_r"]
        row["l_serve_pred"] = mu[surf] + row["l_s"] - row["w_r"]
        e_all = expected(pw.elo, pl.elo)
        e_surf = expected(pw.elo_s[surf], pl.elo_s[surf])
        row["p_elo_winner"] = 0.5 * e_all + 0.5 * e_surf
        out.append(row)

        # ---- updates ------------------------------------------------------------------
        kw, kl = elo_k(pw.n), elo_k(pl.n)
        pw.elo += kw * (1 - e_all)
        pl.elo -= kl * (1 - e_all)
        kws, kls = elo_k(pw.n_s[surf]), elo_k(pl.n_s[surf])
        pw.elo_s[surf] += kws * (1 - e_surf)
        pl.elo_s[surf] -= kls * (1 - e_surf)
        pw.n += 1
        pl.n += 1
        pw.n_s[surf] += 1
        pl.n_s[surf] += 1
        ws, ls = m.w_svpt, m.l_svpt
        if ws == ws and ls == ls and ws > 10 and ls > 10 and 0 <= m.w_sv_won <= ws and 0 <= m.l_sv_won <= ls:
            y1 = _serve_update(pw, pl, surf, mu[surf], m.w_sv_won, ws)
            y2 = _serve_update(pl, pw, surf, mu[surf], m.l_sv_won, ls)
            mu[surf] += 0.002 * ((y1 + y2) / 2 - mu[surf])
            if m.w_ace == m.w_ace and m.l_ace == m.l_ace:
                aces = m.w_ace + m.l_ace
                surf_ace[surf][0] += aces
                surf_ace[surf][1] += ws + ls
                d = event_ace[m.canon].setdefault(yr, [0.0, 0.0])
                d[0] += aces
                d[1] += ws + ls
        games = m.games_w + m.games_l
        for me, key, opp_key, won in ((pw, m.winner_key, m.loser_key, True), (pl, m.loser_key, m.winner_key, False)):
            me.last_date = date
            me.recent.append((date, games))
            if won and m.round in FINAL_ROUNDS:
                me.cur_won_final = True
            h = history[(key, m.canon)]
            best, title = h.get(yr, (-1, False))
            h[yr] = (max(best, m.round_idx), title or (won and m.round in FINAL_ROUNDS))
        h2h[(m.winner_key, m.loser_key)] += 1
    return pd.DataFrame(out)


def match_states(stream: pd.DataFrame | None = None, rebuild: bool = False) -> pd.DataFrame:
    out = INTERIM / "match_states.parquet"
    if out.exists() and not rebuild:
        return pd.read_parquet(out)
    from ..data.results import results_stream
    stream = results_stream() if stream is None else stream
    st = compute_states(stream)
    st.to_parquet(out, index=False)
    return st
