"""When did each point happen? Line a charted match up with Kalshi's price path.

The Match Charting Project gives every point of a match but no clock times.
Kalshi gives prices by the second (trades) and by the minute (quotes), and its
set and match markets close some minutes after play ends (in the Kostyuk match
at Roland Garros 2026, about 7 minutes after set 1 and 8 after the last point),
so those closing times cannot place the games.

Instead we find the point times that make the price path agree best with the
score: every point moves a fair price by a predictable amount (most at break
points and set ends), and the market's price moves when the point is played.

* A neutral reference path: P(target wins) after every point from a plain
  Markov chain whose two serve rates reproduce Kalshi's own pre-match price,
  updated with the points played (no pressure effects, none of our beliefs).
  It is used only to place points in time, never as a forecast.
* A semi-Markov alignment (dynamic programming over 10-second bins): state i
  is "i points played"; each state lasts a plausible time (about 40 s between
  points, longer at changeovers and set breaks). Two costs: every bin's price
  against the reference value of the state it falls in (Huber loss), and at
  every state boundary the price jump against the reference's jump. The best
  path gives the end time of every point.
* The market updates on the score more slowly than the reference does (after
  Swiatek lost set 1 to Kostyuk the market said 42%, an i.i.d. chain 29%), and
  a level gap would drag the alignment. So the reference updates slowly
  (prior worth 300 points), and after each pass its level is shifted toward
  the market's (a smoothed log-odds offset) and the alignment re-run; jumps
  are unaffected by the shift.
* Soft anchors for one-sided matches, where the price hardly moves: each set's
  last point comes some minutes before that set's market closes (the match
  market for the last set). In the matches whose prices do place the points,
  the lag is 4-11 minutes; the anchor prefers about 6 (sd 3) and allows 0.5-20.

Kalshi's forecast at a game end is then the median trade price 5-35 s after the
game's last point (before the next point ends), falling back to the quote
midpoint at the next minute boundary.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.kalshi_parse import load_bundle
from ..data.mcp import load_mcp_matches, match_format
from ..config import INTERIM, KALSHI_DIR
from ..forecasts.kalshi import kalshi_prob
from ..tennis.inmatch import InMatchForecaster
from ..tennis.markov import MarkovSolver
from ..tennis.scoring import A, B, MatchFormat, Score, advance

BIN_S = 10
EVENTS = KALSHI_DIR / "events"

# state durations in 10-s bins: (shortest, longest, typical)
DUR = {"point": (2, 18, 4), "game": (3, 24, 6), "changeover": (7, 36, 13), "set": (8, 120, 20)}


@dataclass
class ChartedMatch:
    event: str
    mcp_id: str
    target: str
    opponent: str
    y: int                          # 1 if the target won
    fmt: MatchFormat
    canon: str
    date: pd.Timestamp
    points: pd.DataFrame            # one row per point, target = A
    bundle: dict
    p_pre_kalshi: float = np.nan


def find_mcp_id(date: pd.Timestamp, key1: str, key2: str, points: pd.DataFrame) -> str | None:
    """The charted match between these players within two days of ``date``."""
    d = points.drop_duplicates("match_id")
    pair = {key1, key2}
    hit = d[[{a, b} == pair for a, b in zip(d["p1_key"], d["p2_key"])]]
    hit = hit[(hit["date"] - date.normalize()).abs() <= pd.Timedelta(days=2)]
    return hit["match_id"].iloc[0] if len(hit) else None


def point_sequence(g: pd.DataFrame, target: str, fmt: MatchFormat) -> pd.DataFrame:
    """Charted points re-oriented so the target is A, with the score after each point and
    running serve-point counts. The score is replayed with our own scoring code."""
    g = g.sort_values("pt")
    flip = g["p1_key"].iloc[0] != target
    o = (lambda x: 1 - x) if flip else (lambda x: x)
    first_server = o(int(g["game_server"].iloc[0]))
    s = Score(server=first_server)
    rows = []
    won = {A: 0, B: 0}
    n = {A: 0, B: 0}
    for r in g.itertuples(index=False):
        rec_sets = (r.sets_b, r.sets_a) if flip else (r.sets_a, r.sets_b)
        rec_games = (r.games_b, r.games_a) if flip else (r.games_a, r.games_b)
        if s.sets != rec_sets or s.games != rec_games:
            raise ValueError(f"replay drifted at point {r.pt}: {s} vs chart {rec_sets} {rec_games}")
        srv, win = o(int(r.server)), o(int(r.winner))
        before = s
        s = advance(s, win, fmt)
        n[srv] += 1
        won[srv] += int(win == srv)
        game_end = s.games != before.games or s.sets != before.sets
        rows.append({"pt": len(rows) + 1, "server": srv, "winner": win, "kind": r.kind,
                     "sets_t": before.sets[A], "sets_o": before.sets[B], "games_t": before.games[A],
                     "games_o": before.games[B], "game_end": game_end, "set_end": s.sets != before.sets,
                     "match_end": s.is_over(fmt), "after": s, "before": before,
                     "t_srv_won": won[A], "t_srv_n": n[A], "o_srv_won": won[B], "o_srv_n": n[B]})
        if s.is_over(fmt):
            break
    return pd.DataFrame(rows)


def load_charted(event: str, target: str, points: pd.DataFrame | None = None) -> ChartedMatch | None:
    points = points if points is not None else pd.read_parquet(INTERIM / "mcp_points.parquet")
    b = load_bundle(EVENTS / f"{event}.json")
    m = b["match"]
    opp = m["key_b"] if m["key_a"] == target else m["key_a"]
    mid = find_mcp_id(m["sched_start"], target, opp, points)
    if mid is None:
        return None
    meta = load_mcp_matches().set_index("match_id").loc[mid]
    if isinstance(meta, pd.DataFrame):
        meta = meta.iloc[0]
    fmt = match_format(meta["final_tb"], int(meta["best_of"]))
    g = points[points["match_id"] == mid]
    seq = point_sequence(g, target, fmt)
    t_won = int(seq["after"].iloc[-1].winner(fmt) == A) if seq["match_end"].iloc[-1] else None
    y_k = m["result_a"] if m["key_a"] == target else 1 - m["result_a"]
    if t_won is None or t_won != int(y_k):
        return None                                  # unfinished chart, or it disagrees with the result
    from ..features.tournaments import canonical
    return ChartedMatch(event, mid, target, opp, t_won, fmt, canonical(m["tournament"]), m["sched_start"], seq, b)


# ---- the market's price path -----------------------------------------------------------------
def target_price_path(cm: ChartedMatch, t_lo: float, t_hi: float) -> pd.DataFrame:
    """P(target wins) observations in 10-s bins: trades on the target's own market (weight up to 1),
    and the two markets' quote midpoint at each minute end (weight 0.5)."""
    b, m = cm.bundle, cm.bundle["match"]
    t_is_a = m["key_a"] == cm.target
    focus_is_t = (b["focus"] == (m["ticker_a"] if t_is_a else m["ticker_b"]))
    nb = int((t_hi - t_lo) // BIN_S) + 1
    s = np.zeros(nb)
    w = np.zeros(nb)
    tr = b["trades"]
    if len(tr):
        tr = tr[(tr["ts"] >= t_lo) & (tr["ts"] < t_hi)]
        price = tr["price"] if focus_is_t else 1 - tr["price"]
        k = ((tr["ts"] - t_lo) // BIN_S).astype(int).to_numpy()
        df = pd.DataFrame({"k": k, "p": price.to_numpy()}).groupby("k")["p"].agg(["median", "size"])
        s[df.index] = df["median"].to_numpy()
        w[df.index] = np.minimum(df["size"].to_numpy(), 3) / 3
    ca, cb = b["candles"].get(m["ticker_a"]), b["candles"].get(m["ticker_b"])
    if ca is not None and len(ca):
        for ts in ca["ts"][(ca["ts"] > t_lo) & (ca["ts"] < t_hi)]:
            kp = kalshi_prob(ca, cb, ts)
            if np.isnan(kp["p"]):
                continue
            p = kp["p"] if t_is_a else 1 - kp["p"]
            k = int((ts - 1 - t_lo) // BIN_S)
            if w[k] == 0:
                s[k], w[k] = p, 0.5
            else:                                   # both: weighted mean
                s[k], w[k] = (s[k] * w[k] + p * 0.5) / (w[k] + 0.5), min(1.0, w[k] + 0.5)
    return pd.DataFrame({"t": t_lo + BIN_S * np.arange(nb), "p": np.clip(s, 0.01, 0.99), "w": w})


def kalshi_pre(cm: ChartedMatch, t_first: float) -> float:
    """Kalshi's P(target wins) five minutes before the first point."""
    m = cm.bundle["match"]
    kp = kalshi_prob(cm.bundle["candles"][m["ticker_a"]], cm.bundle["candles"].get(m["ticker_b"]), t_first - 300)
    return kp["p"] if m["key_a"] == cm.target else 1 - kp["p"]


# ---- the neutral reference -----------------------------------------------------------------
def serve_rates_for(p_win: float, fmt: MatchFormat, first_server: int, mean: float = 0.56) -> tuple[float, float]:
    """Serve rates (target, opponent) with this average whose Markov win probability is p_win."""
    lo, hi = -2.5, 2.5
    lm = np.log(mean / (1 - mean))
    f = lambda d: float(MarkovSolver(1 / (1 + np.exp(-(lm + d))), 1 / (1 + np.exp(-(lm - d))), fmt)
                        .win_prob(Score(server=first_server)))
    p_win = float(np.clip(p_win, 0.005, 0.995))
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < p_win else (lo, mid)
    d = (lo + hi) / 2
    return 1 / (1 + np.exp(-(lm + d))), 1 / (1 + np.exp(-(lm - d)))


def reference_path(cm: ChartedMatch, p_pre: float, n0: float = 300.0) -> np.ndarray:
    """P(target wins) before any point and after each point, from the neutral model."""
    pts = cm.points
    first = pts["before"].iloc[0].server
    pt, po = serve_rates_for(p_pre, cm.fmt, first)
    f = InMatchForecaster(pt, po, n0A=n0, fmt=cm.fmt, pressure=None, prior="logitnormal", rho=0.0)
    out = [p_pre]
    for r in pts.itertuples(index=False):
        out.append(f.win_prob(r.after, r.t_srv_won, r.t_srv_n, r.o_srv_won, r.o_srv_n))
    return np.clip(np.array(out), 0.01, 0.99)


# ---- alignment ---------------------------------------------------------------------------
def _gap_kind(pts: pd.DataFrame) -> list[str]:
    """What separates point i's end from point i+1's end (i = 1..N-1)."""
    kinds = []
    for r in pts.itertuples(index=False):
        if r.set_end:
            kinds.append("set")
        elif r.game_end:
            g = r.after.games[A] + r.after.games[B]
            kinds.append("changeover" if g % 2 == 1 and g >= 3 else "game")
        else:
            kinds.append("point")
    return kinds


def _jumps(obs: pd.DataFrame, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Observed price change across each bin boundary s: weighted mean of bins [s, s+k) minus [s-k, s),
    and a weight (0 where either side has no observation)."""
    p, w = obs["p"].to_numpy(), obs["w"].to_numpy()
    T = len(p)
    pw = np.r_[0.0, np.cumsum(p * w)]
    ww = np.r_[0.0, np.cumsum(w)]
    s = np.arange(T + 1)
    lo, hi = np.clip(s - k, 0, T), np.clip(s + k, 0, T)
    wb, wa = ww[s] - ww[lo], ww[hi] - ww[s]
    mb = np.divide(pw[s] - pw[lo], wb, out=np.zeros(T + 1), where=wb > 0)
    ma = np.divide(pw[hi] - pw[s], wa, out=np.zeros(T + 1), where=wa > 0)
    return ma - mb, np.minimum(np.minimum(wb, wa), 1.0)


def _huber(a, c):
    a = np.abs(a)
    return np.where(a <= c, 0.5 * a ** 2, c * (a - 0.5 * c))


LAG_MED_S, LAG_SD_S, LAG_LO_S, LAG_HI_S = 360.0, 180.0, 30.0, 1200.0


def _anchor_cost(obs: pd.DataFrame, close_ts: float | None) -> np.ndarray:
    """Penalty for a set ending at each bin boundary, given when its market closed."""
    T = len(obs)
    if close_ts is None or not np.isfinite(close_ts):
        return np.zeros(T + 1)
    t = obs["t"].iloc[0] + BIN_S * np.arange(T + 1)
    lag = close_ts - t
    c = 0.5 * ((lag - LAG_MED_S) / LAG_SD_S) ** 2
    c[(lag < LAG_LO_S) | (lag > LAG_HI_S)] = np.inf
    return c


def align(ref: np.ndarray, obs: pd.DataFrame, kinds: list[str], anchors: dict | None = None,
          sigma: float = 0.03, huber: float = 2.0, sigma_jump: float = 0.015, beta: float = 1.0,
          sd_log: float = 0.6) -> np.ndarray:
    """Start bin of every state 0..N (state i = i points played): the end bin of point i is starts[i].
    ``anchors`` maps a point number (a set's last point) to the close time of that set's market."""
    p, w = obs["p"].to_numpy(), obs["w"].to_numpy()
    T, N = len(p), len(ref) - 1
    anchors = anchors or {}
    cost = w[:, None] * _huber((p[:, None] - ref[None, :]) / sigma, huber)
    cum = np.vstack([np.zeros((1, N + 1)), np.cumsum(cost, axis=0)])
    dj, wj = _jumps(obs)
    D = np.full((N + 1, T + 1), np.inf)
    arg = np.zeros((N + 1, T + 1), dtype=np.int32)
    D[0, 1:] = cum[1:, 0]
    for i in range(1, N + 1):
        # the jump when state i begins (point i ends) at boundary s
        J = wj * _huber((dj - (ref[i] - ref[i - 1])) / sigma_jump, huber)
        if i in anchors:
            J = J + _anchor_cost(obs, anchors[i])
        if i == N:                                       # the last state runs to the end of the window
            tail = (cum[T, N] - cum[:T + 1, N]) + J
            tot = D[N - 1] + tail
            e = int(np.argmin(tot))
            if not np.isfinite(tot[e]):
                raise ValueError("no feasible alignment")
            break
        lo, hi, med = DUR[kinds[i - 1]]                 # gap after point i
        best = np.full(T + 1, np.inf)
        bd = np.zeros(T + 1, dtype=np.int32)
        for d in range(lo, min(hi, T) + 1):
            pen = beta * np.log(d / med) ** 2 / (2 * sd_log ** 2)
            cand = D[i - 1, :T + 1 - d] + J[:T + 1 - d] + (cum[d:, i] - cum[:T + 1 - d, i]) + pen
            view = best[d:]
            better = cand < view
            view[better] = cand[better]
            bd[d:][better] = d
        D[i], arg[i] = best, bd
    starts = np.zeros(N + 1, dtype=int)
    starts[N] = e
    for i in range(N - 1, 0, -1):
        d = arg[i, e]
        starts[i] = e - d
        e -= d
    return starts


def _level_shift(ref: np.ndarray, obs: pd.DataFrame, starts: np.ndarray, bw: float = 6.0) -> np.ndarray:
    """The reference moved toward the market's level: the log-odds gap between the market's mean price
    in each state and the reference, smoothed over neighbouring states (Gaussian, bw states)."""
    p, w = obs["p"].to_numpy(), obs["w"].to_numpy()
    N = len(ref) - 1
    ends = np.r_[starts[1:], len(p)]
    lg = lambda x: np.log(x / (1 - x))
    gap, wt = np.zeros(N + 1), np.zeros(N + 1)
    for i in range(N + 1):
        a, b = starts[i], max(ends[i], starts[i] + 1)
        ww = w[a:b]
        if ww.sum() > 0:
            gap[i] = np.average(lg(p[a:b]), weights=ww) - lg(ref[i])
            wt[i] = min(ww.sum(), 3.0)
    k = np.arange(N + 1)
    K = np.exp(-0.5 * ((k[:, None] - k[None, :]) / bw) ** 2) * wt[None, :]
    sm = (K @ gap) / np.maximum(K.sum(1), 1e-9)
    return np.clip(1 / (1 + np.exp(-(lg(ref) + sm))), 0.01, 0.99)


@dataclass
class Aligned:
    cm: ChartedMatch
    t_point_end: np.ndarray         # clock time each point ended (unix s), points 1..N
    obs: pd.DataFrame               # the price observations used
    ref: np.ndarray
    p_pre: float
    t_pre: float


def align_match(cm: ChartedMatch, window_before_s: float = 3600, window_after_s: float = 600) -> Aligned:
    m = cm.bundle["match"]
    sched = m["sched_start"].timestamp()
    close = m["market_close"].timestamp() if pd.notna(m["market_close"]) else m["end"].timestamp()
    t_lo = sched - window_before_s
    t_hi = close + window_after_s
    # a first guess of the start for the pre-match price: the in-play start the main pipeline detects
    from ..forecasts.kalshi import inplay_start
    st = inplay_start(cm.bundle["candles"][m["ticker_a"]], sched)
    p0 = kalshi_pre(cm, st if st is not None else sched)
    obs = target_price_path(cm, t_lo, t_hi)
    kinds = _gap_kind(cm.points)
    anchors = {}
    set_ends = list(cm.points.index[cm.points["set_end"]])
    for k, i in enumerate(set_ends, start=1):
        last = k == len(set_ends)
        c = m["market_close"] if last else m.get(f"set{k}_close")
        if c is not None and pd.notna(c):
            anchors[i + 1] = c.timestamp()             # point numbers are 1-based
    for _ in range(2):                              # re-centre the pre-match price on the aligned start
        ref0 = reference_path(cm, p0)
        ref = ref0
        starts = align(ref, obs, kinds, anchors)
        for _ in range(3):                          # follow the market's level, keep the reference's jumps
            ref = _level_shift(ref0, obs, starts)
            starts = align(ref, obs, kinds, anchors)
        t_end = t_lo + BIN_S * starts[1:] + BIN_S / 2
        t_first = t_end[0] - 40
        p_new = kalshi_pre(cm, t_first)
        if abs(p_new - p0) < 0.005:
            break
        p0 = p_new
    return Aligned(cm, t_end, obs, ref, p0, t_first - 300)


def kalshi_at_game_ends(al: Aligned) -> pd.DataFrame:
    """Kalshi's P(target wins) just after every game that does not end the match."""
    cm, b = al.cm, al.cm.bundle
    m = b["match"]
    t_is_a = m["key_a"] == cm.target
    focus_is_t = (b["focus"] == (m["ticker_a"] if t_is_a else m["ticker_b"]))
    tr = b["trades"]
    rows = []
    pts = cm.points.reset_index(drop=True)
    for i, r in pts.iterrows():
        if not r["game_end"] or r["match_end"]:
            continue
        t = al.t_point_end[i]
        t_next = al.t_point_end[i + 1] if i + 1 < len(pts) else t + 60
        lo, hi = t + 5, min(t + 35, t_next - 5)
        w = tr[(tr["ts"] >= lo) & (tr["ts"] <= hi)] if len(tr) else tr
        if len(w):
            p = float(w["price"].median())
            p = p if focus_is_t else 1 - p
            src = "trades"
        else:
            kp = kalshi_prob(b["candles"][m["ticker_a"]], b["candles"].get(m["ticker_b"]), np.ceil(lo / 60) * 60)
            p = kp["p"] if t_is_a else 1 - kp["p"]
            src = "quotes"
        rows.append({"pt": int(r["pt"]), "t": t, "p_kalshi": float(np.clip(p, 0.005, 0.995)), "src": src})
    return pd.DataFrame(rows)
