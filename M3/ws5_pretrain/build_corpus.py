"""Build the ws5 token corpus (step 1 of M3/ws5_pretrain/PLAN.md).

Two sources, rendered into one vocabulary, as SWE-PreTrain renders all its sources into one chat format:

* ``mcp``: each Match Charting Project match as a sequence of points. Per point:
  [set/game score if changed] server, point score (server first), ``pw:A|B`` (TARGET), then the
  shot notation of the 1st and 2nd serve, one token per character (AUX).
* ``tml``: each TennisMyLife match as the last ``N_HIST`` matches of player A, the last ``N_HIST`` of
  player B, the target match header, ``w:A|B`` (TARGET), then the set scores (AUX).

Every token carries a role: CTX (read, not scored), TARGET (scored), AUX (optional auxiliary loss).
Targets come *before* anything that reveals them: MCP shot strings end in an outcome code
(``*`` ace, ``#`` forced error, ``@`` unforced error) and set scores determine the match winner.

Splits by date: train < 2023-12-25, val = 2024, holdout >= 2025-01-01 (the Kalshi window), with the
last week of 2023 dropped as a guard. Player tokens exist only for players with at least
``MIN_PLAYER_MATCHES`` training-split matches; all others are ``P:unk``. Every match is rendered in
both player orders (``orient`` 0/1).

Final retrain before scoring Kalshi (train on everything before the first Kalshi match, one-week guard):
    python M3/ws5_pretrain/build_corpus.py --out M3/cache/ws5_corpus_final \\
        --train-end 2025-05-25 --val-start 2025-06-01 --val-end 2025-06-01
(an empty val window; everything from 2025-06-01 on is holdout.)

Output (``M3/cache/ws5_corpus/<source>/<split>/``): ``tokens.bin`` (uint16), ``roles.bin`` (uint8),
``offsets.npy`` (int64 [N, 2]), ``meta.csv.gz``; plus ``vocab.json`` and ``stats.json`` at the top.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M3"))
sys.path.insert(0, str(ROOT / "M1"))
from kalshi_bench.features import load_tml  # noqa: E402
from paris_forecast.tml import name_key  # noqa: E402

MCP_DIR = ROOT / "data/tennis_MatchChartingProject"
FEATURES = ROOT / "M3/cache/features_tuned.pkl"
OUT = ROOT / "M3/cache/ws5_corpus"

TRAIN_END = pd.Timestamp("2023-12-25")
VAL_START = pd.Timestamp("2024-01-01")
VAL_END = pd.Timestamp("2025-01-01")
CTX, TARGET, AUX = 0, 1, 2
N_HIST = 10
MIN_PLAYER_MATCHES = 20
MAX_SHOT_CHARS = 60
STD_PTS = {"0", "15", "30", "40", "AD"}


def set_splits(train_end, val_start, val_end):
    """Override the split dates (used for the final retrain before scoring Kalshi)."""
    global TRAIN_END, VAL_START, VAL_END
    TRAIN_END, VAL_START, VAL_END = pd.Timestamp(train_end), pd.Timestamp(val_start), pd.Timestamp(val_end)


def split_of(date) -> str | None:
    if pd.isna(date):
        return None
    if date < TRAIN_END:
        return "train"
    if VAL_START <= date < VAL_END:
        return "val"
    if date >= VAL_END:
        return "holdout"
    return None  # guard week


def rank_bin(r) -> str:
    if r is None or pd.isna(r) or r <= 0:
        return "rk:unk"
    for edge in (5, 10, 20, 50, 100, 200, 500):
        if r <= edge:
            return f"rk:{edge}"
    return "rk:500+"


def days_bin(d: int) -> str:
    for edge in (3, 7, 14, 30, 90, 365):
        if d <= edge:
            return f"d:{edge}"
    return "d:365+"


class Vocab:
    def __init__(self, players: set[str]):
        self.itos: list[str] = []
        self.stoi: dict[str, int] = {}
        self.players = players
        for t in ("<pad>", "<bos>", "<eos>", "P:unk"):
            self.id(t)

    def id(self, tok: str) -> int:
        i = self.stoi.get(tok)
        if i is None:
            i = self.stoi[tok] = len(self.itos)
            self.itos.append(tok)
        return i

    def player(self, name: str) -> str:
        k = name_key(name)
        return f"P:{k}" if k in self.players else "P:unk"


class Writer:
    """Accumulates sequences for one (source, split)."""

    def __init__(self):
        self.toks, self.roles, self.offsets, self.meta = [], [], [], []
        self.n = 0

    def add(self, seq: list[tuple[int, int]], meta: dict):
        t, r = zip(*seq)
        self.toks.append(np.asarray(t, np.uint16))
        self.roles.append(np.asarray(r, np.uint8))
        self.offsets.append((self.n, self.n + len(t)))
        self.n += len(t)
        self.meta.append(meta)

    def save(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        np.concatenate(self.toks).tofile(d / "tokens.bin")
        np.concatenate(self.roles).tofile(d / "roles.bin")
        np.save(d / "offsets.npy", np.asarray(self.offsets, np.int64))
        pd.DataFrame(self.meta).to_csv(d / "meta.csv.gz", index=False)
        roles = np.concatenate(self.roles)
        return {"sequences": len(self.meta), "tokens": int(self.n),
                "target_tokens": int((roles == TARGET).sum()), "aux_tokens": int((roles == AUX).sum())}


# ---------------------------------------------------------------- TML

def parse_sets(score: str) -> list[tuple[int, int]]:
    """Set scores from the winner's perspective, e.g. '6-4 7-6(5)' -> [(6, 4), (7, 6)]."""
    out = []
    for s in score.split():
        m = re.match(r"^(\d+)-(\d+)", s)
        if m:
            out.append((int(m.group(1)), int(m.group(2))))
    return out


def load_tml_table() -> pd.DataFrame:
    f = pd.read_pickle(FEATURES)
    raw = load_tml()
    raw["match_key"] = (raw.tourney_id.astype(str) + "|" + raw.match_num.astype(str) + "|" + raw.src)
    raw = raw.drop_duplicates("match_key").set_index("match_key")
    f = f.join(raw[["score", "retired", "winner_name"]], on="match_key")
    missing = f.score.isna().mean()
    if missing > 0.001:
        raise ValueError(f"{missing:.2%} of feature rows have no raw TML score")
    assert f.date.is_monotonic_increasing, "feature table must be in processing (chronological) order"
    return f.reset_index(drop=True)


def render_tml(f: pd.DataFrame, V: Vocab, writers):
    hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=N_HIST))
    for r in f.itertuples(index=False):
        sp = split_of(r.date)
        sets_w = parse_sets(r.score)  # winner perspective
        p1_won = r.y == 1
        if sp is not None:
            for orient in (0, 1):
                A, B = (r.p1, r.p2) if orient == 0 else (r.p2, r.p1)
                rkA, rkB = (r.rank_1, r.rank_2) if orient == 0 else (r.rank_2, r.rank_1)
                a_won = p1_won if orient == 0 else not p1_won
                seq = [("<bos>", CTX), ("<tml>", CTX)]
                for tag, P in (("A:", A), ("B:", B)):
                    seq.append((tag, CTX))
                    for h in hist[P]:
                        assert h["date"] <= r.date, "history must precede the target match"
                        seq += [(t, CTX) for t in (
                            "h", days_bin((r.date - h["date"]).days), f"s:{h['surface']}", f"l:{h['level']}",
                            h["opp"], h["opp_rk"], "hw" if h["won"] else "hl", h["sc"])]
                        if h["ret"]:
                            seq.append(("ret", CTX))
                seq += [(t, CTX) for t in (
                    "M:", f"s:{r.surface}", f"l:{r.level}", f"r:{r.round}", f"bo:{int(r.best_of)}",
                    f"in:{int(bool(r.indoor))}", "PA", V.player(A), rank_bin(rkA),
                    "PB", V.player(B), rank_bin(rkB), "W?")]
                seq.append(("w:A" if a_won else "w:B", TARGET))
                for w, l in sets_w:
                    seq.append((f"set:{w}-{l}" if a_won else f"set:{l}-{w}", AUX))
                seq.append(("<eos>", CTX))
                writers[sp].add([(V.id(t), role) for t, role in seq],
                                {"key": r.match_key, "date": r.date.date(), "orient": orient,
                                 "A": A, "B": B, "y_A": int(a_won)})
        # update histories only after rendering: the target never sees itself
        n_w = sum(w > l for w, l in sets_w)
        n_l = len(sets_w) - n_w
        winner, loser = (r.p1, r.p2) if p1_won else (r.p2, r.p1)
        rk_w, rk_l = (r.rank_1, r.rank_2) if p1_won else (r.rank_2, r.rank_1)
        for P, opp, opp_rk, won, sc in ((winner, loser, rk_l, True, f"sc:{n_w}-{n_l}"),
                                        (loser, winner, rk_w, False, f"sc:{n_l}-{n_w}")):
            hist[P].append({"date": r.date, "surface": r.surface, "level": r.level, "opp": V.player(opp),
                            "opp_rk": rank_bin(opp_rk), "won": won, "sc": sc,
                            "ret": bool(r.retired) and not won})


# ---------------------------------------------------------------- MCP

def load_mcp() -> tuple[pd.DataFrame, pd.DataFrame]:
    m = pd.read_csv(MCP_DIR / "charting-m-matches.csv")
    m["date"] = pd.to_datetime(m.Date.astype(str), format="%Y%m%d", errors="coerce")
    cols = ["match_id", "Pt", "Set1", "Set2", "Gm1", "Gm2", "Pts", "Svr", "1st", "2nd", "PtWinner"]
    pts = pd.concat([pd.read_csv(MCP_DIR / f"charting-m-points-{s}.csv", usecols=cols, low_memory=False)
                     for s in ("to-2009", "2010s", "2020s")], ignore_index=True)
    pts = pts[pts.PtWinner.isin([1, 2]) & pts.Svr.isin([1, 2])]
    pts = pts.dropna(subset=["Set1", "Set2", "Gm1", "Gm2"])
    pts[["Set1", "Set2", "Gm1", "Gm2", "Svr", "PtWinner"]] = pts[
        ["Set1", "Set2", "Gm1", "Gm2", "Svr", "PtWinner"]].astype(int)
    pts = pts.sort_values(["match_id", "Pt"], kind="stable")
    return m, pts


def tml_index(f: pd.DataFrame):
    idx = defaultdict(list)
    for i, (a, b, d) in enumerate(zip(f.p1, f.p2, f.date)):
        idx[frozenset((name_key(a), name_key(b)))].append((d, i))
    return idx


def pts_token(pts: str) -> str:
    a, _, b = str(pts).partition("-")
    if a in STD_PTS and b in STD_PTS:
        return f"pt:{a}-{b}"
    try:
        x, y = int(a), int(b)
    except ValueError:
        return "pt:unk"
    if max(x, y) <= 6:
        return f"tb:{x}-{y}"
    return f"tb:{'+' if x > y else '=' if x == y else '-'}"


def render_mcp(m: pd.DataFrame, pts: pd.DataFrame, f: pd.DataFrame, V: Vocab, writers, stats):
    idx = tml_index(f)
    joined = 0
    by_match = {k: g for k, g in pts.groupby("match_id", sort=False)}
    for r in m.itertuples(index=False):
        g = by_match.get(r.match_id)
        sp = split_of(r.date)
        if g is None or len(g) < 20 or sp is None:
            continue
        # pre-match rank / level from the matching TML row (nearest date within 21 days)
        rk = {1: None, 2: None}
        level, tml_key, p1_is_tml_p1 = "unk", None, None
        cand = [(abs((d - r.date).days), i) for d, i in idx.get(frozenset((name_key(r[1]), name_key(r[2]))), [])]
        cand = [c for c in cand if c[0] <= 21]
        if cand:
            row = f.iloc[min(cand)[1]]
            same = name_key(row.p1) == name_key(r[1])
            rk = {1: row.rank_1 if same else row.rank_2, 2: row.rank_2 if same else row.rank_1}
            level, tml_key, p1_is_tml_p1 = row.level, row.match_key, same
            joined += 1
        p = {1: r[1], 2: r[2]}
        hand = {1: r[3], 2: r[4]}
        last = g.PtWinner.iloc[-1]
        for orient in (0, 1):
            A = 1 if orient == 0 else 2
            rel = lambda k: "A" if k == A else "B"  # noqa: E731
            B = 3 - A
            seq = [("<bos>", CTX), ("<mcp>", CTX), (f"s:{r.Surface}", CTX), (f"l:{level}", CTX),
                   (f"r:{r.Round}", CTX), (f"bo:{r[12]}", CTX),
                   ("PA", CTX), (V.player(p[A]), CTX), (f"h:{hand[A]}", CTX), (rank_bin(rk[A]), CTX),
                   ("PB", CTX), (V.player(p[B]), CTX), (f"h:{hand[B]}", CTX), (rank_bin(rk[B]), CTX), ("PTS", CTX)]
            prev = None
            for q in g.itertuples(index=False):
                sA, sB = (q.Set1, q.Set2) if A == 1 else (q.Set2, q.Set1)
                gA, gB = (q.Gm1, q.Gm2) if A == 1 else (q.Gm2, q.Gm1)
                if (sA, sB, gA, gB) != prev:
                    seq += [(f"ss:{sA}-{sB}", CTX), (f"gs:{min(gA, 7)}-{min(gB, 7)}", CTX)]
                    prev = (sA, sB, gA, gB)
                seq += [(f"sv:{rel(q.Svr)}", CTX), (pts_token(q.Pts), CTX)]
                seq.append((f"pw:{rel(q.PtWinner)}", TARGET))  # before the shots, which reveal it
                for tag, s in (("1st", q[8]), ("2nd", q[9])):
                    if isinstance(s, str) and s:
                        seq.append((tag, CTX))
                        seq += [(f"c:{ch}", AUX) for ch in s[:MAX_SHOT_CHARS]]
            seq.append(("<eos>", CTX))
            writers[sp].add([(V.id(t), role) for t, role in seq],
                            {"key": r.match_id, "date": r.date.date(), "orient": orient, "A": p[A], "B": p[B],
                             "y_A_lastpoint": int(last == A), "n_points": len(g), "best_of": r[12],
                             "tml_key": tml_key, "A_is_tml_p1": None if tml_key is None else (A == 1) == p1_is_tml_p1})
    stats["mcp_tml_joined"] = joined


# ---------------------------------------------------------------- main

def eligible_players(f: pd.DataFrame, m: pd.DataFrame) -> set[str]:
    c = Counter()
    tr = f[f.date < TRAIN_END]
    c.update(map(name_key, tr.p1))
    c.update(map(name_key, tr.p2))
    mt = m[m.date < TRAIN_END]
    c.update(map(name_key, mt["Player 1"]))
    c.update(map(name_key, mt["Player 2"]))
    return {k for k, n in c.items() if n >= MIN_PLAYER_MATCHES}


def main():
    global N_HIST
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--train-end", default=str(TRAIN_END.date()))
    ap.add_argument("--val-start", default=str(VAL_START.date()))
    ap.add_argument("--val-end", default=str(VAL_END.date()))
    ap.add_argument("--n-hist", type=int, default=N_HIST, help="past matches per player in TML sequences")
    args = ap.parse_args()
    set_splits(args.train_end, args.val_start, args.val_end)
    N_HIST = args.n_hist  # read by render_tml's deque factory at render time

    f = load_tml_table()
    m, pts = load_mcp()
    V = Vocab(eligible_players(f, m))
    stats = {"players_with_token": len(V.players), "n_hist": N_HIST,
             "splits": {"train_end": str(TRAIN_END.date()), "val": [str(VAL_START.date()), str(VAL_END.date())]}}

    out = {}
    for src, fn in (("tml", lambda w: render_tml(f, V, w)),
                    ("mcp", lambda w: render_mcp(m, pts, f, V, w, stats))):
        writers = {s: Writer() for s in ("train", "val", "holdout")}
        fn(writers)
        out[src] = writers

    # decontamination: no key in more than one split, train strictly before the guard
    for src, ws in out.items():
        keys = {s: {mm["key"] for mm in w.meta} for s, w in ws.items()}
        assert not (keys["train"] & keys["val"]) and not (keys["train"] & keys["holdout"]), src
        assert all(pd.Timestamp(mm["date"]) < TRAIN_END for mm in ws["train"].meta), src
        stats[src] = {s: w.save(args.out / src / s) for s, w in ws.items()}

    stats["vocab_size"] = len(V.itos)
    assert len(V.itos) < 2 ** 16
    (args.out / "vocab.json").write_text(json.dumps(V.itos))
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
