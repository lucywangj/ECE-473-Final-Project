"""Fixed trainer + judge for ws5 (step 2 of PLAN.md), modelled on SWE-PreTrain's judge.

Everything that defines the comparison is fixed here: data splits, step budget, metrics. A run varies only
the flags (model size, loss weights, source mix, seed), so changes can be tested one at a time.

Metrics on the 2024 validation year (never the holdout):
  tml_ll        match log-loss, TML career model, Kalshi-like levels (G, M, 500, 250, F, Q): the main score
  tml_ll_all    same, every level including Challengers
  pt_ll         point log-loss on charted 2024 matches (point winner, predicted before the shots)
  markov_ll     match log-loss on charted 2024 matches: the model's pre-match serve-point probabilities
                for each player, fed through the M1 Markov chain
Both players' orders are scored and averaged (swap symmetry). M3 baselines on the same matches come from
``baseline_m3.py``.

    python M3/ws5_pretrain/judge.py --name s_default --preset s
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "M1"))
from model import PRESETS, Config, TennisLM  # noqa: E402
from paris_forecast.markov import MatchFormat, match_win_prob  # noqa: E402

CORPUS = ROOT / "M3/cache/ws5_corpus"
RUNS = HERE / "runs"
CTX, TARGET, AUX = 0, 1, 2
VAL_LEVELS = {"G", "M", "500", "250", "F", "Q"}
EVAL_WINDOW = 4096
EPS = 1e-6


class Split:
    def __init__(self, src: str, split: str):
        d = CORPUS / src / split
        self.tok = np.fromfile(d / "tokens.bin", np.uint16).astype(np.int32)
        self.role = np.fromfile(d / "roles.bin", np.uint8)
        self.off = np.load(d / "offsets.npy")
        self.meta = pd.read_csv(d / "meta.csv.gz")
        self.len = self.off[:, 1] - self.off[:, 0]

    def seq(self, i):
        a, b = self.off[i]
        return self.tok[a:b], self.role[a:b]


def ll(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# ---------------------------------------------------------------- training batches

class Batcher:
    def __init__(self, V, args, rng):
        self.rng, self.a = rng, args
        self.w = np.array([args.w_ctx, 1.0, args.w_aux], np.float32)
        self.tml = Split("tml", "train") if args.p_mcp < 1 else None
        self.mcp = Split("mcp", "train") if args.p_mcp > 0 else None
        if self.mcp is not None:
            pts = V.index("PTS")
            self.mcp_hdr = np.array([int(np.argmax(self.mcp.seq(i)[0] == pts)) + 1 for i in range(len(self.mcp.len))])
            self.mcp_p = self.mcp.len / self.mcp.len.sum()

    def _pack(self, rows, T):
        x = np.zeros((len(rows), T), np.int64)
        y = np.zeros((len(rows), T), np.int64)
        w = np.zeros((len(rows), T), np.float32)
        for j, (t, r) in enumerate(rows):
            n = len(t) - 1
            x[j, :n], y[j, :n], w[j, :n] = t[:-1], t[1:], self.w[r[1:]]
        return x, y, w

    def next(self):
        if self.rng.random() < self.a.p_mcp:
            rows = []
            for i in self.rng.choice(len(self.mcp.len), self.a.mcp_batch, p=self.mcp_p):
                t, r = self.mcp.seq(i)
                h = self.mcp_hdr[i]
                C = self.a.window - h
                s = h if len(t) <= self.a.window else int(self.rng.integers(h, len(t) - C + 1))
                rows.append((np.concatenate([t[:h], t[s:s + C]]), np.concatenate([r[:h], r[s:s + C]])))
            return self._pack(rows, self.a.window)
        idx = self.rng.choice(len(self.tml.len), self.a.tml_batch)
        rows = [self.tml.seq(i) for i in idx]
        return self._pack(rows, max(len(t) for t, _ in rows))


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def two_way(model, seqs, positions, a_id, b_id, device, bs=64):
    """P(token a | prefix) / (P(a) + P(b)) at the given positions (position = index of the target token)."""
    out = []
    for k in range(0, len(seqs), bs):
        chunk = seqs[k:k + bs]
        T = max(len(s) for s in chunk)
        x = torch.zeros((len(chunk), T), dtype=torch.long)
        for j, s in enumerate(chunk):
            x[j, :len(s)] = torch.as_tensor(s, dtype=torch.long)
        lg = model(x.to(device)).float()
        for j, ps in enumerate(positions[k:k + bs]):
            z = lg[j, torch.as_tensor(ps) - 1][:, [a_id, b_id]]
            out.append(torch.softmax(z, -1)[:, 0].cpu().numpy())
    return out


@torch.no_grad()
def mcp_point_probs(model, t, r, hdr, a_id, b_id, device):
    """Two-way P(pw:A) at every target position, with header + sliding windows for long matches."""
    pos = np.where(r == TARGET)[0]
    if len(t) <= EVAL_WINDOW:
        return pos, two_way(model, [t], [pos], a_id, b_id, device)[0]
    C = EVAL_WINDOW - hdr
    probs = np.full(len(pos), np.nan)
    s = hdr
    while True:
        e = min(s + C, len(t))
        lo = hdr if s == hdr else s + C // 2  # later windows score only positions with >= C/2 of context
        sel = np.where((pos >= lo) & (pos < e))[0]
        if len(sel):
            win = np.concatenate([t[:hdr], t[s:e]])
            p = two_way(model, [win], [pos[sel] - s + hdr], a_id, b_id, device)[0]
            probs[sel] = p
        if e == len(t):
            break
        s += C // 2
    assert not np.isnan(probs).any()
    return pos, probs


def evaluate(model, V, device, val_tml, val_mcp, m3, mcp_subset=None):
    model.eval()
    res = {}
    # --- TML: match winner at the w: token
    pos = [np.where(val_tml.seq(i)[1] == TARGET)[0] for i in range(len(val_tml.len))]
    seqs = [val_tml.seq(i)[0][:p[0] + 1] for i, p in enumerate(pos)]
    pA = np.array([p[0] for p in two_way(model, seqs, pos, V.index("w:A"), V.index("w:B"), device, bs=256)])
    m = val_tml.meta.assign(pA=pA)
    m["p1"] = np.where(m.orient == 0, m.pA, 1 - m.pA)
    m["y1"] = np.where(m.orient == 0, m.y_A, 1 - m.y_A)
    g = m.groupby("key").agg(p=("p1", "mean"), y=("y1", "first")).join(m3.set_index("match_key")[["level"]])
    lv = g.level.isin(VAL_LEVELS)
    res["tml_ll"] = float(ll(g.p[lv], g.y[lv]).mean())
    res["tml_ll_all"] = float(ll(g.p, g.y).mean())
    res["n_tml"] = int(lv.sum())
    tml_preds = g.p.rename("p_tf")

    # --- MCP: point winners + Markov match probability from first-point serve probes
    if val_mcp is not None:
        a_id, b_id = V.index("pw:A"), V.index("pw:B")
        pts = V.index("PTS")
        meta = val_mcp.meta
        keys = meta.key.unique() if mcp_subset is None else mcp_subset
        rows, pt_ll = [], []
        probe = {o: [V.index(x) for x in ("ss:0-0", "gs:0-0", f"sv:{o}", "pt:0-0", "pw:A")] for o in "AB"}
        for key in keys:
            ii = meta.index[meta.key == key]
            if len(ii) != 2:
                continue
            per = {}
            for i in ii:
                t, r = val_mcp.seq(i)
                hdr = int(np.argmax(t == pts)) + 1
                _, p = mcp_point_probs(model, t, r, hdr, a_id, b_id, device)
                y = (t[r == TARGET] == a_id).astype(float)
                srv = []
                for o in "AB":  # P(A wins point | A serves first point) and P(B wins | B serves)
                    q = np.concatenate([t[:hdr], probe[o]])
                    pa = two_way(model, [q], [np.array([len(q) - 1])], a_id, b_id, device)[0][0]
                    srv.append(pa if o == "A" else 1 - pa)
                per[int(meta.orient[i])] = (p, y, srv)
            p0, y0, s0 = per[0]
            p1, _, s1 = per[1]
            p_pt = 0.5 * (p0 + 1 - p1)  # P(player 1 wins point), symmetrised
            pt_ll.append(ll(p_pt, y0))
            sA, sB = 0.5 * (s0[0] + s1[1]), 0.5 * (s0[1] + s1[0])
            r0 = meta.loc[ii[(meta.orient[ii] == 0).values][0]]
            lvl = m3.set_index("match_key").level.get(r0.tml_key, "unk") if isinstance(r0.tml_key, str) else "unk"
            bo = int(r0.best_of) if r0.best_of in (1, 3, 5) else (5 if lvl == "G" else 3)
            fmt = MatchFormat(best_of=bo, set_rule="tb7", final_set_rule="tb10" if lvl == "G" else "tb7")
            rows.append({"key": key, "tml_key": r0.tml_key, "A_is_tml_p1": r0.A_is_tml_p1, "y": r0.y_A_lastpoint,
                         "p_markov_tf": match_win_prob(sA, sB, fmt), "sA_tf": sA, "sB_tf": sB, "level": lvl})
        res["pt_ll"] = float(np.concatenate(pt_ll).mean())
        res["n_pts"] = int(sum(len(x) for x in pt_ll))
        d = pd.DataFrame(rows)
        res["markov_ll"] = float(ll(d.p_markov_tf, d.y).mean())
        res["n_mcp"] = len(d)
        mcp_preds = d
    else:
        mcp_preds = None
    model.train()
    return res, tml_preds, mcp_preds


# ---------------------------------------------------------------- main

def main():
    global CORPUS
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--preset", default="s", choices=PRESETS)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--w-ctx", type=float, default=0.02)
    ap.add_argument("--w-aux", type=float, default=0.05)
    ap.add_argument("--p-mcp", type=float, default=0.5, help="share of steps drawn from charted matches")
    ap.add_argument("--tml-batch", type=int, default=64)
    ap.add_argument("--mcp-batch", type=int, default=6)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-mcp-matches", type=int, default=300, help="charted val matches at interim evals")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--no-eval", action="store_true",
                    help="final retrain: train and save only; the holdout is scored once by predict_kalshi.py")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    CORPUS = args.corpus

    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    V = json.loads((CORPUS / "vocab.json").read_text())
    dev = torch.device(args.device)
    model = TennisLM(Config(vocab=len(V), dropout=args.dropout, **PRESETS[args.preset])).to(dev)
    total, non_emb = model.n_params()
    print(f"{args.name}: {non_emb/1e6:.2f}M non-embedding, {total/1e6:.2f}M total", flush=True)

    m3 = None if args.no_eval else pd.read_csv(CORPUS / "m3_val_preds.csv")
    val_tml = None if args.no_eval else Split("tml", "val")
    val_mcp = Split("mcp", "val") if args.p_mcp > 0 and not args.no_eval else None
    sub = None
    if val_mcp is not None:
        keys = np.sort(val_mcp.meta.key.unique())
        sub = np.random.default_rng(0).choice(keys, min(args.eval_mcp_matches, len(keys)), replace=False)

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    other = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": other, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    sched = lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))  # noqa: E731
    batches = Batcher(V, args, rng)
    log = open(out / "log.jsonl", "w")
    t0, run_loss, ntok = time.time(), 0.0, 0
    for step in range(1, args.steps + 1):
        for gp in opt.param_groups:
            gp["lr"] = args.lr * sched(step)
        x, y, w = (torch.as_tensor(a).to(dev) for a in batches.next())
        lg = model(x)
        ce = F.cross_entropy(lg.view(-1, lg.size(-1)).float(), y.view(-1), reduction="none")
        loss = (ce * w.view(-1)).sum() / w.sum().clamp_min(1e-6)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run_loss += loss.item()
        ntok += int((y > 0).sum())
        if args.no_eval and step % args.eval_every == 0:
            print(json.dumps({"step": step, "train_loss": round(run_loss / args.eval_every, 4),
                              "minutes": round((time.time() - t0) / 60, 2)}), flush=True)
            run_loss = 0.0
        if not args.no_eval and (step % args.eval_every == 0 or step == args.steps):
            final = step == args.steps
            res, tml_p, mcp_p = evaluate(model, V, dev, val_tml, val_mcp, m3, None if final else sub)
            rec = {"step": step, "train_loss": run_loss / args.eval_every, "tokens": ntok,
                   "minutes": (time.time() - t0) / 60, "final": final, **res}
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            run_loss = 0.0
    torch.save({"state": model.state_dict(), "config": model.config_dict(),
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, out / "model.pt")
    if args.no_eval:
        (out / "result.json").write_text(json.dumps({"final_retrain": True, "corpus": str(CORPUS),
                                                     "non_embedding_params": non_emb, "steps": args.steps}, indent=2))
        return
    tml_p.to_csv(out / "val_tml_preds.csv")
    if mcp_p is not None:
        mcp_p.to_csv(out / "val_mcp_preds.csv", index=False)
    result = {**rec, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "non_embedding_params": non_emb, "total_params": total}
    (out / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
