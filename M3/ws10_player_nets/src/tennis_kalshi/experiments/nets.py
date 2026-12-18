"""Bigger serve networks, and a more flexible fine-tune, for the Swiatek-vs-Kalshi experiment.

Same inputs, target and loss as models/serve_net.py; only the size changes:

    small   2 x 64,  8-dim player vectors   (the main pipeline's network)
    medium  3 x 128, 16-dim
    large   3 x 256, 32-dim
    xlarge  4 x 512, 32-dim

Each is pretrained on every WTA match 2010-2024 with early stopping on Jan-Jun 2025,
exactly like the small one. ``fine_tune_x`` is models.serve_net.fine_tune with
options: weight her matches on one surface more, train the last hidden layer too
(penalised for moving from its pretrained weights), and an explicit step count.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ..config import PROCESSED, TRAIN_END
from ..features.build import FEATURES, TARGET_CONTEXT
from ..models.serve_net import MIN_ROWS_FOR_ID, VAL_START, Prepared, ServeNet, binom_nll
from ..models import serve_net

EXP_DIR = PROCESSED / "exp"
ARCHS = {
    "small": dict(emb_dim=8, hidden=64, depth=2, dropout=0.1),
    "medium": dict(emb_dim=16, hidden=128, depth=3, dropout=0.1),
    "large": dict(emb_dim=32, hidden=256, depth=3, dropout=0.2),
    "xlarge": dict(emb_dim=32, hidden=512, depth=4, dropout=0.3),
}


class DeepServeNet(ServeNet):
    def __init__(self, n_feat, n_ctx, n_players, emb_dim=8, hidden=64, depth=2, dropout=0.1):
        super().__init__(n_feat, n_ctx, n_players, emb_dim, hidden, dropout)
        layers = [nn.Linear(n_feat + 2 * emb_dim, hidden), nn.GELU(), nn.Dropout(dropout)]
        for k in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
            if k < depth - 2:
                layers.append(nn.Dropout(dropout))
        self.body = nn.Sequential(*layers)


def pretrain_arch(rows: pd.DataFrame, arch: str, epochs: int = 60, batch: int = 2048, lr: float = 2e-3,
                  patience: int = 5, seed: int = 0, end: pd.Timestamp = TRAIN_END) -> Prepared:
    torch.manual_seed(seed)
    np.random.seed(seed)
    have = rows[rows["svpt"].notna() & (rows["date"] <= end)]
    tr, va = have[have["date"] < VAL_START], have[have["date"] >= VAL_START]
    counts = pd.concat([tr["server_key"], tr["returner_key"]]).value_counts()
    keep = sorted(counts[counts >= MIN_ROWS_FOR_ID].index)
    pidx = {k: i + 1 for i, k in enumerate(keep)}
    mean = tr[FEATURES].mean().to_numpy(float)
    std = tr[FEATURES].std().replace(0, 1).fillna(1).to_numpy(float)
    model = DeepServeNet(len(FEATURES), len(TARGET_CONTEXT), len(pidx) + 1, **ARCHS[arch])
    prep = Prepared(model, mean, std, pidx)
    Xtr, Xva = prep.tensors(tr), prep.tensors(va)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    base_va = binom_nll(Xva[3], Xva[5], Xva[6]).item()
    best, best_state, bad = np.inf, None, 0
    n = len(tr)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            b = perm[i:i + batch]
            loss = binom_nll(model(Xtr[0][b], Xtr[1][b], Xtr[2][b], Xtr[3][b], Xtr[4][b]), Xtr[5][b], Xtr[6][b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = binom_nll(model(*Xva[:5]), Xva[5], Xva[6]).item()
        prep.history.append({"epoch": ep + 1, "val_nll": v, "kalman_only_val_nll": base_va,
                             "seconds": round(time.time() - t0, 1)})
        if v < best - 1e-6:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return prep


def path_for(arch: str):
    return PROCESSED / "serve_net_pretrained.pt" if arch == "small" else EXP_DIR / f"serve_net_{arch}.pt"


def save_arch(prep: Prepared, arch: str) -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state": prep.model.state_dict(), "mean": prep.mean, "std": prep.std,
                "player_index": prep.player_index, "arch": arch, "spec": ARCHS[arch],
                "n_players": prep.model.emb_srv.num_embeddings, "history": prep.history,
                "features": FEATURES}, path_for(arch))


def load_arch(arch: str) -> Prepared:
    if arch == "small":
        return serve_net.load(path_for("small"))
    blob = torch.load(path_for(arch), weights_only=False)
    if blob.get("features") != FEATURES:
        raise ValueError("feature list changed since this network was saved; pretrain again")
    m = DeepServeNet(len(FEATURES), len(TARGET_CONTEXT), blob["n_players"], **blob["spec"])
    m.load_state_dict(blob["state"])
    m.eval()
    return Prepared(m, blob["mean"], blob["std"], blob["player_index"], blob["history"])


def val_nll(prep: Prepared, rows: pd.DataFrame) -> float:
    va = rows[rows["svpt"].notna() & (rows["date"] >= VAL_START) & (rows["date"] <= TRAIN_END)]
    X = prep.tensors(va)
    with torch.no_grad():
        prep.model.eval()
        return binom_nll(prep.model(*X[:5]), X[5], X[6]).item()


# ---- fine-tuning with options ---------------------------------------------------------------
def fine_tune_x(prep: Prepared, rows: pd.DataFrame, target_key: str, cutoff: pd.Timestamp,
                half_life_days: float = 365.0, lam_head: float = 1e-2, lam_emb: float = 1e-3,
                lam_ctx: float = 1e-3, max_steps: int = 400, lr: float = 5e-3, n_val_matches: int = 10,
                surface_weight: dict | None = None, train_last_layer: bool = False, lam_body: float = 1e-2,
                steps: int | None = None, mine: pd.DataFrame | None = None) -> tuple[nn.Module, dict]:
    """models.serve_net.fine_tune plus: ``surface_weight`` ({"Clay": 2.0}: her rows on that surface
    count that many times), ``train_last_layer`` (the last hidden layer moves too, L2-SP penalised),
    ``steps`` (a fixed step count instead of choosing it on her last matches), and ``mine`` (her rows
    to train on, already chosen by the caller; ``cutoff`` is then only the date ages are counted from)."""
    if mine is None:
        mine = rows[((rows["server_key"] == target_key) | (rows["returner_key"] == target_key))
                    & rows["svpt"].notna() & (rows["date"] < cutoff)]
    mine = mine[mine["svpt"].notna()].sort_values("date")
    tid = prep.player_index.get(target_key, 0)
    if tid == 0 or mine.empty:
        return prep.model, {"steps": 0}
    val_ids = mine.drop_duplicates("match_id")["match_id"].iloc[-n_val_matches:]
    is_val = mine["match_id"].isin(val_ids)
    last = [m for m in prep.model.body if isinstance(m, nn.Linear)][-1]
    last_idx = [i for i, m in enumerate(prep.model.body) if m is last][0]

    def run(train_df, val_df, n_steps):
        m = copy.deepcopy(prep.model)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        params = [m.head.weight, m.head.bias, m.ctx.weight, m.emb_srv.weight, m.emb_ret.weight]
        lin = m.body[last_idx]
        if train_last_layer:
            params += [lin.weight, lin.bias]
        for p in params:
            p.requires_grad_(True)
        mask = torch.zeros_like(m.emb_srv.weight)
        mask[tid] = 1.0
        m.emb_srv.weight.register_hook(lambda g: g * mask)
        m.emb_ret.weight.register_hook(lambda g: g * mask)
        init = {"hw": m.head.weight.detach().clone(), "hb": m.head.bias.detach().clone(),
                "es": m.emb_srv.weight[tid].detach().clone(), "er": m.emb_ret.weight[tid].detach().clone(),
                "lw": lin.weight.detach().clone(), "lb": lin.bias.detach().clone()}
        X = prep.tensors(train_df)
        age = (cutoff - train_df["date"]).dt.days.to_numpy(float)
        wt = 0.5 ** (age / half_life_days)
        if surface_weight:
            wt = wt * train_df["surface"].map(surface_weight).fillna(1.0).to_numpy(float)
        w = torch.as_tensor(wt, dtype=torch.float32)
        Xv = prep.tensors(val_df) if val_df is not None and len(val_df) else None
        opt = torch.optim.Adam(params, lr=lr)
        best = (np.inf, 0)
        for step in range(1, n_steps + 1):
            loss = binom_nll(m(*X[:5]), X[5], X[6], w)
            loss = loss + lam_head * (((m.head.weight - init["hw"]) ** 2).sum() + ((m.head.bias - init["hb"]) ** 2).sum())
            loss = loss + lam_emb * (((m.emb_srv.weight[tid] - init["es"]) ** 2).sum()
                                     + ((m.emb_ret.weight[tid] - init["er"]) ** 2).sum())
            loss = loss + lam_ctx * (m.ctx.weight ** 2).sum()
            if train_last_layer:
                loss = loss + lam_body * (((lin.weight - init["lw"]) ** 2).sum() + ((lin.bias - init["lb"]) ** 2).sum())
            opt.zero_grad()
            loss.backward()
            opt.step()
            if Xv is not None and (step % 10 == 0 or step == 1):
                with torch.no_grad():
                    v = binom_nll(m(*Xv[:5]), Xv[5], Xv[6]).item()
                if v < best[0]:
                    best = (v, step)
        for p in m.parameters():
            p.requires_grad_(False)
        return m, best

    if steps is not None:
        final, _ = run(mine, None, steps)
        return final, {"steps": steps, "n_rows": len(mine), "chosen": "fixed"}
    with torch.no_grad():
        Xv = prep.tensors(mine[is_val])
        v0 = binom_nll(prep.model(*Xv[:5]), Xv[5], Xv[6]).item()
    _, best = run(mine[~is_val], mine[is_val], max_steps)
    n = best[1] if best[0] < v0 else 0
    if n == 0:
        return prep.model, {"steps": 0, "val_nll_pre": v0, "val_nll_best": best[0]}
    final, _ = run(mine, None, n)
    return final, {"steps": n, "val_nll_pre": v0, "val_nll_best": best[0], "n_rows": len(mine)}


if __name__ == "__main__":                   # pretrain the bigger networks:  python -I -m tennis_kalshi.experiments.nets
    import sys
    from ..features.build import serve_table
    torch.set_num_threads(4)
    rows = serve_table()
    print("small (main pipeline) validation NLL:", round(val_nll(load_arch("small"), rows), 5), flush=True)
    for arch in (sys.argv[1:] or ["medium", "large", "xlarge"]):
        t = time.time()
        prep = pretrain_arch(rows, arch)
        save_arch(prep, arch)
        h = prep.history
        print(f"{arch}: epochs {len(h)}, best validation NLL {min(x['val_nll'] for x in h):.5f} "
              f"(Kalman only {h[0]['kalman_only_val_nll']:.5f}), {time.time() - t:.0f}s", flush=True)
