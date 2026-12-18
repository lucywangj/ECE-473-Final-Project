"""The serve network: pretrain on every player, fine-tune on the target player.

The network predicts the log-odds that the server wins a serve point. It starts
from the Kalman ratings' prediction (``base_logit``) and learns a correction from
the tour-wide features plus a learned vector (embedding) for the server and one
for the returner. Its loss is the binomial likelihood of the match's serve
points won out of played.

Pretraining: every WTA match 2010-2024, early stopping on Jan-Jun 2025.
Fine-tuning on Swiatek (L2-SP: penalised for moving away from the pretrained
weights): only her two embedding rows, the output head, and the weights on the
target-player context (coach era, first matches back) may change; recent
matches count more (12-month half-life); the number of steps is chosen on her
last 10 matches before the cutoff. Re-run every month to walk forward.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import TRAIN_END
from ..features.build import FEATURES, TARGET_CONTEXT

VAL_START = pd.Timestamp("2025-01-01", tz="UTC")
MIN_ROWS_FOR_ID = 40


class ServeNet(nn.Module):
    def __init__(self, n_feat: int, n_ctx: int, n_players: int, emb_dim: int = 8, hidden: int = 64,
                 dropout: float = 0.1):
        super().__init__()
        self.emb_srv = nn.Embedding(n_players, emb_dim)
        self.emb_ret = nn.Embedding(n_players, emb_dim)
        nn.init.normal_(self.emb_srv.weight, std=0.01)
        nn.init.normal_(self.emb_ret.weight, std=0.01)
        self.body = nn.Sequential(nn.Linear(n_feat + 2 * emb_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, hidden), nn.GELU())
        self.head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.ctx = nn.Linear(n_ctx, 1, bias=False)
        nn.init.zeros_(self.ctx.weight)

    def forward(self, x, s, r, base, c):
        h = self.body(torch.cat([x, self.emb_srv(s), self.emb_ret(r)], 1))
        return base + self.head(h).squeeze(1) + self.ctx(c).squeeze(1)


def binom_nll(z, won, n, w=None):
    """Mean negative log-likelihood per serve point."""
    ll = won * F.logsigmoid(z) + (n - won) * F.logsigmoid(-z)
    if w is None:
        return -ll.sum() / n.sum()
    return -(w * ll).sum() / (w * n).sum()


@dataclass
class Prepared:
    model: ServeNet
    mean: np.ndarray
    std: np.ndarray
    player_index: dict
    history: list = field(default_factory=list)

    def tensors(self, df: pd.DataFrame):
        x = (df[FEATURES].to_numpy(float) - self.mean) / self.std
        x = np.nan_to_num(x)
        s = df["server_key"].map(self.player_index).fillna(0).astype(int).to_numpy()
        r = df["returner_key"].map(self.player_index).fillna(0).astype(int).to_numpy()
        base = df["base_logit"].to_numpy(float)
        c = df[TARGET_CONTEXT].to_numpy(float)
        won = df["sv_won"].fillna(0).to_numpy(float)
        n = df["svpt"].fillna(0).to_numpy(float)
        T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt)
        return T(x), T(s, torch.long), T(r, torch.long), T(base), T(c), T(won), T(n)

    @torch.no_grad()
    def predict_logit(self, df: pd.DataFrame, model: ServeNet | None = None) -> np.ndarray:
        m = model or self.model
        m.eval()
        x, s, r, base, c, _, _ = self.tensors(df)
        return m(x, s, r, base, c).numpy()


def pretrain(rows: pd.DataFrame, epochs: int = 40, batch: int = 2048, lr: float = 2e-3, patience: int = 4,
             seed: int = 0, end: pd.Timestamp = TRAIN_END) -> Prepared:
    torch.manual_seed(seed)
    np.random.seed(seed)
    have = rows[rows["svpt"].notna() & (rows["date"] <= end)]
    tr = have[have["date"] < VAL_START]
    va = have[have["date"] >= VAL_START]
    counts = pd.concat([tr["server_key"], tr["returner_key"]]).value_counts()
    keep = sorted(counts[counts >= MIN_ROWS_FOR_ID].index)
    pidx = {k: i + 1 for i, k in enumerate(keep)}                  # 0 = everyone else
    mean = tr[FEATURES].mean().to_numpy(float)
    std = tr[FEATURES].std().replace(0, 1).fillna(1).to_numpy(float)
    model = ServeNet(len(FEATURES), len(TARGET_CONTEXT), len(pidx) + 1)
    prep = Prepared(model, mean, std, pidx)
    Xtr, Xva = prep.tensors(tr), prep.tensors(va)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    base_va = binom_nll(Xva[3], Xva[5], Xva[6]).item()
    best, best_state, bad = np.inf, None, 0
    n = len(tr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            b = perm[i:i + batch]
            z = model(Xtr[0][b], Xtr[1][b], Xtr[2][b], Xtr[3][b], Xtr[4][b])
            loss = binom_nll(z, Xtr[5][b], Xtr[6][b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = binom_nll(model(*Xva[:5]), Xva[5], Xva[6]).item()
        prep.history.append({"epoch": ep + 1, "val_nll": v, "kalman_only_val_nll": base_va})
        if v < best - 1e-6:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return prep


def fine_tune(prep: Prepared, rows: pd.DataFrame, target_key: str, cutoff: pd.Timestamp,
              half_life_days: float = 365.0, lam_head: float = 1e-2, lam_emb: float = 1e-3, lam_ctx: float = 1e-3,
              max_steps: int = 400, lr: float = 5e-3, n_val_matches: int = 10) -> tuple[ServeNet, dict]:
    """A copy of the pretrained network adapted to one player with data before ``cutoff``."""
    mine = rows[((rows["server_key"] == target_key) | (rows["returner_key"] == target_key))
                & rows["svpt"].notna() & (rows["date"] < cutoff)].sort_values("date")
    tid = prep.player_index.get(target_key, 0)
    if tid == 0 or mine.empty:
        return prep.model, {"steps": 0}
    val_ids = mine.drop_duplicates("match_id")["match_id"].iloc[-n_val_matches:]
    is_val = mine["match_id"].isin(val_ids)

    def run(train_df, val_df, steps):
        m = copy.deepcopy(prep.model)
        m.eval()                                            # no dropout while fine-tuning
        for p in m.parameters():
            p.requires_grad_(False)
        params = [m.head.weight, m.head.bias, m.ctx.weight, m.emb_srv.weight, m.emb_ret.weight]
        for p in params:
            p.requires_grad_(True)
        mask = torch.zeros_like(m.emb_srv.weight)
        mask[tid] = 1.0
        m.emb_srv.weight.register_hook(lambda g: g * mask)
        m.emb_ret.weight.register_hook(lambda g: g * mask)
        init = {k: v.detach().clone() for k, v in (("hw", m.head.weight), ("hb", m.head.bias),
                                                       ("es", m.emb_srv.weight[tid]), ("er", m.emb_ret.weight[tid]))}
        X = prep.tensors(train_df)
        age = (cutoff - train_df["date"]).dt.days.to_numpy(float)
        w = torch.as_tensor(0.5 ** (age / half_life_days), dtype=torch.float32)
        Xv = prep.tensors(val_df) if val_df is not None and len(val_df) else None
        opt = torch.optim.Adam(params, lr=lr)
        curve = []
        best = (np.inf, 0, None)
        for step in range(1, steps + 1):
            z = m(*X[:5])
            loss = binom_nll(z, X[5], X[6], w)
            loss = loss + lam_head * (((m.head.weight - init["hw"]) ** 2).sum() + ((m.head.bias - init["hb"]) ** 2).sum())
            loss = loss + lam_emb * (((m.emb_srv.weight[tid] - init["es"]) ** 2).sum()
                                     + ((m.emb_ret.weight[tid] - init["er"]) ** 2).sum())
            loss = loss + lam_ctx * (m.ctx.weight ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if Xv is not None and (step % 10 == 0 or step == 1):
                with torch.no_grad():
                    v = binom_nll(m(*Xv[:5]), Xv[5], Xv[6]).item()
                curve.append((step, v))
                if v < best[0]:
                    best = (v, step, None)
        for p in m.parameters():
            p.requires_grad_(False)
        return m, curve, best

    with torch.no_grad():
        Xv = prep.tensors(mine[is_val])
        v0 = binom_nll(prep.model(*Xv[:5]), Xv[5], Xv[6]).item()
    _, curve, best = run(mine[~is_val], mine[is_val], max_steps)
    steps = best[1] if best[0] < v0 else 0
    if steps == 0:
        return prep.model, {"steps": 0, "val_nll_pre": v0, "val_nll_best": best[0], "curve": curve}
    final, _, _ = run(mine, None, steps)
    return final, {"steps": steps, "val_nll_pre": v0, "val_nll_best": best[0], "n_rows": len(mine), "curve": curve}


def save(prep: Prepared, path) -> None:
    m = prep.model
    torch.save({"state": m.state_dict(), "mean": prep.mean, "std": prep.std, "player_index": prep.player_index,
                "dims": (len(FEATURES), len(TARGET_CONTEXT), m.emb_srv.num_embeddings, m.emb_srv.embedding_dim,
                         m.head.in_features), "history": prep.history, "features": FEATURES}, path)


def load(path) -> Prepared:
    blob = torch.load(path, weights_only=False)
    n_feat, n_ctx, n_players, emb, hidden = blob["dims"]
    if blob.get("features") != FEATURES:
        raise ValueError("feature list changed since this network was saved; pretrain again")
    m = ServeNet(n_feat, n_ctx, n_players, emb, hidden)
    m.load_state_dict(blob["state"])
    m.eval()
    return Prepared(m, blob["mean"], blob["std"], blob["player_index"], blob["history"])
