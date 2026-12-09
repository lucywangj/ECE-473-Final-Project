"""Small decoder-only transformer in the style of SWE-PreTrain's Qwen3 baseline
(RMSNorm, rotary positions, QK-norm, SwiGLU, causal attention, untied output head)."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int
    d: int = 128
    layers: int = 6
    heads: int = 4
    ffn_mult: float = 8 / 3
    rope_base: float = 10000.0
    dropout: float = 0.0


PRESETS = {  # roughly 4x apart in non-embedding parameters, like their ladder
    "xs": dict(d=64, layers=4, heads=4),
    "s": dict(d=128, layers=6, heads=4),
    "m": dict(d=256, layers=6, heads=8),
    "l": dict(d=384, layers=8, heads=8),
}


def _rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.h, self.hd = c.heads, c.d // c.heads
        self.n1, self.n2 = nn.RMSNorm(c.d), nn.RMSNorm(c.d)
        self.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
        self.qn, self.kn = nn.RMSNorm(self.hd), nn.RMSNorm(self.hd)
        self.o = nn.Linear(c.d, c.d, bias=False)
        f = int(c.d * c.ffn_mult)
        self.up = nn.Linear(c.d, 2 * f, bias=False)
        self.down = nn.Linear(f, c.d, bias=False)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.hd).unbind(2)
        q, k = _rope(self.qn(q), cos, sin), _rope(self.kn(k), cos, sin)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, T, D)))
        g, u = self.up(self.n2(x)).chunk(2, -1)
        return x + self.drop(self.down(F.silu(g) * u))


class TennisLM(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.RMSNorm(c.d)
        self.head = nn.Linear(c.d, c.vocab, bias=False)
        self.apply(self._init)
        for b in self.blocks:  # small residual-branch init
            nn.init.normal_(b.o.weight, std=0.02 / (2 * c.layers) ** 0.5)
            nn.init.normal_(b.down.weight, std=0.02 / (2 * c.layers) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def _rot(self, T, device):
        hd = self.c.d // self.c.heads
        inv = 1.0 / (self.c.rope_base ** (torch.arange(0, hd, 2, device=device).float() / hd))
        f = torch.outer(torch.arange(T, device=device).float(), inv)
        return f.cos()[None, :, None, :], f.sin()[None, :, None, :]

    def forward(self, idx):
        cos, sin = self._rot(idx.shape[1], idx.device)
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x, cos, sin)
        return self.head(self.norm(x))

    def n_params(self):
        total = sum(p.numel() for p in self.parameters())
        return total, total - self.emb.weight.numel() - self.head.weight.numel()

    def config_dict(self):
        return asdict(self.c)
