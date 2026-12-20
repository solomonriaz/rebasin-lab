"""Clean MLP (with optional REPAIR affine recalibration) and explicit Pre-LN MiniTransformer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _RepairStat(nn.Module):
    """Per-neuron affine renormalization layer (identity by default; fitted by REPAIR)."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.enabled = False
        self.register_buffer("mean_src", torch.zeros(width))
        self.register_buffer("std_src", torch.ones(width))
        self.register_buffer("mean_tgt", torch.zeros(width))
        self.register_buffer("std_tgt", torch.ones(width))

    def reset(self) -> None:
        self.enabled = False

    def set_stats(
        self, mean_src: torch.Tensor, std_src: torch.Tensor, mean_tgt: torch.Tensor, std_tgt: torch.Tensor
    ) -> None:
        self.mean_src.copy_(mean_src)
        self.std_src.copy_(std_src.clamp_min(1e-5))
        self.mean_tgt.copy_(mean_tgt)
        self.std_tgt.copy_(std_tgt.clamp_min(1e-5))
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        return (x - self.mean_src) / self.std_src * self.std_tgt + self.mean_tgt


class ReLUMLP(nn.Module):
    """Flexible L-layer ReLU MLP supporting exact permutation surgery and REPAIR."""

    def __init__(self, in_dim: int = 144, width: int = 128, depth: int = 3, num_classes: int = 10) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.width = width
        self.depth = depth
        self.num_classes = num_classes
        dims = [in_dim] + [width] * depth + [num_classes]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(depth + 1)])
        self.repairs = nn.ModuleList([_RepairStat(width) for _ in range(depth)])

    def reset_repairs(self) -> None:
        for r in self.repairs:
            r.reset()

    def forward_with_acts(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Return (logits, pre_activations, post_activations) for every hidden layer."""
        h = x
        pre_list = []
        post_list = []
        for i in range(self.depth):
            pre = self.layers[i](h)
            pre = self.repairs[i](pre)
            pre_list.append(pre)
            h = F.relu(pre)
            post_list.append(h)
        logits = self.layers[self.depth](h)
        return logits, pre_list, post_list

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_with_acts(x)
        return logits


class ExplicitTransformerBlock(nn.Module):
    """Pre-LN Transformer block with explicit Q, K, V, O and FFN weights for exact head/FFN permutation."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 128, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_ff = d_ff

        self.ln1 = nn.LayerNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.ln1(x)
        q = self.wq(h).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(b, s, d)
        x = x + self.drop(self.wo(out))
        h2 = self.ln2(x)
        x = x + self.drop(self.fc2(F.gelu(self.fc1(h2))))
        return x


class MiniTransformer(nn.Module):
    """Compact Pre-LN Transformer classifier with exact attention-head & FFN permutation symmetries."""

    def __init__(
        self,
        vocab_size: int = 16,
        seq_len: int = 12,
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: int = 128,
        n_layers: int = 2,
        num_classes: int = 6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [ExplicitTransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(tokens) + self.pos_emb[:, : tokens.shape[1], :]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x).mean(dim=1)
        return self.head(x)
