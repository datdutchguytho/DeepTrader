"""Building blocks shared by the attention models."""

from __future__ import annotations

import math

import torch
from torch import nn


class AttentionBlock(nn.Module):
    """A standard (pre-norm) Transformer encoder block that remembers its attention.

        x -> LayerNorm -> multi-head self-attention -> + x
          -> LayerNorm -> feed-forward network     -> + x

    PyTorch's built-in ``nn.TransformerEncoderLayer`` does not return attention
    weights, which we want to plot, hence this small re-implementation.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, ff_mult: int = 2):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
        )
        self.dropout = nn.Dropout(dropout)
        self.last_attention: torch.Tensor | None = None  # (batch, queries, keys)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: (batch, tokens, d_model). padding_mask: (batch, tokens), True = ignore token."""
        h = self.norm1(x)
        out, weights = self.attention(
            h, h, h, key_padding_mask=padding_mask, need_weights=True, average_attn_weights=True
        )
        self.last_attention = weights.detach()
        x = x + self.dropout(out)
        return x + self.dropout(self.feed_forward(self.norm2(x)))


class PositionalEncoding(nn.Module):
    """Sinusoidal position encoding from "Attention Is All You Need" (Vaswani et al., 2017).

    Self-attention has no notion of order, so we add a unique wave pattern for each
    time step; the model can then tell "yesterday" from "20 days ago".
    """

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)[:, : d_model // 2]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, time, d_model)."""
        return x + self.pe[: x.size(1)]


def flatten_stocks(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """(B, N, L, F) -> (B*N, L, F), so a per-stock module sees every stock as a sample."""
    b, n, l, f = x.shape
    return x.reshape(b * n, l, f), b, n
