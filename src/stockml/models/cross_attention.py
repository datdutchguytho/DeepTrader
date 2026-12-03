"""Cross-stock attention: "give the model the history of many stocks, let attention
find which ones matter for each target stock".

This is the design discussed in the chat. It combines the two ideas that
work best in the literature, in the simplest possible way:

1. **Per-stock temporal encoder (GRU).** Summarises each stock's own window into
   one vector, exactly like the RNN baseline.
2. **Attention across stocks.** Every stock's vector (plus a learned embedding
   that says *which* stock it is) attends to all other stocks' vectors. Row i of
   the attention matrix answers: "to predict stock i, how much do I look at each
   other stock?". The dashboard plots this matrix.

Design choices (see docs/models/cross_attention.md for the reasoning):

* Every stock is a target, not just one. This multiplies the training data by N
  while still letting you read off the prediction and the attention row for the
  single stock you care about.
* All inputs end on day t, the label is the return t -> t+1: attention can only
  learn *lead-lag* relations, not same-day co-movement (which would be leakage).
* ``use_cross_attention=False`` switches the attention off, leaving a plain
  per-stock GRU. Comparing the two runs answers "does looking across stocks help?".

    stock i window (L, F) -> GRU -> h_i + embedding_i ┐
    ...                                               ├-> K x attention over stocks -> Linear -> score_i
    stock j window (L, F) -> GRU -> h_j + embedding_j ┘
"""

from __future__ import annotations

import torch
from torch import nn

from stockml.models.stocknet import StockNet
from stockml.models.layers import AttentionBlock, flatten_stocks


class CrossStockAttention(StockNet):
    def __init__(self, n_features: int, n_stocks: int, hidden_size: int = 64, n_heads: int = 4,
                 n_layers: int = 1, dropout: float = 0.1, use_cross_attention: bool = True,
                 use_stock_embedding: bool = True, ff_mult: int = 2, encoder_layers: int = 1, **_):
        super().__init__()
        self.encoder = nn.GRU(n_features, hidden_size, num_layers=encoder_layers, batch_first=True,
                              dropout=dropout if encoder_layers > 1 else 0.0)
        self.stock_embedding = nn.Embedding(n_stocks, hidden_size) if use_stock_embedding else None
        self.use_cross_attention = use_cross_attention
        self.blocks = nn.ModuleList(
            [AttentionBlock(hidden_size, n_heads, dropout, ff_mult) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor, market: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        per_stock, b, n = flatten_stocks(x)
        _, last_hidden = self.encoder(per_stock)          # (1, B*N, H)
        h = last_hidden[-1].view(b, n, -1)                 # (B, N, H)
        if self.stock_embedding is not None:
            h = h + self.stock_embedding.weight[:n]
        if self.use_cross_attention:
            for block in self.blocks:
                h = block(h, padding_mask=~mask)
        return self.head(self.norm(h)).squeeze(-1)

    def insight_tensors(self) -> dict[str, torch.Tensor]:
        if not self.use_cross_attention:
            return {}
        return {"stock_attention": self.blocks[-1].last_attention}
