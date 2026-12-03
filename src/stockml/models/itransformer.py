"""iTransformer: attention across stocks instead of across time.

Liu et al., "iTransformer: Inverted Transformers Are Effective for Time Series
Forecasting", ICLR 2024.

A normal Transformer for time series makes one token per *time step* and lets
time steps attend to each other. iTransformer "inverts" this: each *variable*
(here: each stock) becomes one token that summarises its whole history, and the
attention runs across variables. The attention matrix is therefore a learned,
data-dependent "which stock is informative for which" map - very close to the
idea of predicting one stock from the history of many.

    stock i's window (L, F) --flatten--> Linear --> token_i (d_model)
    [token_1 ... token_N] --> K x self-attention blocks --> Linear --> score_i

Differences from the paper: the paper forecasts future values of every
variable; here each token predicts its stock's next-day relative return. An
optional learned stock embedding lets the model know *which* stock a token is
(the paper has none, which makes it order-free but blind to identity).
"""

from __future__ import annotations

import torch
from torch import nn

from stockml.models.stocknet import StockNet
from stockml.models.layers import AttentionBlock


class ITransformer(StockNet):
    def __init__(self, n_features: int, lookback: int, n_stocks: int, d_model: int = 64,
                 n_heads: int = 4, n_layers: int = 2, dropout: float = 0.1,
                 use_stock_embedding: bool = True, ff_mult: int = 2, **_):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(lookback * n_features, d_model), nn.Dropout(dropout))
        self.stock_embedding = nn.Embedding(n_stocks, d_model) if use_stock_embedding else None
        self.blocks = nn.ModuleList([AttentionBlock(d_model, n_heads, dropout, ff_mult) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, market: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, l, f = x.shape
        tokens = self.embed(x.reshape(b, n, l * f))               # (B, N, d_model)
        if self.stock_embedding is not None:
            tokens = tokens + self.stock_embedding.weight[:n]
        for block in self.blocks:
            tokens = block(tokens, padding_mask=~mask)            # stocks attend to stocks
        return self.head(self.norm(tokens)).squeeze(-1)

    def insight_tensors(self) -> dict[str, torch.Tensor]:
        return {"stock_attention": self.blocks[-1].last_attention}
