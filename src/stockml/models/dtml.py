"""DTML: Data-axis Transformer with Multi-Level contexts.

Yoo, Soun, Park & Kang, "Accurate Multivariate Stock Movement Prediction via
Data-Axis Transformer with Multi-Level Contexts", KDD 2021.

DTML works in three stages:

1. **Time-axis attention (per stock).** A feature layer + LSTM reads each stock's
   window. Instead of keeping only the last hidden state, every day's state is
   weighted by how similar it is to the last one, and the weighted sum is the
   stock's "context" vector. (An attention-LSTM, cf. Qin et al., 2017.)
2. **Multi-level context.** The same kind of encoder reads the *market* series.
   The market context is added to every stock's context:
   ``h_multi = h_stock + beta * h_market``. Stocks are thereby described relative
   to the market state they live in.
3. **Data-axis attention (across stocks).** Self-attention across the stocks'
   multi-level contexts learns asymmetric, time-varying correlations: stock A
   can be informative for B without B being informative for A.

    stock windows --feature layer--> attention-LSTM --> context normalisation ┐
    market window --feature layer--> attention-LSTM ----------- x beta -------+--> h_multi
    h_multi (all stocks) --> multi-head self-attention --> tanh(h + MLP(h + attn)) --> Linear

Differences from the paper: the paper classifies up/down; this version regresses
the standardised next-day return like the other models.
"""

from __future__ import annotations

import torch
from torch import nn

from stockml.models.stocknet import StockNet
from stockml.models.layers import flatten_stocks


class AttentionLSTM(nn.Module):
    """Feature layer + LSTM + attention over time, queried by the last hidden state."""

    def __init__(self, n_inputs: int, hidden_size: int):
        super().__init__()
        self.feature_layer = nn.Sequential(nn.Linear(n_inputs, hidden_size), nn.Tanh())
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.last_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, L, inputs) -> context (batch, hidden)."""
        states, _ = self.lstm(self.feature_layer(x))         # (batch, L, H)
        last = states[:, -1:]                                # (batch, 1, H) the "query"
        scores = (states * last).sum(-1)                     # similarity of each day to today
        weights = torch.softmax(scores, dim=1)               # (batch, L)
        self.last_weights = weights.detach()
        return (weights.unsqueeze(-1) * states).sum(1)


class DTML(StockNet):
    def __init__(self, n_features: int, n_market_features: int, n_stocks: int,
                 hidden_size: int = 64, n_heads: int = 4, dropout: float = 0.1,
                 market_weight: float = 0.1, **_):
        super().__init__()
        self.stock_encoder = AttentionLSTM(n_features, hidden_size)
        self.market_encoder = AttentionLSTM(n_market_features, hidden_size)
        # Context normalisation: z-score each context, then a learned scale & shift per stock.
        self.stock_scale = nn.Parameter(torch.ones(n_stocks, hidden_size))
        self.stock_shift = nn.Parameter(torch.zeros(n_stocks, hidden_size))
        self.market_weight = market_weight

        self.attention = nn.MultiheadAttention(hidden_size, n_heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size), nn.ReLU(), nn.Linear(4 * hidden_size, hidden_size)
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)
        self._attention: torch.Tensor | None = None
        self._temporal: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, market: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        per_stock, b, n = flatten_stocks(x)
        context = self.stock_encoder(per_stock).view(b, n, -1)            # (B, N, H)
        self._temporal = self.stock_encoder.last_weights.view(b, n, -1).mean(1)

        # 1) context normalisation
        mean, std = context.mean(-1, keepdim=True), context.std(-1, keepdim=True) + 1e-6
        context = self.stock_scale[:n] * (context - mean) / std + self.stock_shift[:n]

        # 2) multi-level context: add the market context to every stock
        market_context = self.market_encoder(market)                       # (B, H)
        h = context + self.market_weight * market_context.unsqueeze(1)

        # 3) data-axis attention across stocks
        attended, weights = self.attention(h, h, h, key_padding_mask=~mask, need_weights=True)
        self._attention = weights.detach()
        h = torch.tanh(h + self.mlp(h + attended))
        return self.head(self.dropout(h)).squeeze(-1)

    def insight_tensors(self) -> dict[str, torch.Tensor]:
        return {"stock_attention": self._attention, "temporal_attention": self._temporal}
