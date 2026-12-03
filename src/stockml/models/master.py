"""MASTER: Market-Guided Stock Transformer.

Li, Liu, Shen, Wang, Chen & Huang, "MASTER: Market-Guided Stock Transformer for
Stock Price Forecasting", AAAI 2024. Code: https://github.com/SJTU-DMTai/MASTER

MASTER's observations: (a) correlations between stocks change from day to day
and can involve a lag, and (b) which features matter depends on the market
regime (momentum works in calm trends, fails in sell-offs). Its pipeline:

1. **Market-guided gating.** The current market state m picks feature weights:
   ``alpha = F * softmax(W m / temperature)``, and every stock's features are
   multiplied by alpha. The F factor keeps the average weight at 1.
2. **Intra-stock aggregation.** Self-attention across the L days of each stock
   (with positional encoding), giving one vector per stock per day.
3. **Inter-stock aggregation.** At *every* day of the window, self-attention
   across stocks. Because each day's vector already summarises that stock's
   history, stock A today can draw on what B did several days earlier: a
   "momentary and cross-time" correlation.
4. **Temporal aggregation.** Today's vector queries all L days of the stock
   (``lambda_t = softmax(z_t . W z_L)``) and the weighted sum is decoded to a score.

    features * gate(market) -> Linear + PosEnc -> [attention over time]   (per stock)
                                               -> [attention over stocks] (per day)
                                               -> temporal attention pooling -> Linear
"""

from __future__ import annotations

import torch
from torch import nn

from stockml.models.stocknet import StockNet
from stockml.models.layers import AttentionBlock, PositionalEncoding


class MASTER(StockNet):
    def __init__(self, n_features: int, n_market_features: int, d_model: int = 64,
                 t_heads: int = 4, s_heads: int = 2, dropout: float = 0.3,
                 gate_temperature: float = 5.0, ff_mult: int = 2, **_):
        super().__init__()
        self.n_features = n_features
        self.gate = nn.Linear(n_market_features, n_features)
        self.gate_temperature = gate_temperature

        self.feature_layer = nn.Linear(n_features, d_model)
        self.position = PositionalEncoding(d_model)
        self.intra_stock = AttentionBlock(d_model, t_heads, dropout, ff_mult)
        self.inter_stock = AttentionBlock(d_model, s_heads, dropout, ff_mult)
        self.temporal_query = nn.Linear(d_model, d_model, bias=False)
        self.head = nn.Linear(d_model, 1)
        self._insights: dict[str, torch.Tensor] = {}

    def forward(self, x: torch.Tensor, market: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, l, f = x.shape

        # 1) market-guided gating, using the market state of day t
        gate = f * torch.softmax(self.gate(market[:, -1]) / self.gate_temperature, dim=-1)   # (B, F)
        x = x * gate[:, None, None, :]

        # 2) intra-stock: attention across the L days of each stock
        z = self.position(self.feature_layer(x.reshape(b * n, l, f)))     # (B*N, L, d)
        z = self.intra_stock(z)

        # 3) inter-stock: at each day, attention across stocks
        z = z.view(b, n, l, -1).transpose(1, 2).reshape(b * l, n, -1)      # (B*L, N, d)
        stock_padding = (~mask).repeat_interleave(l, dim=0)                # (B*L, N)
        z = self.inter_stock(z, padding_mask=stock_padding)
        z = z.view(b, l, n, -1).transpose(1, 2)                            # (B, N, L, d)

        # 4) temporal aggregation, queried by the latest day
        query = self.temporal_query(z[:, :, -1:])                          # (B, N, 1, d)
        weights = torch.softmax((z * query).sum(-1), dim=-1)               # (B, N, L)
        pooled = (weights.unsqueeze(-1) * z).sum(2)                        # (B, N, d)

        self._insights = {
            "feature_gate": gate.detach(),
            "temporal_attention": weights.detach().mean(1),
            "stock_attention": self.inter_stock.last_attention.view(b, l, n, n).mean(1),
        }
        return self.head(pooled).squeeze(-1)

    def insight_tensors(self) -> dict[str, torch.Tensor]:
        return self._insights
