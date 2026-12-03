"""A GRU that forecasts a Student-t distribution of tomorrow's return (DeepAR-style).

DeepAR (Salinas, Flunkert, Gasthaus & Januschowski, "DeepAR: Probabilistic forecasting
with autoregressive recurrent networks", International Journal of Forecasting 2020)
showed a simple recipe: run a recurrent network over the history and let its output
layer produce the *parameters of a distribution* instead of a single number. Training
maximises the likelihood of what actually happened.

Here, per stock (shared weights, like the plain GRU):

    [stock features ; market features] for the last L days
        -> GRU -> hidden state h
        -> loc   = Linear(h)                         expected return (in volatility units)
        -> scale = softplus(Linear(h))               how wide the distribution is
        -> df    = 2 + softplus(Linear(h))           how fat the tails are (small = fat)

Everything is in "volatility units" (tomorrow's return divided by the stock's 20-day
volatility, see ``DistributionNet``), so ``scale`` = 1 means "like the last 20 days",
and the network only has to learn when tomorrow will be calmer or wilder than that.
The market features (market volatility at several horizons) let it react to the whole
market getting nervous.

Differences from DeepAR: one-step-ahead forecasts instead of sampled multi-step paths,
Student-t instead of Gaussian/negative-binomial outputs, and the volatility scaling
replaces DeepAR's per-series mean scaling.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from stockml.models.layers import flatten_stocks
from stockml.models.stocknet import DistributionNet


class StudentTGRU(DistributionNet):
    def __init__(self, n_features: int, n_market_features: int, hidden_size: int = 32,
                 dropout: float = 0.1, min_df: float = 2.5, num_layers: int = 1, **_):
        super().__init__()
        self.gru = nn.GRU(n_features + n_market_features, hidden_size, num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.loc_head = nn.Linear(hidden_size, 1)
        self.scale_head = nn.Linear(hidden_size, 1)
        self.df_head = nn.Linear(hidden_size, 1)
        self.min_df = min_df
        # Start near "tomorrow is like the last 20 days": scale ~ 1 and moderately fat tails.
        nn.init.constant_(self.scale_head.bias, 0.55)   # softplus(0.55) ~ 1.0
        nn.init.constant_(self.df_head.bias, 1.5)       # df ~ 4.2

    def scaled_distribution(self, x: torch.Tensor, market: torch.Tensor, mask: torch.Tensor):
        b, n, length, _ = x.shape
        market_per_stock = market.unsqueeze(1).expand(b, n, length, market.shape[-1])
        per_stock, _, _ = flatten_stocks(torch.cat([x, market_per_stock], dim=-1))  # (B*N, L, F+M)
        outputs, _ = self.gru(per_stock)
        h = self.dropout(outputs[:, -1])
        # The expected return is tiny compared with the spread: shrink its initial size.
        loc = 0.1 * self.loc_head(h).view(b, n)
        scale = F.softplus(self.scale_head(h)).view(b, n) + 1e-3
        df = self.min_df + F.softplus(self.df_head(h)).view(b, n)
        return loc, scale, df
