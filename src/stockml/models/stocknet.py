"""Base class for the PyTorch networks (see ``base.py`` for the general interface)."""

from __future__ import annotations

import torch
from torch import nn


class StockNet(nn.Module):
    """Base class for neural networks that score all stocks of a day at once.

    forward(x, market, mask) -> scores
        x      : (B, N, L, F)  stock features for B days, N stocks, L lookback days
        market : (B, L, M)     market features
        mask   : (B, N)        True for stocks that exist on that day
        scores : (B, N)
    """

    def forward(self, x: torch.Tensor, market: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def insight_tensors(self) -> dict[str, torch.Tensor]:
        """Interpretability tensors from the *last* forward pass, each with a leading
        batch dimension B. The trainer averages them over the test set. Examples:
        ``stock_attention`` (B, N, N), ``temporal_attention`` (B, L), ``feature_gate`` (B, F).
        """
        return {}
