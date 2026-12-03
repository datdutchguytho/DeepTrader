"""The two interfaces every model implements.

``Predictor`` is what the experiment runner talks to. Anything that can be
fitted on the training days and then score each stock on a given day is a
Predictor: a hand-written rule, LightGBM, a zero-shot foundation model, or a
neural network.

``StockNet`` is the extra contract for PyTorch networks. A StockNet only has to
define ``forward``; training, early stopping and logging are shared and live in
``training/trainer.py`` (wrapped by ``NeuralPredictor`` in ``registry.py``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch
from torch import nn

from stockml.data.dataset import MarketData


class Predictor(ABC):
    """Fit on ``data.splits['train']``, then score every stock on the days of a split."""

    name: str = "predictor"

    @abstractmethod
    def fit(self, data: MarketData, logger) -> None:
        """Train the model. ``logger`` is a ``RunLogger`` for live training curves."""

    @abstractmethod
    def predict(self, data: MarketData, split: str) -> np.ndarray:
        """Return scores of shape (days in split, N). Higher = expected to do better."""

    def insights(self) -> dict[str, np.ndarray]:
        """Optional extras for the dashboard (attention maps, feature importance...)."""
        return {}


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
