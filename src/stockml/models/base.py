"""The interface every model implements (``StockNet`` for neural networks is in ``stocknet.py``).

This module must not import PyTorch: LightGBM runs in a process without it (on
macOS, PyTorch and LightGBM ship different OpenMP runtimes that crash when loaded
together).

The two interfaces:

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
