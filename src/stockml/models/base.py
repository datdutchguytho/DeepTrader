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
from dataclasses import dataclass, field

import numpy as np

from stockml.data.dataset import MarketData


@dataclass
class Distribution:
    """A forecast of tomorrow's return for every stock on every day of a split.

    Each return is described by a Student-t distribution (a normal distribution with
    adjustable tails): ``loc`` is the centre, ``scale`` the width and ``df`` the
    "degrees of freedom" (small = fat tails; ``inf`` = a normal distribution).
    All arrays have shape (days, N) and are in plain return units (0.01 = 1%).

    ``extras`` holds model-specific arrays, e.g. FactorVAE's factor exposures, which
    the portfolio optimiser can use as a risk model.
    """

    loc: np.ndarray
    scale: np.ndarray
    df: np.ndarray
    extras: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def std(self) -> np.ndarray:
        """Standard deviation (= scale for a normal distribution; larger for fat tails)."""
        df = np.asarray(self.df, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            factor = np.where(np.isinf(df), 1.0, np.sqrt(df / np.maximum(df - 2, 1e-6)))
        return self.scale * factor


class Predictor(ABC):
    """Fit on ``data.splits['train']``, then score every stock on the days of a split."""

    name: str = "predictor"

    @abstractmethod
    def fit(self, data: MarketData, logger) -> None:
        """Train the model. ``logger`` is a ``RunLogger`` for live training curves."""

    @abstractmethod
    def predict(self, data: MarketData, split: str) -> np.ndarray:
        """Return scores of shape (days in split, N). Higher = expected to do better."""

    def predict_distribution(self, data: MarketData, split: str) -> Distribution | None:
        """Optional: a full return distribution per stock and day (see ``Distribution``).
        Called after ``predict`` for the same split. Models that only rank return None."""
        return None

    def prediction_uncertainty(self, data: MarketData, split: str) -> np.ndarray | None:
        """Optional: how unsure the model is about each score, shape (days, N)
        (e.g. the spread of MC-dropout predictions). Called after ``predict``."""
        return None

    def insights(self) -> dict[str, np.ndarray]:
        """Optional extras for the dashboard (attention maps, feature importance...)."""
        return {}
