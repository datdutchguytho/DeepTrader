"""Simple baselines. Every fancy model has to beat these to be interesting.

* ``random``          - random scores. Its results show what pure luck looks like.
* ``historical_mean`` - rank stocks by their average return in the training period.
                        The cross-sectional version of the "historical average"
                        benchmark from Goyal & Welch (2008).
* ``momentum``        - stocks that went up over the last 20 days keep going up
                        (Jegadeesh & Titman, 1993; here at a short horizon).
* ``reversal``        - stocks that went up over the last 5 days fall back
                        (Jegadeesh, 1990; Lehmann, 1990). Fischer & Krauss (2018)
                        found their LSTM largely re-discovered this rule.
"""

from __future__ import annotations

import numpy as np

from stockml.data.dataset import MarketData
from stockml.models.base import Predictor


class RandomScores(Predictor):
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def fit(self, data, logger) -> None:
        pass

    def predict(self, data: MarketData, split: str) -> np.ndarray:
        return self.rng.standard_normal((len(data.splits[split]), data.n_stocks))


class HistoricalMean(Predictor):
    name = "historical_mean"

    def fit(self, data: MarketData, logger) -> None:
        days = data.splits["train"]
        returns = np.where(data.mask[days], data.label_raw[days], np.nan)
        self.mean_return = np.nan_to_num(np.nanmean(returns, axis=0))

    def predict(self, data: MarketData, split: str) -> np.ndarray:
        return np.tile(self.mean_return, (len(data.splits[split]), 1))


class FeatureRule(Predictor):
    """Score = sign * one feature on day t (no fitting needed)."""

    def __init__(self, feature: str, sign: float):
        self.feature, self.sign = feature, sign

    def fit(self, data, logger) -> None:
        pass

    def predict(self, data: MarketData, split: str) -> np.ndarray:
        column = data.stock_feature_names.index(self.feature)
        return self.sign * data.stock_features[data.splits[split], :, column]


class Momentum(FeatureRule):
    name = "momentum"

    def __init__(self, feature: str = "ret_20"):
        super().__init__(feature, sign=+1.0)


class ShortTermReversal(FeatureRule):
    name = "reversal"

    def __init__(self, feature: str = "ret_5"):
        super().__init__(feature, sign=-1.0)
