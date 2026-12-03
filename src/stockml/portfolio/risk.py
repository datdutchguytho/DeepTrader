"""Risk models: how much each stock moves, and how stocks move *together*.

The optimiser needs the covariance matrix of tomorrow's returns. With 1000 stocks that
matrix has half a million entries, far too many to estimate from a few years of data
directly. Both risk models here use the standard fix, a **factor model**::

    covariance = X X' + diag(idio)

``X`` (stocks x k) holds each stock's exposure to k common factors (in return units)
and ``idio`` each stock's own, unshared variance. k is small (~10), so the estimate is
stable, and the optimiser works with ``X' w`` (k numbers) instead of the full matrix.

* **PCA** (statistical factors): take the last ``window`` days of returns, divide each
  stock's returns by its volatility, and find the k directions in which stocks move
  together most (principal components of the correlation matrix). The first is almost
  always "the market"; the next ones are usually sectors or styles. The correlation
  structure is then scaled by each stock's volatility (realised, or a model forecast
  such as GARCH).
* **FactorVAE**: the model's own learned factors and their predicted uncertainty for
  that day (``factor_exposure`` and ``idio_var`` saved by the model).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class RiskModel:
    tickers: list[str]
    exposures: np.ndarray   # (n, k)
    idio: np.ndarray        # (n,)

    def variance(self, weights: np.ndarray) -> float:
        factor_part = self.exposures.T @ weights
        return float(factor_part @ factor_part + np.sum(self.idio * weights ** 2))


def pca_risk(returns: pd.DataFrame, date, tickers: list[str], vol: pd.Series, n_factors: int = 10,
             window: int = 250) -> RiskModel:
    """Statistical factor model from the ``window`` days of returns up to and including ``date``."""
    history = returns.loc[:date, tickers].tail(window)
    std = history.std().replace(0, np.nan)
    z = (history - history.mean()) / std
    z = z.fillna(0.0).to_numpy()                          # missing days count as "no move"
    days = max(len(z), 2)
    k = int(min(n_factors, days - 1, len(tickers) - 1))
    if k < 1:
        return RiskModel(tickers, np.zeros((len(tickers), 1)), vol.to_numpy() ** 2)

    # z / sqrt(days) = U S V'  ->  correlation ~ V S^2 V'; the top k components are the factors
    _, s, vt = np.linalg.svd(z / np.sqrt(days - 1), full_matrices=False)
    loadings = vt[:k].T * s[:k]                           # (n, k) in correlation units
    residual = np.clip(1.0 - (loadings ** 2).sum(axis=1), 0.05, None)  # keep some own risk

    sigma = vol.to_numpy()
    return RiskModel(tickers, exposures=loadings * sigma[:, None], idio=residual * sigma ** 2)


class FactorVAERisk:
    """Reads FactorVAE's saved factor exposures for each day."""

    def __init__(self, exp_dir: Path, split: str, model: str = "factorvae"):
        path = exp_dir / model / f"{split}_risk_extras.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: train the '{model}' model in this experiment first.")
        arrays = np.load(path, allow_pickle=False)
        self.dates = pd.to_datetime(arrays["dates"])
        self.position = {name: i for i, name in enumerate(arrays["tickers"].tolist())}
        self.exposure = arrays["factor_exposure"]   # (days, N, k)
        self.idio_var = arrays["idio_var"]          # (days, N)
        self.day = {date: i for i, date in enumerate(self.dates)}

    def __call__(self, date, tickers: list[str]) -> RiskModel:
        t = self.day[pd.Timestamp(date)]
        columns = [self.position[ticker] for ticker in tickers]
        return RiskModel(tickers, self.exposure[t, columns].astype(float), self.idio_var[t, columns].astype(float))
