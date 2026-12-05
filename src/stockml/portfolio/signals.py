"""From model scores to expected returns.

1. **Standardise** each model's scores every day: rank the stocks and rescale the ranks
   to mean 0, standard deviation 1. Ranks ignore the models' different units and
   outliers, so the scores of different models can be averaged.
2. **Confidence** (optional): when a model saved the spread of its MC-dropout predictions
   (``score_std``), a stock whose score the model is unsure about is shrunk towards 0:
   ``z * 1 / (1 + (spread / typical score difference)^2)``.
3. **Blend**: average the standardised scores of all chosen models.
4. **Smooth** (optional): an exponential average over past days. Daily signals jump
   around a lot; a smoother signal trades less, which often matters more than a slightly
   better forecast.
5. **Expected return**: Grinold's rule of thumb ("The Fundamental Law of Active
   Management", Grinold & Kahn, *Active Portfolio Management*, 1999)::

       alpha = IC x volatility x z

   A score is only a ranking. If the signal's correlation with returns is IC = 0.03, a
   stock one standard deviation above average is expected to beat the average by
   0.03 of its own volatility. This turns ranks into returns in the same units as risk
   and costs, so the optimiser can weigh them against each other.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_predictions(exp_dir: Path, model: str) -> pd.DataFrame:
    return pd.read_parquet(exp_dir / model / "predictions.parquet")


def rank_zscore(wide: pd.DataFrame) -> pd.DataFrame:
    """Per day (row): ranks rescaled to mean 0 and standard deviation 1."""
    ranks = wide.rank(axis=1)
    return ranks.sub(ranks.mean(axis=1), axis=0).div(ranks.std(axis=1), axis=0)


def weighted_mean(parts: list[pd.DataFrame], weights: list[float]) -> pd.DataFrame:
    """Weighted average of (date x ticker) tables; where a table is missing, the others share."""
    # Same days and stocks first: otherwise adding tables with different dates (a model that
    # forecast only part of the period, like Chronos with max_days) gives NaN on every day
    # that one of them lacks, instead of the others sharing.
    index = parts[0].index
    columns = parts[0].columns
    for part in parts[1:]:
        index, columns = index.union(part.index), columns.union(part.columns)
    parts = [part.reindex(index=index, columns=columns) for part in parts]
    total = sum(p.fillna(0) * w for p, w in zip(parts, weights))
    present = sum(p.notna().astype(float) * w for p, w in zip(parts, weights))
    exists = sum(p.notna().astype(int) for p in parts) > 0
    return (total / present.where(present > 0)).where(exists)


def blended_signal(exp_dir: Path, models: list[str], split: str, confidence: bool = False,
                   halflife: float = 0.0, weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Standardised, optionally confidence-weighted and smoothed average of the models' scores.

    ``weights`` (model -> weight, e.g. from ``selection.ic_weights``) instead of equal weights.
    Returns a (date x ticker) table for the days of ``split``.
    """
    parts = []
    for model in models:
        frame = load_predictions(exp_dir, model)
        frame = frame[frame["split"] == split]
        scores = frame.pivot(index="date", columns="ticker", values="score")
        z = rank_zscore(scores)
        if confidence and "score_std" in frame:
            spread = frame.pivot(index="date", columns="ticker", values="score_std")
            typical = scores.std(axis=1)
            z = z / (1 + spread.div(typical, axis=0) ** 2)
        parts.append(z)
    signal = weighted_mean(parts, [(weights or {}).get(m, 1.0) for m in models])
    exists = signal.notna()

    if halflife > 0:
        signal = signal.ewm(halflife=halflife, ignore_na=True).mean().where(exists)
    return rank_zscore(signal)


def labels(exp_dir: Path, model: str, split: str) -> pd.DataFrame:
    """Realised next-day returns (date x ticker) for the days of ``split``."""
    frame = load_predictions(exp_dir, model)
    frame = frame[frame["split"] == split]
    return frame.pivot(index="date", columns="ticker", values="label")


def rank_ic(signal: pd.DataFrame, returns: pd.DataFrame) -> float:
    """Average daily rank correlation between a signal and the next-day returns."""
    common = signal.index.intersection(returns.index)
    values = [signal.loc[d].corr(returns.loc[d], method="spearman") for d in common]
    values = [v for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


def realized_volatility(exp_dir: Path, window: int = 60) -> pd.DataFrame:
    """Each stock's daily volatility over the last ``window`` days (date x ticker), known at the close."""
    prices = pd.read_parquet(exp_dir / "prices.parquet")
    close = prices.pivot(index="date", columns="ticker", values="close").sort_index()
    return close.pct_change(fill_method=None).rolling(window, min_periods=window // 2).std()


def model_volatility(exp_dir: Path, model: str, split: str) -> pd.DataFrame:
    """Forecast standard deviation of a distribution model (date x ticker)."""
    frame = pd.read_parquet(exp_dir / model / f"{split}_distribution.parquet")
    df = frame["df"].astype(float)
    factor = np.sqrt(np.where(np.isfinite(df) & (df > 2), df / (df - 2), 1.0))
    frame["std"] = frame["scale"] * factor
    return frame.pivot(index="date", columns="ticker", values="std")
