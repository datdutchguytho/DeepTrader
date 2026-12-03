"""Prediction-quality metrics computed day by day across stocks.

We care about *ranking*: on each day, are the stocks with high scores the ones
that do better tomorrow? The standard measures (used by Qlib, MASTER, HIST...):

* **IC** (information coefficient): Pearson correlation between scores and
  next-day returns across stocks, computed per day.
* **Rank IC**: the same with Spearman (rank) correlation; robust to outliers.
* **ICIR**: mean(IC) / std(IC). Like a Sharpe ratio for the signal.
* **t-stat**: mean(IC) / std(IC) * sqrt(days). Above ~2 is unlikely to be luck
  (for a single, pre-registered test - not after trying 50 models).
* **Hit rate**: how often "score above today's median" matches "return above
  today's median".

Typical values for real daily stock data: rank IC of 0.02-0.06 is good.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    denominator = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denominator) if denominator > 0 else np.nan


def daily_ic(scores: np.ndarray, returns: np.ndarray, mask: np.ndarray, dates) -> pd.DataFrame:
    """Per-day IC, rank IC and hit rate. Inputs have shape (days, N)."""
    rows = []
    for day in range(len(scores)):
        valid = mask[day] & np.isfinite(scores[day])
        if valid.sum() < 3:
            continue
        s, r = scores[day, valid], returns[day, valid]
        hit = np.mean((s > np.median(s)) == (r > np.median(r)))
        rows.append({
            "date": dates[day],
            "ic": _pearson(s, r),
            "rank_ic": _pearson(rankdata(s), rankdata(r)),
            "hit_rate": hit,
        })
    return pd.DataFrame(rows).set_index("date")


def summarize_ic(ic: pd.DataFrame) -> dict[str, float]:
    def stats(series: pd.Series, prefix: str) -> dict[str, float]:
        series = series.dropna()
        mean, std = series.mean(), series.std()
        return {
            f"{prefix}": mean,
            f"{prefix}_ir": mean / std if std > 0 else np.nan,
            f"{prefix}_tstat": mean / std * np.sqrt(len(series)) if std > 0 else np.nan,
            f"{prefix}_positive": (series > 0).mean(),
        }

    return {**stats(ic["ic"], "ic"), **stats(ic["rank_ic"], "rank_ic"),
            "hit_rate": ic["hit_rate"].mean(), "n_days": len(ic)}


def per_stock_ic(scores: np.ndarray, returns: np.ndarray, mask: np.ndarray, tickers) -> pd.Series:
    """Correlation over time between each stock's score and its own returns.

    Answers "for which stocks does the model work?". Noisy: one value per stock
    from a single time series.
    """
    values = {}
    for i, ticker in enumerate(tickers):
        valid = mask[:, i] & np.isfinite(scores[:, i])
        values[ticker] = _pearson(scores[valid, i], returns[valid, i]) if valid.sum() > 10 else np.nan
    return pd.Series(values, name="ic")
