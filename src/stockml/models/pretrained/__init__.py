"""Zero-shot foundation models used as pretrained baselines.

These models are not trained on your data. For every test day they read each
stock's recent price history and forecast tomorrow's close; the forecast
return is used as the stock's score. See docs/models/pretrained.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stockml.data.dataset import MarketData


def wide_prices(data: MarketData, field: str) -> pd.DataFrame:
    """(date x ticker) table of one price field, aligned with ``data.dates``."""
    table = data.prices.pivot(index="date", columns="ticker", values=field)
    return table.reindex(index=data.dates, columns=data.tickers)


def days_to_score(data: MarketData, split: str, max_days: int | None) -> np.ndarray:
    """Zero-shot models are slow; optionally score only the last ``max_days`` days."""
    days = data.splits[split]
    return days if max_days is None else days[-max_days:]
