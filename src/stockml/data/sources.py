"""Load daily OHLCV prices for an experiment.

All sources return the same *long* format, one row per (date, ticker)::

    date | ticker | open | high | low | close | volume

Sources (``data.source`` in a config):

* ``dataset``   - a dataset saved with the Data page or ``python -m stockml.data.datasets``
                  (the usual choice: download once, train many times);
* ``synthetic`` - a synthetic market generated from ``data.synthetic`` settings;
* ``csv``       - your own CSV file.
"""

from __future__ import annotations

import pandas as pd

from stockml.config import DataConfig
from stockml.data.synthetic import make_synthetic_market

PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]


def load_prices(cfg: DataConfig) -> tuple[pd.DataFrame, dict]:
    """Return (long price frame, metadata). Metadata holds ground truth for synthetic data."""
    if cfg.source == "dataset":
        from stockml.data.datasets import load_dataset
        if not cfg.dataset:
            raise ValueError("data.dataset must name a saved dataset when data.source is 'dataset'")
        return load_dataset(cfg.dataset)
    if cfg.source == "synthetic":
        return make_synthetic_market(cfg.synthetic)
    if cfg.source == "csv":
        if not cfg.csv_path:
            raise ValueError("data.csv_path must be set when data.source is 'csv'")
        return clean_prices(pd.read_csv(cfg.csv_path, parse_dates=["date"])), {}
    raise ValueError(f"Unknown data source '{cfg.source}' (use dataset, synthetic or csv)")


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Lower-case columns, check they are all there, drop empty rows, sort."""
    prices = prices.copy()
    prices.columns = [str(c).lower() for c in prices.columns]
    missing = {"date", "ticker", *PRICE_COLUMNS} - set(prices.columns)
    if missing:
        raise ValueError(f"Price data is missing columns: {sorted(missing)}")
    prices = prices[["date", "ticker", *PRICE_COLUMNS]]
    prices["date"] = pd.to_datetime(prices["date"]).dt.tz_localize(None)
    prices = prices.dropna(subset=["close"])
    prices = prices[prices["close"] > 0]
    return prices.sort_values(["date", "ticker"]).reset_index(drop=True)
