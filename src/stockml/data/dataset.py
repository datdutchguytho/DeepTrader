"""The ``MarketData`` container and the PyTorch dataset that feeds the models.

Shapes used everywhere in this project::

    T = number of trading days       N = number of stocks
    L = lookback window (days)       F = stock features    M = market features

    stock_features : (T, N, F)   cross-sectionally standardised, NaN -> 0
    market_features: (T, M)      standardised with *training-period* statistics
    label_raw      : (T, N)      next-day return (for backtests)
    label          : (T, N)      cross-sectionally standardised next-day return (training target)
    mask           : (T, N)      True where the stock trades and has a label

One training sample = one trading day t with **all** stocks:

    x      : (N, L, F)  features of days t-L+1 ... t
    market : (L, M)
    y      : (N,)       label of day t (return from t to t+1)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from stockml.config import DataConfig
from stockml.data import features as feat
from stockml.data.sources import load_prices


@dataclass
class MarketData:
    dates: pd.DatetimeIndex
    tickers: list[str]
    stock_features: np.ndarray
    stock_feature_names: list[str]
    market_features: np.ndarray
    market_feature_names: list[str]
    label_raw: np.ndarray
    label: np.ndarray
    mask: np.ndarray
    lookback: int
    # Indices into ``dates`` of the days that belong to each split.
    splits: dict[str, np.ndarray] = field(default_factory=dict)
    prices: pd.DataFrame | None = None       # long OHLCV frame (for the dashboard / pretrained models)
    metadata: dict = field(default_factory=dict)

    @property
    def n_stocks(self) -> int:
        return len(self.tickers)

    def window(self, t: int) -> dict[str, np.ndarray]:
        """The model input for day index ``t`` (see module docstring for shapes)."""
        start = t - self.lookback + 1
        x = self.stock_features[start: t + 1]            # (L, N, F)
        return {
            "x": np.transpose(x, (1, 0, 2)),             # (N, L, F)
            "market": self.market_features[start: t + 1],  # (L, M)
            "y": self.label[t],
            "y_raw": self.label_raw[t],
            "mask": self.mask[t],
        }

    def split_dates(self, split: str) -> pd.DatetimeIndex:
        return self.dates[self.splits[split]]


def build_market_data(cfg: DataConfig) -> MarketData:
    """Load prices, compute features and labels, and split the days chronologically."""
    prices, metadata = load_prices(cfg)
    wide = feat.to_wide(prices)
    dates, tickers = wide["close"].index, list(wide["close"].columns)

    # --- stock features: (T, N, F), standardised across stocks each day -----------
    feature_tables = feat.stock_features(wide)
    stock_x = np.stack([table.to_numpy(dtype=float) for table in feature_tables.values()], axis=-1)
    stock_x[~np.isfinite(stock_x)] = np.nan  # e.g. volume_z when volume never changes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN days at the start
        stock_x = feat.cross_sectional_zscore(stock_x)

    # --- labels ----------------------------------------------------------------------
    label_raw = feat.next_day_return(wide).to_numpy()
    has_features = ~np.isnan(stock_x).any(axis=-1)
    mask = has_features & ~np.isnan(label_raw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        label = feat.cross_sectional_zscore(np.where(mask, label_raw, np.nan)[..., None], clip=3.0)[..., 0]

    market = feat.market_features(wide)

    data = MarketData(
        dates=dates,
        tickers=tickers,
        stock_features=np.nan_to_num(stock_x).astype(np.float32),
        stock_feature_names=list(feature_tables),
        market_features=market.to_numpy(),
        market_feature_names=list(market.columns),
        label_raw=np.nan_to_num(label_raw).astype(np.float32),
        label=np.nan_to_num(label).astype(np.float32),
        mask=mask,
        lookback=cfg.lookback,
        prices=prices,
        metadata=metadata,
    )
    data.splits = make_splits(data, cfg)
    _standardise_market_features(data)
    return data


def make_splits(data: MarketData, cfg: DataConfig) -> dict[str, np.ndarray]:
    """Chronological train / valid / test split with an embargo between them.

    A day is usable when it has a full lookback window with features (60 days are
    needed for the slowest feature) and at least two stocks with a label.
    """
    warmup = 60 + data.lookback
    usable = np.where((data.mask.sum(axis=1) >= 2) & (np.arange(len(data.dates)) >= warmup))[0]
    if len(usable) < 50:
        raise ValueError("Not enough usable days. Use a longer date range or a shorter lookback.")

    if cfg.train_end and cfg.valid_end:
        train_end = np.searchsorted(data.dates[usable], pd.Timestamp(cfg.train_end), side="right")
        valid_end = np.searchsorted(data.dates[usable], pd.Timestamp(cfg.valid_end), side="right")
    else:
        train_end = int(len(usable) * cfg.train_frac)
        valid_end = int(len(usable) * (cfg.train_frac + cfg.valid_frac))

    gap = cfg.embargo_days
    return {
        "train": usable[: max(train_end - gap, 1)],
        "valid": usable[train_end: max(valid_end - gap, train_end + 1)],
        "test": usable[valid_end:],
    }


def _standardise_market_features(data: MarketData) -> None:
    """Z-score market features using statistics from the training period only."""
    train = data.market_features[data.splits["train"]]
    mean, std = np.nanmean(train, axis=0), np.nanstd(train, axis=0)
    z = (data.market_features - mean) / np.where(std > 1e-12, std, 1.0)
    data.market_features = np.nan_to_num(np.clip(z, -5, 5)).astype(np.float32)


class DailyDataset(Dataset):
    """PyTorch view of ``MarketData``: item k is the full cross-section of one day."""

    def __init__(self, data: MarketData, split: str):
        self.data = data
        self.day_indices = data.splits[split]

    def __len__(self) -> int:
        return len(self.day_indices)

    def __getitem__(self, k: int) -> dict[str, torch.Tensor]:
        t = int(self.day_indices[k])
        sample = {name: torch.as_tensor(value) for name, value in self.data.window(t).items()}
        sample["day"] = torch.tensor(t)
        return sample
