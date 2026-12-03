"""The ``MarketData`` container and the PyTorch dataset that feeds the models.

Shapes used everywhere in this project::

    T = number of trading days       N = number of stocks
    L = lookback window (days)       F = stock features    M = market features

    stock_features : (T, N, F)   cross-sectionally standardised, NaN -> 0
    market_features: (T, M)      standardised with *training-period* statistics
    label_raw      : (T, N)      next-day return (for backtests)
    label          : (T, N)      cross-sectionally standardised next-day return (training target)
    mask           : (T, N)      True where the stock trades and has a label
    stock_vol      : (T, N)      each stock's recent daily volatility (20-day std of returns up
                                 to day t); the distribution models predict relative to it

This module does not import PyTorch (the torch ``DailyDataset`` lives in
``training/trainer.py``), so LightGBM can run without loading it.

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
    stock_vol: np.ndarray | None = None      # (T, N) recent volatility, known at the close of day t
    feature_mask: np.ndarray | None = None   # (T, N) True where the stock has features (label or not)
    market_raw: np.ndarray | None = None     # market features before standardising (walk-forward refits)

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
            "vol": self.stock_vol[t],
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
    if cfg.feature_set == "extended":
        feature_tables.update(feat.extended_stock_features(wide, cfg.peer_groups))
    elif cfg.feature_set != "basic":
        raise ValueError(f"feature_set must be basic or extended, not {cfg.feature_set!r}")
    stock_x = np.stack([table.to_numpy(dtype=float) for table in feature_tables.values()], axis=-1)
    stock_x[~np.isfinite(stock_x)] = np.nan  # e.g. volume_z when volume never changes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN days at the start
        stock_x = feat.cross_sectional_zscore(stock_x)

    # --- labels ----------------------------------------------------------------------
    label_raw = feat.next_day_return(wide).to_numpy()
    # Only the basic features decide whether a stock can be used that day; a missing extended
    # one (e.g. a year of history not yet available) becomes 0 = the day's average.
    has_features = ~np.isnan(stock_x[..., :len(feat.STOCK_FEATURES)]).any(axis=-1)
    mask = has_features & ~np.isnan(label_raw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        label = feat.cross_sectional_zscore(np.where(mask, label_raw, np.nan)[..., None], clip=3.0)[..., 0]

    market = feat.market_features(wide)
    if cfg.feature_set == "extended":
        market = pd.concat([market, feat.regime_features(wide)], axis=1)
    stock_vol = recent_volatility(wide["close"])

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
        stock_vol=stock_vol,
        feature_mask=has_features,
    )
    data.splits = make_splits(data, cfg)
    _standardise_market_features(data)
    return data


def recent_volatility(close: pd.DataFrame, window: int = 20, floor: float = 0.002) -> np.ndarray:
    """Standard deviation of each stock's daily returns over the last ``window`` days.

    Missing values (new listings) are filled with that day's median across stocks;
    a floor avoids dividing by ~0 for stocks that barely moved.
    """
    returns = close.pct_change(fill_method=None)
    vol = returns.rolling(window, min_periods=window // 2).std()
    vol = vol.apply(lambda row: row.fillna(row.median()), axis=1)
    vol = vol.fillna(vol.stack().median() if vol.notna().any().any() else 0.01)
    return np.maximum(vol.to_numpy(), floor).astype(np.float32)


def usable_days(data: MarketData) -> np.ndarray:
    """Days with a full lookback window with features (60 days are needed for the slowest
    feature) and at least two stocks with a label."""
    warmup = 60 + data.lookback
    return np.where((data.mask.sum(axis=1) >= 2) & (np.arange(len(data.dates)) >= warmup))[0]


def make_splits(data: MarketData, cfg: DataConfig) -> dict[str, np.ndarray]:
    """Chronological train / valid / test split with an embargo between them (see usable_days)."""
    usable = usable_days(data)
    if len(usable) < 50:
        raise ValueError("Not enough usable days. Use a longer date range or a shorter lookback.")

    if cfg.train_end and cfg.valid_end:
        train_end = np.searchsorted(data.dates[usable], pd.Timestamp(cfg.train_end), side="right")
        valid_end = np.searchsorted(data.dates[usable], pd.Timestamp(cfg.valid_end), side="right")
    else:
        train_end = int(len(usable) * cfg.train_frac)
        valid_end = int(len(usable) * (cfg.train_frac + cfg.valid_frac))

    gap = cfg.embargo_days
    splits = {
        "train": usable[: max(train_end - gap, 1)],
        "valid": usable[train_end: max(valid_end - gap, train_end + 1)],
        "test": usable[valid_end:],
    }
    # "live": the newest day(s), which have features but no next-day return yet. The models
    # forecast them (for the Optimiser page) but they cannot be scored.
    if data.feature_mask is not None:
        after = np.arange(usable[-1] + 1, len(data.dates))
        live = after[data.feature_mask[after].sum(axis=1) >= 2]
        if len(live):
            splits["live"] = live
    return splits


def live_view(data: MarketData) -> MarketData:
    """The same data, but stocks on the live day(s) count as present although they have no label."""
    from dataclasses import replace
    mask = data.mask.copy()
    live = data.splits.get("live", np.array([], dtype=int))
    mask[live] = data.feature_mask[live]
    return replace(data, mask=mask)


def _standardise_market_features(data: MarketData) -> None:
    """Z-score market features using statistics from the training period only."""
    if data.market_raw is None:
        data.market_raw = data.market_features
    train = data.market_raw[data.splits["train"]]
    mean, std = np.nanmean(train, axis=0), np.nanstd(train, axis=0)
    z = (data.market_raw - mean) / np.where(std > 1e-12, std, 1.0)
    data.market_features = np.nan_to_num(np.clip(z, -5, 5)).astype(np.float32)
