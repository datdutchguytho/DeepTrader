"""Turn raw prices into model inputs and prediction targets.

**The golden rule: a feature for day t may only use prices up to and including
the close of day t.** The label for day t is the return from close t to close
t+1, i.e. something that is only known tomorrow. ``tests/test_no_leakage.py``
checks this rule automatically.

Stock features are standardised *cross-sectionally*: on each day we subtract the
average over all stocks and divide by their spread. This removes the market-wide
move from every feature, so models focus on which stocks do better than others
(the part that is predictable). Market-wide information is kept separately in
``market_features`` for the models that use it (MASTER, DTML).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Name -> one-line description. Shown in the dashboard.
STOCK_FEATURES = {
    "ret_1": "log return over the last day",
    "ret_5": "log return over the last 5 days",
    "ret_20": "log return over the last 20 days",
    "ret_60": "log return over the last 60 days",
    "vol_20": "std of daily returns over 20 days",
    "range_hl": "log(high / low) today: intraday range",
    "ret_oc": "log(close / open) today: intraday move",
    "volume_z": "today's log volume vs its 20-day mean, in std units",
    "ma_gap_20": "close / 20-day moving average - 1",
}

MARKET_FEATURES = {
    "mkt_ret_1": "equal-weight market return over 1 day",
    "mkt_ret_5": "equal-weight market return over 5 days",
    "mkt_ret_20": "equal-weight market return over 20 days",
    "mkt_vol_5": "market volatility over 5 days",
    "mkt_vol_20": "market volatility over 20 days",
    "mkt_vol_60": "market volatility over 60 days",
    "mkt_dispersion": "cross-sectional std of today's stock returns",
}


def to_wide(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Long (date, ticker) rows -> one (date x ticker) table per price field."""
    return {
        col: prices.pivot(index="date", columns="ticker", values=col).sort_index()
        for col in ["open", "high", "low", "close", "volume"]
    }


def stock_features(wide: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Per-stock features, each a (date x ticker) table. Only uses data up to day t."""
    close, open_, high, low = wide["close"], wide["open"], wide["high"], wide["low"]
    log_close = np.log(close)
    ret_1 = log_close.diff()
    log_volume = np.log(wide["volume"].replace(0, np.nan))

    return {
        "ret_1": ret_1,
        "ret_5": log_close.diff(5),
        "ret_20": log_close.diff(20),
        "ret_60": log_close.diff(60),
        "vol_20": ret_1.rolling(20).std(),
        "range_hl": np.log(high / low),
        "ret_oc": np.log(close / open_),
        "volume_z": (log_volume - log_volume.rolling(20).mean()) / log_volume.rolling(20).std(),
        "ma_gap_20": close / close.rolling(20).mean() - 1,
    }


def market_features(wide: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Market-wide features, one row per date. Only uses data up to day t."""
    ret_1 = np.log(wide["close"]).diff()
    market = ret_1.mean(axis=1)  # equal-weighted market return
    return pd.DataFrame({
        "mkt_ret_1": market,
        "mkt_ret_5": market.rolling(5).sum(),
        "mkt_ret_20": market.rolling(20).sum(),
        "mkt_vol_5": market.rolling(5).std(),
        "mkt_vol_20": market.rolling(20).std(),
        "mkt_vol_60": market.rolling(60).std(),
        "mkt_dispersion": ret_1.std(axis=1),
    })


def next_day_return(wide: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The label: simple return from close t to close t+1 (NaN on the last day)."""
    close = wide["close"]
    return close.shift(-1) / close - 1


def cross_sectional_zscore(values: np.ndarray, clip: float = 5.0) -> np.ndarray:
    """Standardise each day across stocks. ``values`` has shape (days, stocks, ...)."""
    mean = np.nanmean(values, axis=1, keepdims=True)
    std = np.nanstd(values, axis=1, keepdims=True)
    z = (values - mean) / np.where(std > 1e-12, std, np.nan)
    return np.clip(z, -clip, clip)
