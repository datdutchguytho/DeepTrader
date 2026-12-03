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


# ``feature_set: extended`` adds these (each well documented in the literature) ...
EXTENDED_STOCK_FEATURES = {
    "mom_12_1": "return over the last 12 months, skipping the last month (Jegadeesh & Titman momentum)",
    "high_52w": "close / highest close of the last 252 days - 1 (George & Hwang: near the high = keeps rising)",
    "max_ret_20": "largest daily return of the last 20 days (Bali et al.: lottery-like stocks do worse)",
    "beta_60": "sensitivity to the market over 60 days",
    "idio_vol_60": "volatility not explained by the market, 60 days (Ang et al.: high = lower returns)",
    "illiq_20": "Amihud illiquidity: |return| per traded money, 20-day mean, log",
    "peer_ret_20": "20-day return of the stock's peer group (industry momentum, Moskowitz & Grinblatt)",
    "rel_ret_5": "5-day return minus its peer group's (reversal within the group)",
    "rel_ret_20": "20-day return minus its peer group's",
}
# ... and these market-regime features (one value per day)
REGIME_FEATURES = {
    "mkt_drawdown": "market's distance below its 252-day high (bear markets)",
    "mkt_trend": "market above (+) or below (-) its 200-day average, in %",
    "mkt_vol_ratio": "20-day vs 120-day market volatility: >1 = turbulence rising",
    "mkt_corr": "how much stocks move together (market variance / average stock variance, 20 days)",
    "mkt_breadth": "share of stocks above their 50-day average",
}
FEATURE_SETS = {"basic": "9 price features + 7 market features",
                "extended": "basic + momentum, 52-week high, lottery, beta, idiosyncratic risk, illiquidity, "
                            "peer groups (learned sectors) and market regime: 18 + 12 features"}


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


# ------------------------------------------------------------- extended set --

def peer_groups(returns: pd.DataFrame, n_groups: int = 10, window: int = 250, every: int = 63,
                n_components: int = 8, seed: int = 0) -> pd.DataFrame:
    """Learned sectors: stocks that move together, from the last ``window`` days only.

    Every ``every`` days the correlations of the trailing window are reduced to their main
    components (PCA) and the stocks clustered (k-means); each day uses the latest grouping
    made *before or on* it, so no future returns are used. Group numbers are arbitrary and may
    change between regroupings: features only compare a stock with its current group.
    Returns a (date x ticker) table of group numbers (NaN until there is enough history).
    """
    from sklearn.cluster import KMeans

    groups = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    k = int(min(n_groups, max(returns.shape[1] // 3, 1)))
    last = None
    for i in range(min(window, len(returns)) - 1, len(returns), every):
        past = returns.iloc[max(0, i + 1 - window): i + 1]
        usable = past.columns[past.notna().mean() > 0.8]
        if len(usable) >= max(2 * k, 4):
            z = (past[usable] - past[usable].mean()) / past[usable].std().replace(0, np.nan)
            corr = np.nan_to_num(z.fillna(0).T @ z.fillna(0) / max(len(z) - 1, 1))
            values, vectors = np.linalg.eigh(corr)
            keep = min(n_components, len(usable) - 1)
            loadings = vectors[:, -keep:] * np.sqrt(np.maximum(values[-keep:], 0))
            labels = KMeans(k, n_init=4, random_state=seed).fit_predict(loadings)
            last = pd.Series(labels, index=usable)
        if last is not None:
            groups.iloc[i: i + every] = last.reindex(returns.columns).to_numpy()
    return groups


def _group_mean(values: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Each stock's group average of ``values`` on the same day."""
    long = pd.DataFrame({"v": values.stack(future_stack=True), "g": groups.stack(future_stack=True)}).dropna()
    mean = long.groupby([long.index.get_level_values(0), "g"])["v"].transform("mean")
    return mean.unstack().reindex(index=values.index, columns=values.columns)


def extended_stock_features(wide: dict[str, pd.DataFrame], n_groups: int = 10) -> dict[str, pd.DataFrame]:
    """The extended per-stock features (see ``EXTENDED_STOCK_FEATURES``). Only data up to day t."""
    close, volume = wide["close"], wide["volume"]
    log_close = np.log(close)
    ret = close.pct_change(fill_method=None)
    market = ret.mean(axis=1)
    m_var = market.rolling(60, min_periods=40).var()
    beta = ret.rolling(60, min_periods=40).cov(market).div(m_var, axis=0)
    resid = ret - beta.mul(market, axis=0)
    dollar = (close * volume).replace(0, np.nan)
    groups = peer_groups(ret, n_groups)
    ret_5, ret_20 = log_close.diff(5), log_close.diff(20)
    peer_5, peer_20 = _group_mean(ret_5, groups), _group_mean(ret_20, groups)
    return {
        "mom_12_1": log_close.shift(21) - log_close.shift(252),
        "high_52w": close / close.rolling(252, min_periods=120).max() - 1,
        "max_ret_20": ret.rolling(20).max(),
        "beta_60": beta,
        "idio_vol_60": resid.rolling(60, min_periods=40).std(),
        "illiq_20": np.log((ret.abs() / dollar).rolling(20).mean() * 1e6 + 1e-12),
        "peer_ret_20": peer_20,
        "rel_ret_5": ret_5 - peer_5,
        "rel_ret_20": ret_20 - peer_20,
    }


def regime_features(wide: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Market regime, one row per date (see ``REGIME_FEATURES``). Only data up to day t."""
    close = wide["close"]
    ret = close.pct_change(fill_method=None)
    market = ret.mean(axis=1).fillna(0)
    level = (1 + market).cumprod()
    return pd.DataFrame({
        "mkt_drawdown": level / level.rolling(252, min_periods=60).max() - 1,
        "mkt_trend": level / level.rolling(200, min_periods=60).mean() - 1,
        "mkt_vol_ratio": market.rolling(20).std() / market.rolling(120, min_periods=60).std(),
        "mkt_corr": market.rolling(20).var() / ret.rolling(20).var().mean(axis=1),
        "mkt_breadth": (close > close.rolling(50).mean()).astype(float).where(close.notna()).mean(axis=1),
    }).astype(float)
