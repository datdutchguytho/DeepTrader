"""Turn scores into simple portfolios and measure what they would have earned.

* **Long-short**: every day, buy the top ``top_frac`` of stocks by score and
  short the bottom ``top_frac``, equal weights. Market moves cancel out, so the
  result measures the ranking skill alone.
* **Long-only**: buy only the top ``top_frac``. Compared with the equal-weighted
  market.
* **Transaction costs**: each day we pay ``cost_bps`` basis points on every
  unit of weight that changes (turnover). Daily-rebalanced strategies trade a
  lot, so costs often decide whether a signal is useful.
* **Quantiles**: split the stocks into ``n_quantiles`` groups by score each
  day. A good model shows returns rising steadily from group 1 to group Q.

This is deliberately simple: no slippage model, no borrow costs for shorts, no
capacity limits. Treat the returns as an upper bound.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def portfolio_weights(scores: np.ndarray, mask: np.ndarray, top_frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (long-short weights, long-only weights), each of shape (days, N)."""
    long_short = np.zeros_like(scores, dtype=float)
    long_only = np.zeros_like(scores, dtype=float)
    for day in range(len(scores)):
        valid = np.where(mask[day] & np.isfinite(scores[day]))[0]
        if len(valid) < 4:
            continue
        k = max(1, int(round(len(valid) * top_frac)))
        order = valid[np.argsort(scores[day, valid])]
        bottom, top = order[:k], order[-k:]
        long_short[day, top], long_short[day, bottom] = 0.5 / k, -0.5 / k  # 50% long, 50% short
        long_only[day, top] = 1.0 / k
    return long_short, long_only


def run_backtest(scores: np.ndarray, returns: np.ndarray, mask: np.ndarray, dates,
                 top_frac: float = 0.1, cost_bps: float = 5.0) -> pd.DataFrame:
    """Daily portfolio returns. ``returns[d]`` is the return earned from day d to d+1."""
    scored_days = np.isfinite(scores).any(axis=1)
    scores, returns, mask = scores[scored_days], returns[scored_days], mask[scored_days]
    dates = pd.DatetimeIndex(dates)[scored_days]

    returns = np.where(mask, returns, 0.0)
    long_short, long_only = portfolio_weights(scores, mask, top_frac)
    cost = cost_bps / 1e4

    def turnover(weights: np.ndarray) -> np.ndarray:
        previous = np.vstack([np.zeros((1, weights.shape[1])), weights[:-1]])
        return np.abs(weights - previous).sum(axis=1)

    ls_turnover, lo_turnover = turnover(long_short), turnover(long_only)
    market = returns.sum(axis=1) / np.maximum(mask.sum(axis=1), 1)

    frame = pd.DataFrame({
        "long_short_gross": (long_short * returns).sum(axis=1),
        "long_short_net": (long_short * returns).sum(axis=1) - ls_turnover * cost,
        "long_only_net": (long_only * returns).sum(axis=1) - lo_turnover * cost,
        "market": market,
        "turnover": ls_turnover,
    }, index=dates)
    frame.index.name = "date"
    return frame


def quantile_returns(scores: np.ndarray, returns: np.ndarray, mask: np.ndarray, dates,
                     n_quantiles: int = 5) -> pd.DataFrame:
    """Average next-day return of each score quantile, per day. Columns Q1 (lowest) ... Qn."""
    rows = []
    for day in range(len(scores)):
        valid = np.where(mask[day] & np.isfinite(scores[day]))[0]
        if len(valid) < n_quantiles:
            continue
        ranks = scores[day, valid].argsort().argsort()
        groups = (ranks * n_quantiles) // len(valid)
        row = {f"Q{q + 1}": returns[day, valid][groups == q].mean() for q in range(n_quantiles)}
        rows.append({"date": dates[day], **row})
    return pd.DataFrame(rows).set_index("date")


def performance_stats(daily: pd.Series) -> dict[str, float]:
    """Annualised return, volatility, Sharpe, max drawdown, Calmar, % winning days."""
    daily = daily.dropna()
    if daily.empty:
        return {}
    wealth = (1 + daily).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    years = len(daily) / TRADING_DAYS
    annual_return = wealth.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    annual_vol = daily.std() * np.sqrt(TRADING_DAYS)
    return {
        "annual_return": annual_return,
        "annual_vol": annual_vol,
        "sharpe": daily.mean() / daily.std() * np.sqrt(TRADING_DAYS) if daily.std() > 0 else np.nan,
        "max_drawdown": drawdown.min(),
        "calmar": annual_return / abs(drawdown.min()) if drawdown.min() < 0 else np.nan,
        "win_rate": (daily > 0).mean(),
    }
