"""Evaluate predictions: ranking metrics and simple backtests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stockml.config import BacktestConfig
from stockml.data.dataset import MarketData
from stockml.evaluation.backtest import performance_stats, quantile_returns, run_backtest
from stockml.evaluation.metrics import daily_ic, per_stock_ic, summarize_ic


def evaluate(scores: np.ndarray, data: MarketData, split: str, cfg: BacktestConfig) -> dict:
    """Compute every table the dashboard needs for one model on one split."""
    days = data.splits[split]
    dates = data.dates[days]
    returns, mask = data.label_raw[days], data.mask[days]

    ic = daily_ic(scores, returns, mask, dates)
    backtest = run_backtest(scores, returns, mask, dates, cfg.top_frac, cfg.cost_bps)
    quantiles = quantile_returns(scores, returns, mask, dates, cfg.n_quantiles)
    stock_ic = per_stock_ic(scores, returns, mask, data.tickers)

    summary = summarize_ic(ic) if len(ic) else {}
    for column in ["long_short_gross", "long_short_net", "long_only_net", "market"]:
        summary.update({f"{column}_{k}": v for k, v in performance_stats(backtest[column]).items()})
    summary["turnover"] = backtest["turnover"].mean()
    return {"summary": summary, "daily_ic": ic, "backtest": backtest,
            "quantiles": quantiles, "stock_ic": stock_ic.to_frame()}


def predictions_frame(scores: np.ndarray, data: MarketData, split: str,
                      uncertainty: np.ndarray | None = None) -> pd.DataFrame:
    """Long table of (date, ticker, score, label[, score_std]) for the tested days."""
    days = data.splits[split]
    frame = pd.DataFrame({
        "date": np.repeat(data.dates[days], data.n_stocks),
        "ticker": np.tile(data.tickers, len(days)),
        "score": scores.reshape(-1),
        "label": data.label_raw[days].reshape(-1),
        "valid": data.mask[days].reshape(-1),
    })
    if uncertainty is not None:
        frame["score_std"] = uncertainty.reshape(-1)
    frame["split"] = split
    return frame[frame["valid"] & np.isfinite(frame["score"])].drop(columns="valid")
