"""Exchange rates: count the money in your own currency (e.g. euros for US stocks).

A rate is saved like a benchmark (``data/benchmarks/<PAIR>=X.parquet``), with Yahoo's
names: ``EURUSD=X`` is the price of one euro in dollars. Save it on the Data page
(Benchmarks tab → Yahoo, ticker ``EURUSD=X``) or from a terminal::

    python -m stockml.data.benchmarks yahoo --tickers EURUSD=X

``rate(stock, home)`` returns the price of one unit of the stocks' currency in your
currency (for USD stocks and a EUR account: euros per dollar), whichever direction is saved.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stockml.data.benchmarks import _path, load_benchmark

CURRENCIES = ["EUR", "USD", "GBP", "CHF"]
EURO_SUFFIXES = (".AS", ".DE", ".F", ".PA", ".MI", ".MC", ".BR", ".VI", ".LS", ".HE", ".IR")


def pair(stock: str, home: str) -> str:
    """The Yahoo ticker to save for converting ``stock`` currency into ``home``."""
    return f"{home.upper()}{stock.upper()}=X"


def rate(stock: str, home: str) -> pd.Series:
    """Price of one unit of ``stock`` currency in ``home`` currency, by date."""
    stock, home = stock.upper(), home.upper()
    if stock == home:
        raise ValueError("No conversion needed: both currencies are the same.")
    direct, inverse = f"{stock}{home}=X", f"{home}{stock}=X"
    if _path(direct).exists():
        return load_benchmark(direct).rename(f"{stock}->{home}")
    if _path(inverse).exists():
        return (1.0 / load_benchmark(inverse)).rename(f"{stock}->{home}")
    raise FileNotFoundError(
        f"No {home}/{stock} exchange rate saved. On the Data page → 📏 Benchmarks → Yahoo, save the ticker "
        f"{inverse} (or upload a CSV with date, close under that name).")


def on_days(series: pd.Series, dates: pd.DatetimeIndex, max_gap: int = 5) -> pd.Series:
    """``series`` on the given trading days (last known value, up to ``max_gap`` days old)."""
    dates = pd.DatetimeIndex(dates)
    out = series.reindex(series.index.union(dates)).ffill(limit=max_gap).reindex(dates)
    missing = float(out.isna().mean())
    if missing > 0.02:
        raise ValueError(f"The exchange rate {series.name} has no value for {missing:.0%} of the days "
                         f"({dates.min().date()} -> {dates.max().date()}). Update it on the Data page.")
    return out.bfill()


def currency_of(ticker: str, default: str = "USD") -> str:
    """Listing currency of a benchmark or fund: from its saved description, else its exchange suffix."""
    import json
    meta = _path(ticker).with_suffix(".json")
    if meta.exists():
        known = json.loads(meta.read_text(encoding="utf-8")).get("currency")
        if known:
            return known.upper()
    return "EUR" if ticker.upper().endswith(EURO_SUFFIXES) else default


def convert_returns(returns: np.ndarray | pd.Series, fx_returns: np.ndarray | pd.Series):
    """Return in your currency from the return in the stocks' currency and the currency's return."""
    return (1 + returns) * (1 + fx_returns) - 1
