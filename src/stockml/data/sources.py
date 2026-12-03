"""Load daily OHLCV prices from Yahoo Finance, a CSV file, or the synthetic market.

All sources return the same *long* format, one row per (date, ticker)::

    date | ticker | open | high | low | close | volume

Download once from the command line (results are cached in ``data/cache``)::

    python -m stockml.data.sources --universe us_large_cap_50 --start 2010-01-01
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from stockml.config import DataConfig
from stockml.data.synthetic import make_synthetic_market
from stockml.data.universe import get_universe

PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]


def load_prices(cfg: DataConfig) -> tuple[pd.DataFrame, dict]:
    """Return (long price frame, metadata). Metadata holds ground truth for synthetic data."""
    if cfg.source == "synthetic":
        return make_synthetic_market(cfg.synthetic)
    if cfg.source == "csv":
        if not cfg.csv_path:
            raise ValueError("data.csv_path must be set when data.source is 'csv'")
        return _clean(pd.read_csv(cfg.csv_path, parse_dates=["date"])), {}
    if cfg.source == "yahoo":
        return download_yahoo(_tickers(cfg), cfg.start, cfg.end, cfg.cache_dir), {}
    raise ValueError(f"Unknown data source '{cfg.source}'")


def _tickers(cfg: DataConfig) -> list[str]:
    return list(cfg.tickers) if cfg.tickers else get_universe(cfg.universe)


def download_yahoo(tickers: list[str], start: str, end: str | None, cache_dir: str) -> pd.DataFrame:
    """Download adjusted daily bars with yfinance, caching the result as parquet."""
    key = hashlib.md5(json.dumps([sorted(tickers), start, end]).encode()).hexdigest()[:10]
    cache = Path(cache_dir) / f"yahoo_{key}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    import yfinance as yf  # imported lazily: not needed for synthetic or CSV data

    print(f"Downloading {len(tickers)} tickers from Yahoo Finance ...")
    raw = yf.download(
        tickers, start=start, end=end, auto_adjust=True,  # adjust for splits & dividends
        group_by="ticker", progress=True, threads=True,
    )
    frames = []
    for ticker in tickers:
        if ticker not in raw.columns.get_level_values(0):
            print(f"  ! no data for {ticker}")
            continue
        frame = raw[ticker].rename(columns=str.lower).reset_index()
        frame = frame.rename(columns={"Date": "date", "index": "date"})
        frame["ticker"] = ticker
        frames.append(frame[["date", "ticker", *PRICE_COLUMNS]])
    if not frames:
        raise RuntimeError("Yahoo Finance returned no data. Check your internet connection and tickers.")

    prices = _clean(pd.concat(frames, ignore_index=True))
    cache.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(cache)
    return prices


def _clean(prices: pd.DataFrame) -> pd.DataFrame:
    prices = prices.copy()
    prices.columns = [c.lower() for c in prices.columns]
    missing = {"date", "ticker", *PRICE_COLUMNS} - set(prices.columns)
    if missing:
        raise ValueError(f"Price data is missing columns: {sorted(missing)}")
    prices["date"] = pd.to_datetime(prices["date"]).dt.tz_localize(None)
    prices = prices.dropna(subset=["close"])
    prices = prices[prices["close"] > 0]
    return prices.sort_values(["date", "ticker"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download daily prices from Yahoo Finance.")
    parser.add_argument("--universe", default="us_large_cap_50")
    parser.add_argument("--tickers", nargs="*", default=None)
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--cache-dir", default="data/cache")
    args = parser.parse_args()

    tickers = args.tickers or get_universe(args.universe)
    prices = download_yahoo(tickers, args.start, args.end, args.cache_dir)
    print(f"Done: {prices['ticker'].nunique()} tickers, {prices['date'].nunique()} days, "
          f"{prices['date'].min().date()} -> {prices['date'].max().date()}")


if __name__ == "__main__":
    main()
