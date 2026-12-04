"""Benchmarks: index funds to compare a portfolio with (S&P 500, MSCI World, ...).

A benchmark is one daily price series saved as ``data/benchmarks/<TICKER>.parquet``
(columns date, close) with a ``.json`` describing where it came from.

Sources:

* the **Stooq zip** you already have (``d_us_txt.zip``): its ``etfs`` folders contain the
  US-listed index ETFs, e.g. SPY (S&P 500), URTH (MSCI World), ACWI (MSCI All Country World);
* **Yahoo Finance** (needs internet): any ticker, e.g. ``^GSPC`` or ``IWDA.AS``;
* a **CSV** with columns ``date, close``.

Use the same source as the stocks where you can: Yahoo prices are adjusted for dividends,
so they measure the *total* return; compare those with Yahoo stock data. And mind the
currency: the stocks are in dollars, so compare with a dollar-listed fund (URTH, ACWI) rather
than a euro-listed one (IWDA.AS, VWCE.DE), or the result mixes in the EUR/USD rate.

Command line::

    python -m stockml.data.benchmarks stooq --zip ~/Downloads/d_us_txt.zip --tickers SPY URTH ACWI
    python -m stockml.data.benchmarks yahoo --tickers SPY URTH ACWI
    python -m stockml.data.benchmarks list
"""

from __future__ import annotations

import argparse
import json
import re
import time
import zipfile
from pathlib import Path

import pandas as pd

BENCHMARKS_DIR = Path("data/benchmarks")
SUGGESTED = {
    "SPY": "S&P 500 (SPDR S&P 500 ETF, USD)",
    "URTH": "MSCI World: developed markets (iShares, USD)",
    "ACWI": "MSCI All Country World: developed + emerging (iShares, USD)",
    "VT": "FTSE Global All Cap (Vanguard Total World, USD)",
    "QQQ": "Nasdaq-100 (Invesco, USD)",
    "IWDA.AS": "MSCI World (iShares Core, EUR, Amsterdam; Yahoo only)",
    "VWCE.DE": "FTSE All-World (Vanguard, EUR, Xetra; Yahoo only)",
    "EURUSD=X": "exchange rate: dollars per euro (Yahoo only), needed to count the money in euros",
}


def _path(ticker: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9^._=\-]+", ticker):
        raise ValueError(f"Not a valid ticker: {ticker!r}")
    return BENCHMARKS_DIR / f"{ticker.upper().replace('^', '_')}.parquet"


def save_benchmark(ticker: str, frame: pd.DataFrame, source: str) -> Path:
    """Save (date, close) for one benchmark."""
    frame = frame[["date", "close"]].copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.tz_localize(None)
    frame = frame.dropna().query("close > 0").drop_duplicates("date").sort_values("date")
    if frame.empty:
        raise ValueError(f"No prices for {ticker}.")
    path = _path(ticker)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    path.with_suffix(".json").write_text(json.dumps({
        "ticker": ticker.upper(), "source": source, "description": SUGGESTED.get(ticker.upper(), ""),
        "start": str(frame["date"].min().date()), "end": str(frame["date"].max().date()),
        "days": len(frame), "created": time.strftime("%Y-%m-%d %H:%M"),
    }, indent=2), encoding="utf-8")
    return path


def list_benchmarks() -> pd.DataFrame:
    rows = []
    for path in sorted(BENCHMARKS_DIR.glob("*.json")):
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return pd.DataFrame(rows)


def load_benchmark(ticker: str) -> pd.Series:
    """Closing prices indexed by date."""
    path = _path(ticker)
    if not path.exists():
        raise FileNotFoundError(f"Benchmark {ticker} not found. Add it on the Data page (Benchmarks tab).")
    frame = pd.read_parquet(path)
    return frame.set_index("date")["close"].rename(ticker.upper())


def next_day_returns(ticker: str, dates: pd.DatetimeIndex) -> pd.Series:
    """Return from each date to the next trading day of the benchmark, on the given dates.

    Same convention as the portfolio: the value on day d is earned from the close of d to
    the close of the next day.
    """
    close = load_benchmark(ticker)
    forward = close.shift(-1) / close - 1
    return forward.reindex(pd.DatetimeIndex(dates))


def from_stooq_zip(zip_path: str | Path, tickers: list[str]) -> dict[str, str]:
    """Copy benchmarks out of a Stooq bulk zip. Returns ticker -> 'ok' or the reason it failed."""
    from stockml.data.datasets import _read_stooq_file

    wanted = {t.lower(): t.upper() for t in tickers}
    result = {t.upper(): "not in the zip" for t in tickers}
    with zipfile.ZipFile(Path(zip_path).expanduser()) as archive:
        for member in archive.namelist():
            name = Path(member).name.lower()
            if name.endswith(".us.txt") and name.removesuffix(".us.txt") in wanted:
                ticker = wanted[name.removesuffix(".us.txt")]
                frame = _read_stooq_file(archive, member)
                save_benchmark(ticker, frame, f"stooq: {member}")
                result[ticker] = "ok"
    return result


def from_yahoo(tickers: list[str], start: str = "2000-01-01") -> dict[str, str]:
    import yfinance as yf  # only needed here

    result = {}
    for ticker in tickers:
        try:
            raw = yf.download(ticker, start=start, auto_adjust=True, progress=False)
            if raw.empty:
                result[ticker] = "no data (check the ticker and the internet connection)"
                continue
            close = raw["Close"]
            close = close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close
            save_benchmark(ticker, close.rename("close").rename_axis("date").reset_index(), "yahoo (adjusted)")
            result[ticker] = "ok"
        except Exception as error:  # report per ticker
            result[ticker] = f"{type(error).__name__}: {error}"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    stooq = commands.add_parser("stooq", help="copy index ETFs out of a Stooq bulk zip")
    stooq.add_argument("--zip", required=True)
    stooq.add_argument("--tickers", nargs="+", default=["SPY", "URTH", "ACWI"])
    yahoo = commands.add_parser("yahoo", help="download from Yahoo Finance")
    yahoo.add_argument("--tickers", nargs="+", default=["SPY", "URTH", "ACWI"])
    yahoo.add_argument("--start", default="2000-01-01")
    commands.add_parser("list", help="list saved benchmarks")
    args = parser.parse_args()
    if args.command == "stooq":
        print(from_stooq_zip(args.zip, args.tickers))
    elif args.command == "yahoo":
        print(from_yahoo(args.tickers, args.start))
    else:
        print(list_benchmarks().to_string(index=False))


if __name__ == "__main__":
    main()
