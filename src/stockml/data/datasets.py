"""Saved datasets: download (or generate) prices once, then train on them many times.

A dataset is a folder ``data/datasets/<name>/`` with::

    prices.parquet   long table: date, ticker, open, high, low, close, volume
    meta.json        where it came from, tickers, date range, and (synthetic) ground truth
    progress.json    while downloading: how many tickers are done
    download.log     what the download printed

Create datasets on the dashboard's Data page, or from the command line::

    python -m stockml.data.datasets download --name us50 --universe us_large_cap_50 --start 2010-01-01
    python -m stockml.data.datasets download --name faang --tickers META AAPL AMZN NFLX GOOGL
    python -m stockml.data.datasets synthetic --name synth_strong --lead-strength 0.6
    python -m stockml.data.datasets list
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from stockml.config import SyntheticConfig
from stockml.jobs import is_alive
from stockml.data.sources import clean_prices
from stockml.data.synthetic import make_synthetic_market
from stockml.data.universe import UNIVERSES, get_universe

DATASETS_DIR = Path("data/datasets")


def dataset_dir(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_\-][A-Za-z0-9_.\-]*", name):
        raise ValueError("Dataset names may only contain letters, digits, '_', '-' and '.'.")
    return DATASETS_DIR / name


def list_datasets() -> pd.DataFrame:
    """One row per dataset folder, finished or still downloading."""
    rows = []
    if DATASETS_DIR.exists():
        for folder in sorted(DATASETS_DIR.iterdir()):
            meta = _read_json(folder / "meta.json")
            progress = _read_json(folder / "progress.json")
            ready = (folder / "prices.parquet").exists() and meta.get("ready", False)
            state = "ready" if ready else progress.get("state", "incomplete")
            if state == "downloading" and not is_alive(_read_json(folder / "job.json").get("pid")):
                state = "failed"  # the download process ended without finishing
            rows.append({
                "name": folder.name,
                "status": state,
                "source": meta.get("source", "yahoo" if progress else "?"),
                "tickers": meta.get("n_tickers"),
                "start": meta.get("start"),
                "end": meta.get("end"),
                "days": meta.get("n_days"),
                "created": meta.get("created"),
            })
    return pd.DataFrame(rows)


def delete_dataset(name: str) -> None:
    import shutil
    shutil.rmtree(dataset_dir(name), ignore_errors=True)


def load_dataset(name: str) -> tuple[pd.DataFrame, dict]:
    folder = dataset_dir(name)
    if not (folder / "prices.parquet").exists():
        raise FileNotFoundError(
            f"Dataset '{name}' not found in {DATASETS_DIR}/. Create it on the dashboard's Data page or with "
            f"`python -m stockml.data.datasets download --name {name} --universe us_large_cap_50`."
        )
    meta = _read_json(folder / "meta.json")
    return pd.read_parquet(folder / "prices.parquet"), meta.get("ground_truth", {})


def save_dataset(name: str, prices: pd.DataFrame, source: str, details: dict | None = None,
                 ground_truth: dict | None = None) -> Path:
    folder = dataset_dir(name)
    folder.mkdir(parents=True, exist_ok=True)
    prices = clean_prices(prices)
    prices.to_parquet(folder / "prices.parquet")
    meta = {
        "name": name, "source": source, "ready": True,
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "n_tickers": int(prices["ticker"].nunique()), "n_days": int(prices["date"].nunique()),
        "start": str(prices["date"].min().date()), "end": str(prices["date"].max().date()),
        "tickers": sorted(prices["ticker"].unique().tolist()),
        **(details or {}),
    }
    if ground_truth:
        meta["ground_truth"] = ground_truth
    _write_json(folder / "meta.json", meta)
    return folder


def download_yahoo(name: str, tickers: list[str], start: str, end: str | None = None,
                   chunk_size: int = 10) -> Path:
    """Download adjusted daily bars from Yahoo Finance in chunks, reporting progress as it goes."""
    import yfinance as yf  # only needed for downloads

    folder = dataset_dir(name)
    folder.mkdir(parents=True, exist_ok=True)
    frames, failed = [], []
    _write_json(folder / "progress.json", {"state": "downloading", "done": 0, "total": len(tickers)})
    print(f"Downloading {len(tickers)} tickers from Yahoo Finance, {start} -> {end or 'today'}", flush=True)

    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i: i + chunk_size]
        raw = yf.download(chunk, start=start, end=end, auto_adjust=True, group_by="ticker",
                          progress=False, threads=True)
        for ticker in chunk:
            try:
                frame = raw[ticker].dropna(how="all")
            except KeyError:
                frame = pd.DataFrame()
            if frame.empty:
                failed.append(ticker)
                print(f"  ✗ {ticker}: no data", flush=True)
                continue
            frame = frame.rename(columns=str.lower).rename_axis("date").reset_index()
            frame["ticker"] = ticker
            frames.append(frame)
            print(f"  ✓ {ticker}: {len(frame)} days ({frame['date'].min().date()} -> "
                  f"{frame['date'].max().date()})", flush=True)
        done = min(i + chunk_size, len(tickers))
        _write_json(folder / "progress.json", {"state": "downloading", "done": done, "total": len(tickers)})

    if not frames:
        _write_json(folder / "progress.json", {"state": "failed", "done": len(tickers), "total": len(tickers)})
        raise RuntimeError("Yahoo Finance returned no data. Check the internet connection and tickers.")

    prices = pd.concat(frames, ignore_index=True)
    save_dataset(name, prices, "yahoo", {"requested_start": start, "requested_end": end, "failed": failed})
    _write_json(folder / "progress.json", {"state": "ready", "done": len(tickers), "total": len(tickers)})
    print(f"Saved dataset '{name}': {prices['ticker'].nunique()} tickers, {prices['date'].nunique()} days"
          + (f". No data for: {', '.join(failed)}" if failed else ""), flush=True)
    return folder


def generate_synthetic(name: str, cfg: SyntheticConfig) -> Path:
    prices, truth = make_synthetic_market(cfg)
    return save_dataset(name, prices, "synthetic", {"synthetic": asdict(cfg)}, ground_truth=truth)


def import_old_downloads(cache_dir: str = "data/cache") -> list[str]:
    """Turn downloads made by earlier versions (data/cache/yahoo_*.parquet) into datasets."""
    names = []
    for path in sorted(Path(cache_dir).glob("yahoo_*.parquet")):
        name = f"imported_{path.stem}"
        if not (dataset_dir(name) / "prices.parquet").exists():
            save_dataset(name, pd.read_parquet(path), "yahoo", {"imported_from": str(path)})
        names.append(name)
    return names


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="download daily prices from Yahoo Finance")
    download.add_argument("--name", required=True)
    download.add_argument("--universe", choices=sorted(UNIVERSES))
    download.add_argument("--tickers", nargs="*")
    download.add_argument("--start", default="2010-01-01")
    download.add_argument("--end", default=None)

    synthetic = commands.add_parser("synthetic", help="generate a synthetic market")
    synthetic.add_argument("--name", required=True)
    for spec_name, default in asdict(SyntheticConfig()).items():
        synthetic.add_argument(f"--{spec_name.replace('_', '-')}", type=type(default), default=default)

    commands.add_parser("list", help="list saved datasets")
    args = parser.parse_args()

    if args.command == "download":
        tickers = args.tickers or get_universe(args.universe or "us_large_cap_50")
        download_yahoo(args.name, tickers, args.start, args.end)
    elif args.command == "synthetic":
        values = {k: getattr(args, k) for k in asdict(SyntheticConfig())}
        generate_synthetic(args.name, SyntheticConfig(**values))
        print(f"Saved synthetic dataset '{args.name}'")
    else:
        print(list_datasets().to_string(index=False))


if __name__ == "__main__":
    main()
