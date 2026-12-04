"""Saved datasets: download (or generate) prices once, then train on them many times.

A dataset is a folder ``data/datasets/<name>/`` with::

    prices.parquet   long table: date, ticker, open, high, low, close, volume
    meta.json        where it came from, tickers, date range, and (synthetic) ground truth
    progress.json    while downloading: how many tickers are done
    download.log     what the download printed

Create datasets on the dashboard's Data page, or from the command line::

    python -m stockml.data.datasets download --name us50 --universe us_large_cap_50 --start 2010-01-01
    python -m stockml.data.datasets download --name faang --tickers META AAPL AMZN NFLX GOOGL
    python -m stockml.data.datasets stooq --name us_top1000 --zip ~/Downloads/d_us_txt.zip --top 1000
    python -m stockml.data.datasets synthetic --name synth_strong --lead-strength 0.6
    python -m stockml.data.datasets list
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from stockml.config import SyntheticConfig
from stockml.jobs import is_alive
from stockml.data.sources import clean_prices
from stockml.data.synthetic import make_synthetic_market
from stockml.data.universe import UNIVERSES, get_universe
from stockml.jobs import replace_file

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
                "source": meta.get("source", progress.get("source", "?")),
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
    _write_json(folder / "progress.json", {"state": "downloading", "done": 0, "total": len(tickers),
                                           "source": "yahoo"})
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


# ------------------------------------------------------------------ Stooq --
# Stooq's free bulk files (stooq.com/db/h/, e.g. d_us_txt.zip) contain one text file per
# instrument, e.g. "data/daily/us/nasdaq stocks/1/aapl.us.txt", with the columns
#   <TICKER>,<PER>,<DATE>,<TIME>,<OPEN>,<HIGH>,<LOW>,<CLOSE>,<VOL>,<OPENINT>
# and dates written as 20240131.

STOOQ_STOCK_FOLDERS = ["nasdaq stocks", "nyse stocks", "nysemkt stocks"]


def stooq_categories(zip_path: str | Path) -> dict[str, int]:
    """Folder name (e.g. 'nyse stocks', 'nasdaq etfs') -> number of files in the zip."""
    counts: dict[str, int] = {}
    with zipfile.ZipFile(Path(zip_path).expanduser()) as archive:
        for name in archive.namelist():
            if name.endswith(".txt"):
                category = _stooq_category(name)
                counts[category] = counts.get(category, 0) + 1
    return dict(sorted(counts.items()))


def _stooq_category(path: str) -> str:
    """'data/daily/us/nasdaq stocks/1/aapl.us.txt' -> 'nasdaq stocks' (numbered sub-folders skipped)."""
    folders = [part for part in path.split("/")[:-1] if not part.isdigit()]
    return folders[-1] if folders else ""


def _read_stooq_file(archive: zipfile.ZipFile, member: str) -> pd.DataFrame:
    raw = archive.read(member)
    if not raw.strip():
        return pd.DataFrame()
    frame = pd.read_csv(io.BytesIO(raw))
    frame.columns = [c.strip("<>").lower() for c in frame.columns]
    if not {"date", "open", "high", "low", "close"} <= set(frame.columns):
        return pd.DataFrame()
    ticker = Path(member).stem.upper().removesuffix(".US")  # aapl.us -> AAPL
    return pd.DataFrame({
        "date": pd.to_datetime(frame["date"].astype(str), format="%Y%m%d", errors="coerce"),
        "ticker": ticker,
        "open": frame["open"], "high": frame["high"], "low": frame["low"], "close": frame["close"],
        "volume": frame["vol"] if "vol" in frame else 0.0,
    }).dropna(subset=["date"])


def import_stooq(name: str, zip_path: str | Path, top: int = 1000, start: str = "2005-01-01",
                 end: str | None = None, categories: list[str] | None = None,
                 min_price: float = 5.0, selection_days: int = 252) -> Path:
    """Build a dataset of the ``top`` most traded stocks from a Stooq bulk zip.

    Stocks are chosen by their median daily dollar volume (close x volume) over the first
    ``selection_days`` trading days after ``start``, among those trading above ``min_price``.
    Using only that first year avoids choosing stocks with knowledge of the future
    (e.g. "the companies that became big"). Stocks listed later are therefore not included.

    Two passes over the zip keep memory low: the first only measures each stock,
    the second reads the chosen ones.
    """
    zip_path = Path(zip_path).expanduser()
    folder = dataset_dir(name)
    folder.mkdir(parents=True, exist_ok=True)
    categories = categories or STOOQ_STOCK_FOLDERS
    start_date = pd.Timestamp(start)
    end_date = pd.Timestamp(end) if end else None

    with zipfile.ZipFile(zip_path) as archive:
        members = [m for m in archive.namelist() if m.endswith(".txt") and _stooq_category(m) in categories]
        total = 2 * len(members)
        print(f"{len(members)} files in {', '.join(categories)}. Pass 1/2: measuring liquidity ...", flush=True)
        _write_json(folder / "progress.json", {"state": "downloading", "done": 0, "total": total, "source": "stooq"})

        # Pass 1: median dollar volume in the selection window, per stock.
        stats, tickers = {}, {}
        removed = {"empty or unreadable": 0, "no prices in the first year (listed later or delisted)": 0,
                   f"price below ${min_price:g}": 0, "same ticker in another folder": 0}
        late = "no prices in the first year (listed later or delisted)"
        for i, member in enumerate(members, start=1):
            frame = _read_stooq_file(archive, member)
            if frame.empty:
                removed["empty or unreadable"] += 1
            else:
                window = frame[frame["date"] >= start_date].head(selection_days)
                # must trade from the start of the period (first bar within ~2 weeks of it)
                if len(window) < selection_days * 0.9 or window["date"].iloc[0] > start_date + pd.Timedelta(days=14):
                    removed[late] += 1
                elif window["close"].median() < min_price:
                    removed[f"price below ${min_price:g}"] += 1
                else:
                    ticker = frame["ticker"].iloc[0]
                    dollar_volume = float((window["close"] * window["volume"]).median())
                    if ticker in tickers:   # keep the more traded file
                        removed["same ticker in another folder"] += 1
                        if dollar_volume <= stats[tickers[ticker]]:
                            continue
                        del stats[tickers[ticker]]
                    tickers[ticker] = member
                    stats[member] = dollar_volume
            if i % 250 == 0 or i == len(members):
                _write_json(folder / "progress.json", {"state": "downloading", "done": i, "total": total})
                print(f"  measured {i}/{len(members)} files, {len(stats)} candidates", flush=True)

        print(f"Selection: {len(members)} files -> {len(stats)} candidates. Removed: "
              + "; ".join(f"{reason}: {count}" for reason, count in removed.items() if count), flush=True)
        if not stats:
            _write_json(folder / "progress.json", {"state": "failed", "done": total, "total": total})
            raise RuntimeError(f"No stock has a full year of prices above ${min_price} starting at {start}. "
                               "Perhaps the data starts later: try a later start date. Folders in the zip: "
                               f"{sorted(stooq_categories(zip_path))}.")
        if len(stats) < top:
            print(f"Note: you asked for {top} stocks but only {len(stats)} qualify. Stooq's files only contain "
                  f"companies that are still listed, and a stock must trade from {start} on. A later start "
                  "date or a lower minimum price gives more stocks.", flush=True)
        chosen = sorted(stats, key=stats.get, reverse=True)[:top]
        print(f"Pass 2/2: reading the {len(chosen)} most traded stocks ...", flush=True)

        # Pass 2: read the chosen stocks.
        frames = []
        for i, member in enumerate(chosen, start=1):
            frame = _read_stooq_file(archive, member)
            frame = frame[frame["date"] >= start_date]
            if end_date is not None:
                frame = frame[frame["date"] <= end_date]
            frames.append(frame)
            if i % 100 == 0 or i == len(chosen):
                done = len(members) + round(i / len(chosen) * len(members))
                _write_json(folder / "progress.json", {"state": "downloading", "done": done, "total": total})
                print(f"  read {i}/{len(chosen)}", flush=True)

    prices = pd.concat(frames, ignore_index=True)
    # Keep trading days only: drop dates on which fewer than half of the stocks have a bar.
    counts = prices.groupby("date")["ticker"].transform("size")
    prices = prices[counts >= 0.5 * prices.groupby("date")["ticker"].size().median()]

    # Sanity check: huge one-day moves usually mean a split that was not adjusted, or bad data.
    returns = prices.sort_values("date").groupby("ticker")["close"].pct_change()
    jumps = prices.loc[returns.abs() > 0.6, "ticker"].value_counts()
    if len(jumps):
        print(f"Note: {len(jumps)} stocks have one-day moves above 60% (e.g. "
              + ", ".join(jumps.index[:8]) + "). These can be real (biotech news) or data errors.", flush=True)

    lost = len(chosen) - prices["ticker"].nunique()
    if lost:
        print(f"Note: {lost} chosen stocks had no prices left between {start} and {end or 'the end'}.", flush=True)
    save_dataset(name, prices, "stooq", {
        "zip": str(zip_path), "categories": categories, "top": top, "min_price": min_price,
        "candidates": len(stats), "removed": removed,
        "selection": f"median dollar volume over the first {selection_days} trading days from {start}",
        "big_moves": jumps.to_dict(),
    })
    _write_json(folder / "progress.json", {"state": "ready", "done": total, "total": total})
    print(f"Saved dataset '{name}': {prices['ticker'].nunique()} stocks, {prices['date'].nunique()} days, "
          f"{prices['date'].min().date()} -> {prices['date'].max().date()}", flush=True)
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
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    replace_file(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="download daily prices from Yahoo Finance")
    download.add_argument("--name", required=True)
    download.add_argument("--universe", choices=sorted(UNIVERSES))
    download.add_argument("--tickers", nargs="*")
    download.add_argument("--start", default="2010-01-01")
    download.add_argument("--end", default=None)

    stooq = commands.add_parser("stooq", help="import the most traded stocks from a Stooq bulk zip")
    stooq.add_argument("--name", required=True)
    stooq.add_argument("--zip", required=True, help="path to e.g. d_us_txt.zip")
    stooq.add_argument("--top", type=int, default=1000, help="number of stocks (most traded first)")
    stooq.add_argument("--start", default="2005-01-01")
    stooq.add_argument("--end", default=None)
    stooq.add_argument("--categories", nargs="*", default=STOOQ_STOCK_FOLDERS,
                       help="zip folders to use, e.g. 'nyse stocks' 'nasdaq stocks'")
    stooq.add_argument("--min-price", type=float, default=5.0)

    synthetic = commands.add_parser("synthetic", help="generate a synthetic market")
    synthetic.add_argument("--name", required=True)
    for spec_name, default in asdict(SyntheticConfig()).items():
        synthetic.add_argument(f"--{spec_name.replace('_', '-')}", type=type(default), default=default)

    commands.add_parser("list", help="list saved datasets")
    args = parser.parse_args()

    if args.command == "download":
        tickers = args.tickers or get_universe(args.universe or "us_large_cap_50")
        download_yahoo(args.name, tickers, args.start, args.end)
    elif args.command == "stooq":
        import_stooq(args.name, args.zip, args.top, args.start, args.end, args.categories, args.min_price)
    elif args.command == "synthetic":
        values = {k: getattr(args, k) for k in asdict(SyntheticConfig())}
        generate_synthetic(args.name, SyntheticConfig(**values))
        print(f"Saved synthetic dataset '{args.name}'")
    else:
        print(list_datasets().to_string(index=False))


if __name__ == "__main__":
    main()
