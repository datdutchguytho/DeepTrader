"""Run an experiment: train and evaluate each model, every model in its own process.

    python -m stockml.run --config configs/synthetic.yaml
    python -m stockml.run --config configs/us_stocks.yaml --models lightgbm master
    python -m stockml.run --config configs/synthetic.yaml --epochs 3        # quick smoke test

Results go to ``runs/<experiment name>_<timestamp>/``; open the dashboard with
``streamlit run app/Home.py`` to watch training and compare the models.

Why one process per model?
  * On macOS, PyTorch and LightGBM each ship their own OpenMP runtime, and loading
    both into one process aborts with "OMP: Error #15". A LightGBM worker never
    imports PyTorch.
  * A model that crashes (or runs out of memory) cannot take the other models down.
  * Every model starts from a clean state (threads, random seeds, GPU memory).
The data is rebuilt in each worker; with cached prices that takes a few seconds.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from stockml.config import ExperimentConfig, load_config
from stockml.data.dataset import MarketData, build_market_data
from stockml.evaluation import evaluate, predictions_frame
from stockml.models import build_predictor
from stockml.training.run_logger import RunLogger


def save_experiment_info(exp_dir: Path, cfg: ExperimentConfig, data: MarketData) -> None:
    """Data shared by all models: config, split dates, prices (for the Data page)."""
    info = RunLogger(exp_dir)
    info.save_json("config.json", cfg.to_dict())
    info.save_json("data.json", {
        "tickers": data.tickers,
        "stock_features": data.stock_feature_names,
        "market_features": data.market_feature_names,
        "lookback": data.lookback,
        "splits": {name: [str(data.dates[idx[0]].date()), str(data.dates[idx[-1]].date()), len(idx)]
                   for name, idx in data.splits.items()},
        "metadata": data.metadata,
    })
    info.save_frame("prices.parquet", data.prices)
    (exp_dir / "epochs.jsonl").unlink(missing_ok=True)
    (exp_dir / "steps.jsonl").unlink(missing_ok=True)


def run_model(name: str, params: dict, cfg: ExperimentConfig, data: MarketData, exp_dir: Path) -> None:
    """Fit, predict, evaluate and save one model (runs inside a worker process)."""
    logger = RunLogger(exp_dir / name)
    logger.save_json("params.json", params)
    logger.status("starting")
    started = time.time()
    try:
        predictor = build_predictor(name, params, cfg.train)
        logger.status("training", progress=0.0)
        predictor.fit(data, logger)

        logger.status("evaluating")
        frames, summaries = [], {}
        for split in ("valid", "test"):
            scores = predictor.predict(data, split)
            frames.append(predictions_frame(scores, data, split))
            result = evaluate(scores, data, split, cfg.backtest)
            summaries[split] = result["summary"]
            for table in ("daily_ic", "backtest", "quantiles", "stock_ic"):
                logger.save_frame(f"{split}_{table}.parquet", result[table])

        logger.save_frame("predictions.parquet", pd.concat(frames, ignore_index=True))
        logger.save_arrays("insights.npz", predictor.insights())
        logger.save_json("summary.json", {**summaries, "train_seconds": time.time() - started})
        logger.status("done", progress=1.0)

        test = summaries["test"]
        print(f"  {name:22s} test rank IC {test.get('rank_ic', np.nan):+.4f} "
              f"(t={test.get('rank_ic_tstat', np.nan):+.1f})  "
              f"long-short Sharpe (net) {test.get('long_short_net_sharpe', np.nan):+.2f}  "
              f"[{time.time() - started:.0f}s]", flush=True)
    except Exception as error:  # report, so the dashboard can show it
        logger.status("failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        print(f"  {name:22s} FAILED: {type(error).__name__}: {error}", flush=True)


def worker(exp_dir: Path, name: str) -> None:
    """Entry point of a model's process: rebuild the data and run that one model."""
    cfg = load_config(exp_dir / "config.json")
    data = build_market_data(cfg.data)
    run_model(name, cfg.models.get(name, {}), cfg, data, exp_dir)


def launch_worker(exp_dir: Path, name: str) -> None:
    """Run one model in a fresh Python process and wait for it."""
    command = [sys.executable, "-m", "stockml.run", "--worker", str(exp_dir), name]
    code = subprocess.run(command).returncode
    if code != 0:
        # The process died without reporting (e.g. a native crash or out of memory).
        status = exp_dir / name / "status.json"
        if not status.exists() or '"failed"' not in status.read_text():
            RunLogger(exp_dir / name).status("failed", error=f"worker process exited with code {code}")
        print(f"  {name:22s} FAILED: worker process exited with code {code}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/synthetic.yaml")
    parser.add_argument("--models", nargs="*", help="subset of the models in the config (or any registered name)")
    parser.add_argument("--name", help="experiment name (default: from config)")
    parser.add_argument("--epochs", type=int, help="override train.epochs")
    parser.add_argument("--device", help="override train.device (cpu, cuda, mps)")
    parser.add_argument("--worker", nargs=2, metavar=("EXP_DIR", "MODEL"), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        worker(Path(args.worker[0]), args.worker[1])
        return

    cfg = load_config(args.config)
    if args.name:
        cfg.name = args.name
    if args.epochs:
        cfg.train.epochs = args.epochs
    if args.device:
        cfg.train.device = args.device
    if args.models:
        cfg.models = {m: cfg.models.get(m, {}) for m in args.models}

    exp_dir = Path(cfg.runs_dir) / f"{cfg.name}_{datetime.now():%Y%m%d_%H%M%S}"
    print(f"Loading data ({cfg.data.source}) ...")
    data = build_market_data(cfg.data)
    print(f"  {data.n_stocks} stocks, {len(data.dates)} days, "
          + ", ".join(f"{k}: {len(v)} days" for k, v in data.splits.items()))
    save_experiment_info(exp_dir, cfg, data)
    del data

    print(f"Running {len(cfg.models)} models -> {exp_dir}")
    for name in cfg.models:
        launch_worker(exp_dir, name)
    print("Done. Dashboard: streamlit run app/Home.py")


if __name__ == "__main__":
    main()
