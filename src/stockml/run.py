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
The data is rebuilt in each worker; from a saved dataset that takes a few seconds.

Progress is written to ``<experiment>/experiment.json`` (stage, current model, PIDs)
and to each model's ``status.json``; the dashboard's Monitor page reads both.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from stockml.config import ExperimentConfig, load_config, split_model_params, train_for
from stockml.timefmt import format_duration
from stockml.data.dataset import MarketData, build_market_data, live_view
from stockml.evaluation import evaluate, predictions_frame
from stockml.evaluation.probabilistic import distribution_frame, evaluate_distribution
from stockml.models import build_predictor
from stockml.models.registry import NEURAL_NETS
from stockml import walk_forward
from stockml.training.run_logger import FINISH_FILE, SKIP_FILE, RunLogger


def save_experiment_info(exp_dir: Path, cfg: ExperimentConfig, data: MarketData) -> None:
    """Data shared by all models: config, split dates, prices (for the Data page)."""
    info = RunLogger(exp_dir, fresh_logs=False)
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


def run_model(name: str, params: dict, cfg: ExperimentConfig, data: MarketData, exp_dir: Path) -> None:
    """Fit, predict, evaluate and save one model (runs inside a worker process)."""
    logger = RunLogger(exp_dir / name)
    params, _ = split_model_params(params)
    train = train_for(cfg, name)
    logger.save_json("params.json", {**params, "train": asdict(train)} if name in NEURAL_NETS else params)
    logger.status("starting")
    started = time.time()
    try:
        folds, notes = walk_forward.make_folds(data, cfg.data.walk_forward_folds, cfg.data.embargo_days)
        for note in notes:
            print(f"  {name}: walk-forward: {note}", flush=True)
        earlier = run_earlier_folds(name, params, train, cfg, data, folds[:-1], logger)
        predictor = build_predictor(name, params, train)
        logger.status("training", progress=0.0, **({"fold": len(folds), "folds": len(folds)} if earlier else {}))
        predictor.fit(data, logger)

        logger.status("evaluating")
        frames, summaries = [], {}
        for split in ("valid", "test"):
            scores = predictor.predict(data, split)
            frame = predictions_frame(scores, data, split, predictor.prediction_uncertainty(data, split))
            frames.append(frame)
            result = evaluate(scores, data, split, cfg.backtest)
            summaries[split] = result["summary"]
            for table in ("daily_ic", "backtest", "quantiles", "stock_ic"):
                logger.save_frame(f"{split}_{table}.parquet", result[table])

            # Models that forecast a whole distribution are also scored as risk models.
            dist = predictor.predict_distribution(data, split)
            if dist is not None:
                days = data.splits[split]
                scored = evaluate_distribution(dist, data.label_raw[days], data.mask[days], data.dates[days])
                summaries[split]["distribution"] = scored["summary"]
                logger.save_frame(f"{split}_distribution.parquet", distribution_frame(dist, data, split))
                for table in ("coverage", "pit", "daily"):
                    logger.save_frame(f"{split}_dist_{table}.parquet", scored[table])
                if dist.extras:
                    logger.save_arrays(f"{split}_risk_extras.npz", {
                        **dist.extras, "dates": np.array(data.dates[days].strftime("%Y-%m-%d"), dtype=str),
                        "tickers": np.array(data.tickers, dtype=str),
                    })

        frames += save_live_forecast(predictor, data, logger)
        logger.save_frame("predictions.parquet", pd.concat(frames, ignore_index=True))
        logger.save_arrays("insights.npz", predictor.insights())
        if earlier:
            summaries["walk_forward"] = score_walk_forward(
                data, folds, [*earlier["scores"], predictor.predict(data, "test")],
                [*earlier["summaries"], summaries["test"]], cfg, logger, notes)
        logger.save_json("summary.json", {**summaries, "train_seconds": time.time() - started})
        logger.status("done", progress=1.0)

        test = summaries["test"]
        line = (f"  {name:22s} test rank IC {test.get('rank_ic', np.nan):+.4f} "
                f"(t={test.get('rank_ic_tstat', np.nan):+.1f})  "
                f"long-short Sharpe (net) {test.get('long_short_net_sharpe', np.nan):+.2f}")
        if "distribution" in test:
            d = test["distribution"]
            line += (f"  | NLL {d['nll']:.3f}, 90% interval holds {d['coverage_90']:.0%}, "
                     f"vol rank IC {d['vol_rank_ic']:+.3f}")
        print(f"{line}  [{format_duration(time.time() - started)}]", flush=True)
    except Exception as error:  # report, so the dashboard can show it
        logger.status("failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        print(f"  {name:22s} FAILED: {type(error).__name__}: {error}", flush=True)


class FoldLogger(RunLogger):
    """Training logs of an earlier walk-forward fold go to ``<model>/folds/<k>/``; its status
    is shown on the model's own status (with the fold number), and "Finish now" on the
    Monitor page ends this fold's training (the next fold starts normally)."""

    def __init__(self, parent: RunLogger, fold: int, folds: int):
        super().__init__(parent.dir / "folds" / str(fold))
        self.parent, self.fold, self.folds = parent, fold, folds

    def finish_requested(self) -> bool:
        return self.parent.finish_requested()

    def status(self, state: str, **extra) -> None:
        super().status(state, **extra)
        self.parent.status(state, **extra, fold=self.fold, folds=self.folds)


def run_earlier_folds(name: str, params: dict, train, cfg: ExperimentConfig, data: MarketData,
                      folds: list, logger: RunLogger) -> dict | None:
    """Train and test the model on every walk-forward fold except the last (the ordinary split)."""
    if not folds:
        return None
    scores, summaries = [], []
    total = len(folds) + 1
    for fold in folds:
        info = fold.describe(data)
        print(f"  {name}: fold {fold.number}/{total}, train {info['train_start']} .. , test "
              f"{info['test_start']} .. {info['test_end']}", flush=True)
        view = walk_forward.fold_view(data, fold)
        fold_logger = FoldLogger(logger, fold.number, total)
        predictor = build_predictor(name, params, train)
        fold_logger.status("training", progress=0.0)
        predictor.fit(view, fold_logger)
        (logger.dir / FINISH_FILE).unlink(missing_ok=True)       # "Finish now" ended this fold only
        s = predictor.predict(view, "test")
        scores.append(s)
        summaries.append(evaluate(s, view, "test", cfg.backtest)["summary"])
        print(f"    rank IC {summaries[-1].get('rank_ic', np.nan):+.4f}", flush=True)
    return {"scores": scores, "summaries": summaries}


def score_walk_forward(data: MarketData, folds: list, scores: list, summaries: list, cfg: ExperimentConfig,
                       logger: RunLogger, notes: list[str]) -> dict:
    """All folds' test days scored as one out-of-sample test; tables saved as walk_forward_*."""
    view, stacked = walk_forward.combine(data, folds, scores)
    result = evaluate(stacked, view, "walk_forward", cfg.backtest)
    for table in ("daily_ic", "backtest", "quantiles", "stock_ic"):
        logger.save_frame(f"walk_forward_{table}.parquet", result[table])
    logger.save_frame("walk_forward_predictions.parquet", walk_forward.predictions(data, folds, scores))
    combined = result["summary"]
    print(f"    walk-forward ({len(folds)} folds, {combined.get('n_days', 0)} test days): rank IC "
          f"{combined.get('rank_ic', np.nan):+.4f} (t={combined.get('rank_ic_tstat', np.nan):+.1f})", flush=True)
    return {"combined": combined, "folds": walk_forward.fold_table(data, folds, summaries), "notes": notes}


def save_live_forecast(predictor, data: MarketData, logger) -> list[pd.DataFrame]:
    """Forecast the newest day(s), which have no outcome yet (used by the Optimiser page)."""
    if len(data.splits.get("live", [])) == 0:
        return []
    try:
        live = live_view(data)
        scores = predictor.predict(live, "live")
        frame = predictions_frame(scores, live, "live", predictor.prediction_uncertainty(live, "live"))
        frame["label"] = np.nan  # not known yet
        dist = predictor.predict_distribution(live, "live")
        if dist is not None:
            table = distribution_frame(dist, live, "live")
            table["label"] = np.nan
            logger.save_frame("live_distribution.parquet", table)
            if dist.extras:
                days = live.splits["live"]
                logger.save_arrays("live_risk_extras.npz", {
                    **dist.extras, "dates": np.array(live.dates[days].strftime("%Y-%m-%d"), dtype=str),
                    "tickers": np.array(live.tickers, dtype=str),
                })
        return [frame]
    except Exception as error:  # the scored results matter more; report and carry on
        print(f"  (no forecast for the newest day: {type(error).__name__}: {error})", flush=True)
        return []


DATA_CACHE = "_market_data.pkl"


def save_data_cache(exp_dir: Path, data: MarketData) -> None:
    """The prepared features for the workers: loading them takes seconds, rebuilding them from
    the prices minutes with thousands of stocks (once per model). Removed when the run ends."""
    import pickle

    from stockml.jobs import replace_file

    tmp = exp_dir / (DATA_CACHE + ".tmp")
    with open(tmp, "wb") as file:
        pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)
    replace_file(tmp, exp_dir / DATA_CACHE)


def drop_data_cache(exp_dir: Path) -> None:
    for name in (DATA_CACHE, DATA_CACHE + ".tmp"):
        try:
            (exp_dir / name).unlink()
        except OSError:
            pass


def load_data(exp_dir: Path, cfg: ExperimentConfig, logger: RunLogger) -> MarketData:
    cache = exp_dir / DATA_CACHE
    if cache.exists():
        import pickle

        logger.status("loading data", progress=0.0, detail="reading the prepared features")
        try:
            with open(cache, "rb") as file:
                return pickle.load(file)
        except Exception:   # half-written or from another version: rebuild
            pass
    logger.status("loading data", progress=0.0,
                  detail="computing the features from the prices (minutes with thousands of stocks)")
    return build_market_data(cfg.data)


def worker(exp_dir: Path, name: str) -> None:
    """Entry point of a model's process: load the prepared data and run that one model."""
    cfg = load_config(exp_dir / "config.json")
    data = load_data(exp_dir, cfg, RunLogger(exp_dir / name))
    run_model(name, cfg.models.get(name, {}), cfg, data, exp_dir)


class ExperimentStatus:
    """Writes ``experiment.json``: what the whole experiment is doing right now."""

    def __init__(self, exp_dir: Path, models: list[str]):
        self.logger = RunLogger(exp_dir, fresh_logs=False)
        self.state = {"stage": "starting", "models": models, "current": None, "done": 0,
                      "total": len(models), "pid": os.getpid(), "worker_pid": None,
                      "started": time.time()}
        self.update()

    def update(self, **changes) -> None:
        self.state.update(changes, updated=time.time())
        self.logger.save_json("experiment.json", self.state)


def launch_worker(exp_dir: Path, name: str, status: ExperimentStatus) -> None:
    """Run one model in a fresh Python process and wait for it."""
    command = [sys.executable, "-m", "stockml.run", "--worker", str(exp_dir), name]
    process = subprocess.Popen(command)
    status.update(current=name, worker_pid=process.pid, stage="training")
    code = process.wait()
    if (exp_dir / name / SKIP_FILE).exists():   # "Skip" on the Monitor page
        RunLogger(exp_dir / name, fresh_logs=False).status("skipped", error="skipped from the Monitor page")
        print(f"  {name:22s} skipped", flush=True)
        return
    if code != 0:
        # The process died without reporting (e.g. a native crash or out of memory).
        status_file = exp_dir / name / "status.json"
        if not status_file.exists() or '"failed"' not in status_file.read_text(encoding="utf-8"):
            why = {-9: " (killed by the system, usually because it ran out of memory: try fewer stocks, a "
                       "smaller batch_size or a smaller model)", 137: " (killed, usually out of memory)",
                   -11: " (crashed inside a library: segmentation fault)"}.get(code, "")
            RunLogger(exp_dir / name).status("failed", error=f"worker process exited with code {code}{why}")
        print(f"  {name:22s} FAILED: worker process exited with code {code}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/synthetic.yaml")
    parser.add_argument("--models", nargs="*", help="subset of the models in the config (or any registered name)")
    parser.add_argument("--name", help="experiment name (default: from config)")
    parser.add_argument("--epochs", type=int, help="override train.epochs")
    parser.add_argument("--patience", type=int, help="override train.patience (epochs without improvement)")
    parser.add_argument("--dataset", help="override data.dataset (a saved dataset name)")
    parser.add_argument("--device", help="override train.device (cpu, cuda, mps)")
    parser.add_argument("--exp-dir", help="results folder (default: runs/<name>_<timestamp>)")
    parser.add_argument("--keep-awake", action="store_true",
                        help="stop the computer from sleeping until the run ends (macOS, Windows, Linux)")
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
    if args.patience:
        cfg.train.patience = args.patience
    if args.dataset:
        cfg.data.source, cfg.data.dataset = "dataset", args.dataset
    if args.device:
        cfg.train.device = args.device
    if args.models:
        cfg.models = {m: cfg.models.get(m, {}) for m in args.models}

    exp_dir = Path(args.exp_dir or Path(cfg.runs_dir) / f"{cfg.name}_{datetime.now():%Y%m%d_%H%M%S}")
    status = ExperimentStatus(exp_dir, list(cfg.models))

    def on_stop(signum, frame):  # "Stop" button on the Monitor page, or Ctrl+C
        drop_data_cache(exp_dir)
        status.update(stage="stopped")
        print("Stopped.", flush=True)
        sys.exit(1)

    signal.signal(signal.SIGTERM, on_stop)
    signal.signal(signal.SIGINT, on_stop)
    if args.keep_awake:
        from stockml.awake import keep_awake
        print(keep_awake().capitalize() + ".", flush=True)

    print(f"Loading data ({cfg.data.source}{': ' + cfg.data.dataset if cfg.data.dataset else ''}) "
          "and computing features ...", flush=True)
    status.update(stage="loading data")
    try:
        data = build_market_data(cfg.data)
    except Exception as error:
        status.update(stage="failed", error=f"{type(error).__name__}: {error}")
        print(f"FAILED to load data: {type(error).__name__}: {error}", flush=True)
        sys.exit(1)
    print(f"  {data.n_stocks} stocks, {len(data.dates)} days, "
          + ", ".join(f"{k}: {len(v)} days" for k, v in data.splits.items()), flush=True)
    save_experiment_info(exp_dir, cfg, data)
    print("  saving the prepared features for the models ...", flush=True)
    status.update(stage="saving data")
    save_data_cache(exp_dir, data)
    del data

    print(f"Running {len(cfg.models)} models -> {exp_dir}", flush=True)
    for done, name in enumerate(cfg.models):
        status.update(done=done)
        print(f"[{done + 1}/{len(cfg.models)}] {name} ...", flush=True)
        launch_worker(exp_dir, name, status)
    drop_data_cache(exp_dir)
    status.update(stage="done", done=len(cfg.models), current=None, worker_pid=None)
    print("Done. Results: streamlit run app/Home.py", flush=True)


if __name__ == "__main__":
    main()
