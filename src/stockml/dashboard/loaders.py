"""Read experiment folders written by ``stockml.run`` (see ``training/run_logger.py``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from stockml.timefmt import format_duration


def list_experiments(runs_dir: str | Path = "runs") -> list[Path]:
    """Experiment folders, newest first (including ones that are still loading data)."""
    root = Path(runs_dir)
    if not root.exists():
        return []
    markers = ("experiment.json", "config.json", "config.yaml")
    folders = [p for p in root.iterdir() if p.is_dir() and any((p / m).exists() for m in markers)]
    return sorted(folders, key=lambda p: p.stat().st_ctime, reverse=True)


def experiment_state(exp_dir: Path) -> dict:
    """What the experiment is doing: stage, models, current model, and whether it still runs.

    ``stage`` is one of: queued, loading data, training, done, stopped, failed, crashed.
    "crashed" means the process disappeared without saying it finished.
    """
    from stockml.jobs import is_alive

    state = read_json(exp_dir / "experiment.json", {}) or {"stage": "queued", "models": []}
    state["alive"] = is_alive(state.get("pid"))
    if state["stage"] not in ("done", "stopped", "failed") and not state["alive"] and state.get("pid"):
        state["stage"] = "crashed"
    return state


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def read_jsonl(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)


def read_frame(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def model_runs(exp_dir: Path) -> list[str]:
    """Model names in run order: the planned list if known, else folders with a status file."""
    planned = read_json(exp_dir / "experiment.json", {}).get("models")
    if planned:
        return list(planned)
    runs = [p for p in exp_dir.iterdir() if p.is_dir() and (p / "status.json").exists()]
    return [p.name for p in sorted(runs, key=lambda p: p.stat().st_ctime)]


def run_status(exp_dir: Path) -> pd.DataFrame:
    """One row per model: state, progress (0-1), epoch, scores, time used and time left."""
    rows = []
    experiment = experiment_state(exp_dir)
    for model in model_runs(exp_dir):
        status = read_json(exp_dir / model / "status.json", {}) or {"state": "waiting"}
        if not experiment["alive"] and status["state"] in ("training", "loading data", "waiting"):
            # the experiment ended (stopped, crashed) before this model finished
            status["state"] = "not run" if status["state"] == "waiting" else experiment["stage"]
        epoch = f"{status['epoch']}/{status['epochs']}" if status.get("epoch") else ""
        batch = f"{status['batch']}/{status['batches']}" if status.get("batch") else ""
        progress = status.get("progress", 0.0) or 0.0
        if status.get("folds"):          # walk-forward: progress over all folds
            progress = (status["fold"] - 1 + progress) / status["folds"]
            epoch = f"fold {status['fold']}/{status['folds']}" + (f" · {epoch}" if epoch else "")
        rows.append({
            "model": model, "state": status.get("state", "?"),
            "progress": progress,
            "epoch": epoch, "batch": batch,
            "train loss": status.get("train_loss"),
            "valid rank IC": status.get("valid_rank_ic"),
            "best valid rank IC": status.get("best_valid_rank_ic"),
            "elapsed_s": status.get("elapsed", 0.0) if status.get("state") != "waiting" else None,
            "left_s": status.get("seconds_left_max") if status.get("state") == "training" else None,
            "error": status.get("error", ""),
        })
    table = pd.DataFrame(rows)
    numeric = ["train loss", "valid rank IC", "best valid rank IC", "elapsed_s", "left_s"]
    if not table.empty:  # None -> NaN, which the dashboard shows as an empty cell
        table[numeric] = table[numeric].apply(pd.to_numeric, errors="coerce")
    return table


def leaderboard(exp_dir: Path, split: str = "test") -> pd.DataFrame:
    """One row per finished model with the headline metrics."""
    columns = {
        "rank_ic": "Rank IC", "rank_ic_tstat": "Rank IC t-stat", "rank_ic_ir": "Rank ICIR",
        "ic": "IC", "hit_rate": "Hit rate",
        "long_short_net_sharpe": "L/S Sharpe (net)", "long_short_net_annual_return": "L/S return (net)",
        "long_short_net_max_drawdown": "L/S max drawdown", "long_short_gross_sharpe": "L/S Sharpe (gross)",
        "long_only_net_sharpe": "Long-only Sharpe", "turnover": "Daily turnover",
    }
    rows = []
    for model in model_runs(exp_dir):
        summary = read_json(exp_dir / model / "summary.json")
        if summary and split in summary:
            values = summary[split]["combined"] if split == "walk_forward" else summary[split]
            rows.append({"Model": model, **{label: values.get(key, np.nan) for key, label in columns.items()},
                         "Train time": format_duration(summary.get("train_seconds"))})
    frame = pd.DataFrame(rows)
    return frame.sort_values("Rank IC", ascending=False).reset_index(drop=True) if len(frame) else frame


def load_insights(run_dir: Path) -> dict[str, np.ndarray]:
    path = run_dir / "insights.npz"
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as arrays:
        return {name: arrays[name] for name in arrays.files}


DISTRIBUTION_COLUMNS = {
    "nll": "NLL", "crps_bps": "CRPS (bps)", "coverage_50": "50% interval holds", "coverage_90": "90% interval holds",
    "var5_exceed": "Below 5% VaR", "var1_exceed": "Below 1% VaR", "vol_rank_ic": "Vol rank IC",
    "vol_rank_ic_tstat": "Vol rank IC t-stat", "pred_std_mean": "Predicted std", "realised_std": "Realised std",
    "median_df": "Tail df (median)",
}


def distribution_leaderboard(exp_dir: Path, split: str = "test") -> pd.DataFrame:
    """One row per model that forecast a distribution, with the probabilistic scores."""
    rows = []
    for model in model_runs(exp_dir):
        summary = read_json(exp_dir / model / "summary.json")
        values = (summary or {}).get(split, {}).get("distribution")
        if values:
            rows.append({"Model": model, **{label: values.get(key, np.nan) for key, label in DISTRIBUTION_COLUMNS.items()}})
    frame = pd.DataFrame(rows)
    return frame.sort_values("NLL").reset_index(drop=True) if len(frame) else frame


def distribution_models_by_validation(exp_dir: Path) -> tuple[list[str], dict[str, float]]:
    """Models that forecast a distribution, best first by validation NLL (lower = better), and
    their validation NLL. Chosen on validation, like the ranking models: the test period stays
    untouched. Models without a validation score come last."""
    ranked = distribution_leaderboard(exp_dir, "valid")
    scores = dict(zip(ranked["Model"], ranked["NLL"])) if len(ranked) else {}
    tested = distribution_leaderboard(exp_dir, "test")
    rest = [m for m in (tested["Model"].tolist() if len(tested) else []) if m not in scores]
    return list(scores) + rest, scores


def list_portfolios(exp_dir: Path) -> list[str]:
    root = exp_dir / "portfolios"
    if not root.exists():
        return []
    folders = [p for p in root.iterdir() if (p / "config.json").exists()]
    return [p.name for p in sorted(folders, key=lambda p: p.stat().st_mtime, reverse=True)]


def walk_forward_folds(exp_dir: Path, models: list[str]) -> pd.DataFrame:
    """One row per model and walk-forward fold: test period and its scores."""
    rows = []
    for model in models:
        summary = read_json(exp_dir / model / "summary.json", {}) or {}
        for fold in (summary.get("walk_forward") or {}).get("folds", []):
            rows.append({"model": model, **fold})
    return pd.DataFrame(rows)


def has_walk_forward(exp_dir: Path) -> bool:
    return any((exp_dir / m / "walk_forward_daily_ic.parquet").exists() for m in model_runs(exp_dir))
