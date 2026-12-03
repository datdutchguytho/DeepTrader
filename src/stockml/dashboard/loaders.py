"""Read experiment folders written by ``stockml.run`` (see ``training/run_logger.py``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def list_experiments(runs_dir: str | Path = "runs") -> list[Path]:
    """Experiment folders, newest first."""
    root = Path(runs_dir)
    if not root.exists():
        return []
    return sorted((p for p in root.iterdir() if (p / "config.json").exists()),
                  key=lambda p: p.stat().st_mtime, reverse=True)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def read_jsonl(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows)


def read_frame(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def model_runs(exp_dir: Path) -> list[str]:
    """Model names in the order they were run (folders that contain a status file)."""
    runs = [p for p in exp_dir.iterdir() if p.is_dir() and (p / "status.json").exists()]
    return [p.name for p in sorted(runs, key=lambda p: p.stat().st_ctime)]


def run_status(exp_dir: Path) -> pd.DataFrame:
    rows = []
    for model in model_runs(exp_dir):
        status = read_json(exp_dir / model / "status.json", {})
        rows.append({"model": model, "state": status.get("state", "?"),
                     "progress": status.get("progress", 0.0) or 0.0,
                     "elapsed_s": status.get("elapsed", 0.0), "error": status.get("error", "")})
    return pd.DataFrame(rows)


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
            values = summary[split]
            rows.append({"Model": model, **{label: values.get(key, np.nan) for key, label in columns.items()},
                         "Train time (s)": summary.get("train_seconds", np.nan)})
    frame = pd.DataFrame(rows)
    return frame.sort_values("Rank IC", ascending=False).reset_index(drop=True) if len(frame) else frame


def load_insights(run_dir: Path) -> dict[str, np.ndarray]:
    path = run_dir / "insights.npz"
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as arrays:
        return {name: arrays[name] for name in arrays.files}
